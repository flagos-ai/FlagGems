|                                filepath                                |                                function                                | passed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/core/test_ref_as_candidate.py                                    | test_default_candidate_is_the_current_public_export                    |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_reference_candidate_does_not_lookup_the_public_export             |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_missing_reference_is_explicit_before_any_candidate_lookup         |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_omitted_reference_and_nested_mode_restoration                     |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_real_hooks_ref_mode_full_grid_and_call_report                     |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_real_hooks_default_and_external_overrides                         |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_missing_declaration_fails_only_when_enabled_and_selected          |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_missing_or_unused_contract_cannot_pass                            |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_fixture_calls_do_not_replace_body                                 |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_fixture_contract_errors_are_failed_in_json                        |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_valid_reference_capability_skip_is_not_validation                 |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_actual_benchmark_methods_require_reference_invocation             |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_options_are_validated_only_when_enabled                           |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_stable_state_skips_mode_resolution_and_device_changes_recheck     |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_expired_auto_failure_invalidates_dispatch_even_after_idle         |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_environment_changes_recheck_and_removal_restores_state            |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_changed_mode_clears_compiled_entries                              |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_failed_resolution_is_not_cached                                   |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_api_include_state_and_registry_changes_invalidate                 |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_live_mode_switches_preserve_default_cost_and_expanded             |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_invalid_live_setting_raises_until_fixed                           |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_explicit_default_ignores_irrelevant_model_and_include_changes     |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_model_source_is_not_a_mode_selection_dependency                   |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_auto_fuse_invalidates_all_entries_for_the_same_model              |      1 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_status_uses_stderr_and_flush                                      |      1 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_exception_chain_redacts_url_secrets                               |      1 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_status_closed_stream_does_not_fail                                |      1 |       0 |        1 |
| tests/test__addmm_activation.py                                        | test_addmm_activation                                                  |      1 |       0 |        1 |
| tests/test__addmm_activation.py                                        | test_addmm_activation_out                                              |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual                                               |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_alias                                         |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_level                                         |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_non_float_dtypes                              |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_no_active_level                               |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_shape_mismatch                                |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_non_contiguous                                |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_double_dual_rejected                          |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_dispatch_stability                            |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_requires_grad_primal                          |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_reentry_guard_requires_inference_mode         |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_inference_mode                                |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override        |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_registration_wiring                           |      1 |       0 |        1 |
| tests/test__sobol_engine_scramble_.py                                  | test_sobol_engine_scramble_                                            |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward                                              |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_shapes                                       |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_dim_forms                                    |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_dim_forms_large                              |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_zero_nnz_and_zero_axis                       |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_noncontiguous                                |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_stored_offsets                               |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_out                                          |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_uncoalesced_self                             |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_duplicate_coordinates                        |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_special_values                               |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_copy_special_values                          |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_regather_rejects_non_float_dtypes            |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_negative_dense_self                          |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_negative_out_of_range_dim                    |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_negative_aliased_dim                         |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_negative_sparse_grad_for_summed_dims         |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test_sparse_sum_backward_dispatch                                      |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos                                                              |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward                                                     |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_special_values                                      |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_empty                                               |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_fused_kernel_count                                  |      1 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_accuracy                                      |      1 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_list_output_size                              |      1 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_edge_cases                                    |      1 |       0 |        1 |
| tests/test_add_rms_norm.py                                             | test_add_rms_norm                                                      |      1 |       0 |        1 |
| tests/test_addmm_.py                                                   | test_addmm_                                                            |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_backward                                                    |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_backward_noncontiguous                                      |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_backward_registered_dispatch                                |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_backward_preserves_forward_view_semantics                   |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_backward_single_kernel                                      |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_metadata                                               |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_mutation_propagates                                    |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_metadata_layouts                                       |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_expanded_input                                         |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_zero_numel                                             |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_zero_dim                                               |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_storage_offset                                         |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_mutation_propagates_layouts                            |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax                                                           |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_accuracy_aminmax_no_dim                                           |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax                                                          |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_zero                                                     |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_inf                                                      |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_int                                                      |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_scalar                                                   |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_out                                                      |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_nan                                            |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_non_contiguous                                 |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_out_resizes_and_aliases                        |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_out_rejects_mismatch                           |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_empty_matches_aten                             |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_coordinate_view                                           |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_no_dim_strided                                            |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward                                                  |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_ties                                             |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_zero_ties_in_tail                                |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_selective_gradient                               |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_registered_dispatch                              |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_noncontiguous_and_nan                            |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_single_kernel                                    |      1 |       0 |        1 |
| tests/test_arange.py                                                   | test_arange                                                            |      1 |       0 |        1 |
| tests/test_arange.py                                                   | test_arange_default_floating_dtype                                     |      1 |       0 |        1 |
| tests/test_arange.py                                                   | test_arange_fp64_scalar_bits                                           |      1 |       0 |        1 |
| tests/test_arange.py                                                   | test_arange_scalar_conversion_and_length                               |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2                                                           |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_                                                          |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2__integer_rejects                                          |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_special_values                                            |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_broadcast                                                 |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_range                                                     |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_integer                                                   |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_all_integer                                               |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_boundary_values                                           |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_noncontiguous                                             |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_zero_size                                                 |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2__range                                                    |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2__noncontiguous                                            |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy                                          |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_default_storage_offset                   |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_noncontiguous                        |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_resizes                              |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_aliases_input                        |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_float8_byte_path                         |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_float8_byte_path                     |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2                                                             |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_out                                                         |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_out_integer_rejects                                         |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_range                                                       |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_integer                                                     |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_all_integer                                                 |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_special_values                                              |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_boundary_values                                             |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_noncontiguous                                               |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_zero_size                                                   |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_out_range                                                   |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_out_noncontiguous                                           |      1 |       0 |        1 |
| tests/test_atan2.py                                                    | test_atan2_out_zero_size                                               |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_complex                                       |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_zero_dim                                      |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_one_dim                                       |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_two_dim_identity                              |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_high_rank_identity                            |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_non_contiguous                                |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_alias_semantics                               |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_dtype_neutrality                              |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_zero_sized                                    |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_dispatch_stability                            |      1 |       0 |        1 |
| tests/test_baddbmm_.py                                                 | test_baddbmm_                                                          |      1 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py                      | test_batch_norm_gather_stats_with_counts                               |      1 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_                                                        |      1 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_various_p                                               |      1 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli                                                         |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits                                  |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_mean                             |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_sum                              |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_weight                           |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_pos_weight                       |      1 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift_                                               |      1 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift__shapes                                        |      1 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift__ranges                                        |      1 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift__counts                                        |      1 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift__broadcast                                     |      1 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift__bools                                         |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                                | test_bitwise_xor_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                                | test_bitwise_xor_scalar_tensor_extremes                                |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                                | test_bitwise_xor_scalar_tensor_bounds                                  |      1 |       0 |        1 |
| tests/test_bucketize.py                                                | test_bucketize                                                         |      1 |       0 |        1 |
| tests/test_bucketize.py                                                | test_bucketize_right                                                   |      1 |       0 |        1 |
| tests/test_bucketize.py                                                | test_bucketize_int32                                                   |      1 |       0 |        1 |
| tests/test_bucketize.py                                                | test_bucketize_boundary_cases                                          |      1 |       0 |        1 |
| tests/test_bucketize.py                                                | test_bucketize_noncontiguous_input                                     |      1 |       0 |        1 |
| tests/test_cast_Int.py                                                 | test_cast_Int                                                          |      1 |       0 |        1 |
| tests/test_cast_Int.py                                                 | test_cast_Int_strided                                                  |      1 |       0 |        1 |
| tests/test_cast_Int.py                                                 | test_cast_Int_dense_extra                                              |      1 |       0 |        1 |
| tests/test_cast_Int.py                                                 | test_cast_Int_sparse_coo                                               |      1 |       0 |        1 |
| tests/test_cast_Int.py                                                 | test_cast_Int_sparse_empty                                             |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_csc                                    |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_csc_batched                            |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_bsc                                    |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_strided_ccol_1d                        |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_strided_ccol_multi_dim                 |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_empty                                  |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_zero_columns                           |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_input_not_mutated                      |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_rejects_non_column_compressed          |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_coo_falls_through_to_native            |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_dtype_of_index_storage                 |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_dispatch_stability                     |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_out_device_mismatch                    |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_out_writes_and_returns_out             |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_out_resizes                            |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_out_dtype_mismatch                     |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_out_rejects_non_column_compressed      |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul                                                      |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_non_contiguous                                       |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_out                                                  |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_nan_inf                                              |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_backward                                             |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_empty_list                                   |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_non_tensor                                   |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_1d_matrix                                    |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_3d_tensor                                    |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_mismatched_dims                              |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_int_dtype                                    |      1 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_out_rejects_wrong_dtype                              |      1 |       0 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized                                          |      1 |       0 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_constant_input                           |      1 |       0 |        1 |
| tests/test_clamp_min.py                                                | test_clamp_min                                                         |      1 |       0 |        1 |
| tests/test_clamp_min.py                                                | test_clamp_min_                                                        |      1 |       0 |        1 |
| tests/test_col2im.py                                                   | test_col2im                                                            |      1 |       0 |        1 |
| tests/test_col2im.py                                                   | test_col2im_backward                                                   |      1 |       0 |        1 |
| tests/test_col2im.py                                                   | test_col2im_backward_large_rows                                        |      1 |       0 |        1 |
| tests/test_col2im.py                                                   | test_col2im_backward_expanded_grad                                     |      1 |       0 |        1 |
| tests/test_concatenate.py                                              | test_concatenate                                                       |      1 |       0 |        1 |
| tests/test_concatenate.py                                              | test_concatenate_empty_tensor                                          |      1 |       0 |        1 |
| tests/test_conv1d.py                                                   | test_conv1d                                                            |      1 |       0 |        1 |
| tests/test_conv1d.py                                                   | test_conv1d_padding                                                    |      1 |       0 |        1 |
| tests/test_conv1d.py                                                   | test_conv1d_dilation                                                   |      1 |       0 |        1 |
| tests/test_conv_transpose1d.py                                         | test_conv_transpose1d                                                  |      1 |       0 |        1 |
| tests/test_conv_transpose1d.py                                         | test_conv_transpose1d_bias                                             |      1 |       0 |        1 |
| tests/test_conv_transpose1d.py                                         | test_conv_transpose1d_groups                                           |      1 |       0 |        1 |
| tests/test_convolution_backward_overrideable.py                        | test_convolution_backward_overrideable                                 |      1 |       0 |        1 |
| tests/test_convolution_backward_overrideable.py                        | test_convolution_backward_overrideable_out                             |      1 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_                                            |      1 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_self_alias                                  |      1 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_dtype_conversion                            |      1 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_nonempty_shrink_raises                      |      1 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_nonempty_grow                               |      1 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                                    | test_cosine_embedding_loss                                             |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_1d                                              |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_1d_dilation                                     |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_2d                                              |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_large_kernel                                    |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_2d_dilation                                     |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_2d_asymmetric                                   |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_3d                                              |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_3d_dilation                                     |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_1d_asymmetric                                   |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_3d_asymmetric                                   |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_channel_counts_2d                               |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_channel_counts_1d_3d                            |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_pointwise_escape                                |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_scalar_params                                   |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_output_shape                                    |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_output_shape_grid                               |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_non_contiguous_input                            |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_non_contiguous_weight                           |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_interface                                       |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_edge_cases                                      |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_invalid_ndim                                    |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_accuracy                                                |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_accuracy_no_bias                                        |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_projection                                              |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_dropout_training                                        |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_dropout_state                                           |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_dropout_eval                                            |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_dropout_applied                                         |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_cy_shape                                                |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_lstm_no_cx                                              |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_weight_buf                                              |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_packed                                                  |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_packed_bidirectional                                    |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_dispatch                                                |      1 |       0 |        1 |
| tests/test_cudnn_rnn.py                                                | test_cudnn_rnn_deterministic                                           |      1 |       0 |        1 |
| tests/test_cumsum_.py                                                  | test_cumsum_                                                           |      1 |       0 |        1 |
| tests/test_detach_copy.py                                              | test_accuracy_detach_copy                                              |      1 |       0 |        1 |
| tests/test_detach_copy.py                                              | test_accuracy_detach_copy_non_contiguous                               |      1 |       0 |        1 |
| tests/test_detach_copy.py                                              | test_accuracy_detach_copy_empty                                        |      1 |       0 |        1 |
| tests/test_detach_copy.py                                              | test_accuracy_detach_copy_empty_non_contiguous                         |      1 |       0 |        1 |
| tests/test_detach_copy.py                                              | test_accuracy_detach_copy_zero_dim                                     |      1 |       0 |        1 |
| tests/test_detach_copy.py                                              | test_accuracy_detach_copy_single_element                               |      1 |       0 |        1 |
| tests/test_detach_copy.py                                              | test_accuracy_detach_copy_autograd_contract                            |      1 |       0 |        1 |
| tests/test_detach_copy.py                                              | test_accuracy_detach_copy_dispatch_stability                           |      1 |       0 |        1 |
| tests/test_detach_copy.py                                              | test_accuracy_detach_copy_neg_view                                     |      1 |       0 |        1 |
| tests/test_detach_copy.py                                              | test_accuracy_detach_copy_neg_view_complex                             |      1 |       0 |        1 |
| tests/test_detach_copy.py                                              | test_accuracy_detach_copy_complex_layouts                              |      1 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy                                                     |      1 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_int                                                 |      1 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_low_precision                                       |      1 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_empty                                               |      1 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_single_element                                      |      1 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_value_ranges                                        |      1 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_params                                              |      1 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_broadcast                                           |      1 |       0 |        1 |
| tests/test_dimI.py                                                     | test_dimI_coo_all_sparse                                               |      1 |       0 |        1 |
| tests/test_dimI.py                                                     | test_dimI_coo_hybrid                                                   |      1 |       0 |        1 |
| tests/test_dimI.py                                                     | test_dimI_matches_indices_formula                                      |      1 |       0 |        1 |
| tests/test_dimI.py                                                     | test_dimI_empty                                                        |      1 |       0 |        1 |
| tests/test_dimI.py                                                     | test_dimI_single_entry                                                 |      1 |       0 |        1 |
| tests/test_dimI.py                                                     | test_dimI_uncoalesced                                                  |      1 |       0 |        1 |
| tests/test_dimI.py                                                     | test_dimI_nan_inf_values_ignored                                       |      1 |       0 |        1 |
| tests/test_dimI.py                                                     | test_dimI_dense_raises                                                 |      1 |       0 |        1 |
| tests/test_dimI.py                                                     | test_dimI_compressed_layouts_raise                                     |      1 |       0 |        1 |
| tests/test_dimI.py                                                     | test_dimI_dispatch_stability                                           |      1 |       0 |        1 |
| tests/test_dot.py                                                      | test_dot                                                               |      1 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_channelwise                                 |      1 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_groupwise                                   |      1 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_noncontiguous                               |      1 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_rounding_and_nibbles                        |      1 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_invalid                                     |      1 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_compile                                     |      1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward                                            |      1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_weighted_empty_mapping                     |      1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_native                                     |      1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_zero_dimension                             |      1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_sparse_chunk_boundaries                    |      1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_sparse_mean_rounding                       |      1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_empty                                      |      1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_sparse_frequency_error                     |      1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_invalid                                    |      1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_deterministic                              |      1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_empty_table                                |      1 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_matches_reference                            |      1 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_long_bags                                    |      1 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_invalid_indices                              |      1 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_fp32_coefficients                            |      1 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_direct_table_operand                         |      1 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_column_major_grad_output                     |      1 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_noncontiguous_inputs                         |      1 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_validation                                   |      1 |       0 |        1 |
| tests/test_erf.py                                                      | test_special_erf                                                       |      1 |       0 |        1 |
| tests/test_erf.py                                                      | test_erf                                                               |      1 |       0 |        1 |
| tests/test_erf.py                                                      | test_erf_                                                              |      1 |       0 |        1 |
| tests/test_expand_copy.py                                              | test_expand_copy                                                       |      1 |       0 |        1 |
| tests/test_expand_copy.py                                              | test_expand_copy_same_shape                                            |      1 |       0 |        1 |
| tests/test_expand_copy.py                                              | test_expand_copy_spec_targets                                          |      1 |       0 |        1 |
| tests/test_expand_copy.py                                              | test_expand_copy_empty_target                                          |      1 |       0 |        1 |
| tests/test_expand_copy.py                                              | test_expand_copy_rejects_invalid_targets                               |      1 |       0 |        1 |
| tests/test_expand_copy.py                                              | test_expand_copy_noncontiguous_input                                   |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py       | test_fake_quantize_learnable_per_tensor_affine_backward                |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py       | test_fake_quantize_learnable_per_tensor_affine_backward_clamped        |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_rounding                             |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_extreme_values                       |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams          |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams_disabled |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft                                                          |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_empty_batch                                              |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_zero_length_transform                                    |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_noncontiguous_transposed                                 |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_noncontiguous_strided                                    |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_transform_length                                         |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_invalid_length                                           |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_norm_modes                                               |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_invalid_norm                                             |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_dim_selection                                            |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_dim_out_of_range                                         |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_zero_dim_input                                           |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_rejects_complex                                          |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_defaults_bind                                            |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_dc_and_nyquist_are_real                                  |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_constant_row_is_pure_dc                                  |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_integer_input_is_promoted                                |      1 |       0 |        1 |
| tests/test_fft_rfft.py                                                 | test_fft_rfft_autograd_input_is_detached                               |      1 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                                   | test_flash_attn_varlen_func                                            |      1 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                                   | test_flash_attn_varlen_func_noncontiguous_kv_cache                     |      1 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                                   | test_flash_attn_varlen_func_swap_qg                                    |      1 |       0 |        1 |
| tests/test_floor_divide.py                                             | test_floor_divide_mixed                                                |      1 |       0 |        1 |
| tests/test_floor_divide.py                                             | test_floor_divide_scalar_tensor                                        |      1 |       0 |        1 |
| tests/test_floor_divide.py                                             | test_floor_divide_float                                                |      1 |       0 |        1 |
| tests/test_floor_divide.py                                             | test_floor_divide_float_                                               |      1 |       0 |        1 |
| tests/test_floor_divide.py                                             | test_floor_divide_int                                                  |      1 |       0 |        1 |
| tests/test_floor_divide.py                                             | test_floor_divide_int_                                                 |      1 |       0 |        1 |
| tests/test_floor_divide.py                                             | test_floor_divide_scalar_scalar                                        |      1 |       0 |        1 |
| tests/test_floor_divide.py                                             | test_floor_divide_scalar_inplace_float                                 |      1 |       0 |        1 |
| tests/test_floor_divide.py                                             | test_floor_divide_scalar_inplace_int                                   |      1 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                                 | test_foreach_maximum_backward                                          |      1 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                                 | test_foreach_maximum_backward_functional                               |      1 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                                 | test_foreach_maximum_backward_tie                                      |      1 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                                 | test_foreach_maximum_backward_non_contiguous                           |      1 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                                 | test_foreach_maximum_backward_inf_nan                                  |      1 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                                 | test_foreach_maximum_backward_empty                                    |      1 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                                 | test_foreach_maximum_backward_zero_dim                                 |      1 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                                 | test_foreach_maximum_backward_autograd_bridge                          |      1 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                                 | test_foreach_maximum_backward_length_mismatch_rejected                 |      1 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                                 | test_foreach_maximum_backward_rejects_non_float                        |      1 |       0 |        1 |
| tests/test_frac_.py                                                    | test_frac_                                                             |      1 |       0 |        1 |
| tests/test_functional_sym_constrain_range.py                           | test_functional_sym_constrain_range                                    |      1 |       0 |        1 |
| tests/test_fused_dropout_backward.py                                   | test_fused_dropout_backward_flat                                       |      1 |       0 |        1 |
| tests/test_fused_dropout_backward.py                                   | test_fused_dropout_backward_shapes                                     |      1 |       0 |        1 |
| tests/test_fused_dropout_backward.py                                   | test_fused_dropout_backward_non_contiguous                             |      1 |       0 |        1 |
| tests/test_fused_dropout_backward.py                                   | test_fused_dropout_backward_forward_autograd_bridge                    |      1 |       0 |        1 |
| tests/test_fused_dropout_backward.py                                   | test_fused_dropout_backward_rejects_invalid_inputs                     |      1 |       0 |        1 |
| tests/test_fused_dropout_backward.py                                   | test_fused_dropout_backward_mask_semantics                             |      1 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_float                                      |      1 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_duplicate                                  |      1 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_int                                        |      1 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_edge                                       |      1 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_negative_dim                               |      1 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_scalar                                     |      1 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_scalar_paths                               |      1 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric_                                                        |      1 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric_various_p                                               |      1 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric                                                         |      1 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric_backward_                                               |      1 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric_inplace_version                                         |      1 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric_inplace_generator_and_identity                          |      1 |       0 |        1 |
| tests/test_greater_.py                                                 | test_greater_                                                          |      1 |       0 |        1 |
| tests/test_greater_.py                                                 | test_greater_fp64_precision                                            |      1 |       0 |        1 |
| tests/test_group_norm.py                                               | test_native_group_norm                                                 |      1 |       0 |        1 |
| tests/test_group_norm.py                                               | test_group_norm                                                        |      1 |       0 |        1 |
| tests/test_group_norm.py                                               | test_group_norm_backward                                               |      1 |       0 |        1 |
| tests/test_gt_backward_.py                                             | test_aten_dispatch_for_gt_backward_                                    |      1 |       0 |        1 |
| tests/test_gt_backward_.py                                             | test_gt_backward_                                                      |      1 |       0 |        1 |
| tests/test_gt_backward_.py                                             | test_saved_tensor_invalidation_for_gt_backward_                        |      1 |       0 |        1 |
| tests/test_gt_backward_.py                                             | test_leaf_rejection_for_gt_backward_                                   |      1 |       0 |        1 |
| tests/test_gt_backward_.py                                             | test_broadcast_operand_gradient_for_gt_backward_                       |      1 |       0 |        1 |
| tests/test_gt_backward_.py                                             | test_version_without_grad_for_gt_backward_                             |      1 |       0 |        1 |
| tests/test_gt_backward_.py                                             | test_invalid_empty_broadcast_for_gt_backward_                          |      1 |       0 |        1 |
| tests/test_gt_backward_.py                                             | test_restricted_view_for_gt_backward_                                  |      1 |       0 |        1 |
| tests/test_gt_backward_.py                                             | test_public_api_for_gt_backward_                                       |      1 |       0 |        1 |
| tests/test_hardsigmoid_backward.py                                     | test_hardsigmoid_backward                                              |      1 |       0 |        1 |
| tests/test_hash_tensor.py                                              | test_hash_tensor                                                       |      1 |       0 |        1 |
| tests/test_hash_tensor.py                                              | test_hash_tensor_native_nondifferentiability                           |      1 |       0 |        1 |
| tests/test_hash_tensor.py                                              | test_hash_tensor_integer_output_has_no_grad                            |      1 |       0 |        1 |
| tests/test_hash_tensor.py                                              | test_hash_tensor_int_dtypes                                            |      1 |       0 |        1 |
| tests/test_hash_tensor.py                                              | test_hash_tensor_multidim                                              |      1 |       0 |        1 |
| tests/test_hash_tensor.py                                              | test_hash_tensor_scalar                                                |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_basic                                    |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_with_range                               |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_with_weight                              |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_density                                  |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_boundary_and_outliers                    |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_auto_range_constant_dim                  |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_empty_input                              |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_rejects_inverted_range                   |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_range_bound_formatting                   |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_auto_range_must_be_finite                |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_finite_auto_range_unchanged              |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_auto_range_reports_lowest_dimension      |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_zero_width_explicit_range                |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_rejects_non_finite_explicit_range        |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_finite_check_precedes_min_max            |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_zero_width_explicit_range_2d             |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_zero_width_edges_match_linspace          |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_out                                      |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_out_weighted_density                     |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_bin_boundary_precision                   |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_density_zero_total                       |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_density_cancelling_weights               |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_out_resize                               |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_out_dtype_mismatch                       |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                                 | test_histogramdd_from_bin_cts_out_non_contiguous                       |      1 |       0 |        1 |
| tests/test_hypot_backward.py                                           | test_hypot_backward                                                    |      1 |       0 |        1 |
| tests/test_hypot_backward.py                                           | test_hypot_backward_special_values                                     |      1 |       0 |        1 |
| tests/test_hypot_backward.py                                           | test_hypot_backward_mixed_dtype                                        |      1 |       0 |        1 |
| tests/test_hypot_backward.py                                           | test_hypot_backward_grad_fn                                            |      1 |       0 |        1 |
| tests/test_hypot_backward.py                                           | test_hypot_backward_bfloat16_scalar_reduction                          |      1 |       0 |        1 |
| tests/test_hypot_backward.py                                           | test_hypot_backward_single_input_grad                                  |      1 |       0 |        1 |
| tests/test_igammac_backward.py                                         | test_igammac_backward                                                  |      1 |       0 |        1 |
| tests/test_index_fill.py                                               | test_index_fill_scalar                                                 |      1 |       0 |        1 |
| tests/test_index_fill.py                                               | test_index_fill_scalar_                                                |      1 |       0 |        1 |
| tests/test_index_fill.py                                               | test_index_fill_tensor_value                                           |      1 |       0 |        1 |
| tests/test_index_fill.py                                               | test_index_fill_duplicate_index                                        |      1 |       0 |        1 |
| tests/test_index_fill.py                                               | test_index_fill_large_row_fill                                         |      1 |       0 |        1 |
| tests/test_index_fill.py                                               | test_index_fill_grid_stride                                            |      1 |       0 |        1 |
| tests/test_index_fill.py                                               | test_index_fill_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_index_fill.py                                               | test_index_fill_noncontiguous_int32_inplace                            |      1 |       0 |        1 |
| tests/test_index_fill.py                                               | test_index_fill_backward                                               |      1 |       0 |        1 |
| tests/test_indices_copy.py                                             | test_indices_copy                                                      |      1 |       0 |        1 |
| tests/test_indices_copy.py                                             | test_indices_copy_empty                                                |      1 |       0 |        1 |
| tests/test_indices_copy.py                                             | test_indices_copy_out                                                  |      1 |       0 |        1 |
| tests/test_indices_copy.py                                             | test__indices_copy                                                     |      1 |       0 |        1 |
| tests/test_indices_copy.py                                             | test__indices_copy_empty                                               |      1 |       0 |        1 |
| tests/test_indices_copy.py                                             | test__indices_copy_out                                                 |      1 |       0 |        1 |
| tests/test_indices_copy.py                                             | test__indices_copy_out_noncontiguous_out                               |      1 |       0 |        1 |
| tests/test_indices_copy.py                                             | test__indices_copy_noncoo_layout_raises_not_implemented                |      1 |       0 |        1 |
| tests/test_ior_scalar.py                                               | test_ior_scalar                                                        |      1 |       0 |        1 |
| tests/test_isfinite.py                                                 | test_isfinite                                                          |      1 |       0 |        1 |
| tests/test_ixor.py                                                     | test_ixor                                                              |      1 |       0 |        1 |
| tests/test_ixor.py                                                     | test_ixor_scalar                                                       |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm                                                 |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm                                                        |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_fp32_affine                                            |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_statistics                                      |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_statistics_dtype_matches_aten                          |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward                                               |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_large_m                                       |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_output_mask                                   |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_from_forward                                  |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_fp32_statistics                                 |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_nvidia_paths                                           |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_fp32_affine_noncontiguous                              |      1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_empty_rows                                             |      1 |       0 |        1 |
| tests/test_leaky_relu_backward_.py                                     | test_leaky_relu_backward_                                              |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libentry_uses_process_local_lock                                  |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libentry_replaces_inherited_lock                                  |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libentry_fork_child_first_calls_share_one_lock                    |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_flagtune_environment_controls_operator_selection                  |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_tuning_mode_environment_matrix                                    |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_tuning_mode_defers_missing_package_handling_to_policy             |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_flagtune_public_operator_selection                                |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_flagtune_registered_include_group                                 |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_legacy_fallback_honors_operator_include                           |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_expanded_request_does_not_probe_platform_package                  |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_adapted_operator_rejects_invalid_cost_model_setting               |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_disabled_flagtune_does_not_probe_platform_package                 |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_adapted_tuning_mode_prefers_cost_model_when_both_enabled          |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_tuning_mode_rejects_non_binary_environment_values                 |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_adapted_libtuner_switches_default_expanded_and_cost_model         |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libtuner_apply_defers_model_availability_to_policy                |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_official_triton_libtuner_uses_unadapted_routes                    |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_decorator_cascade                                                 |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_pass_kernel_arg_via_kw                                            |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_kernel_arg_apply_default                                          |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_threadsafety                                                      |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_descriptor_cache_key_uses_resolved_type                           |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_descriptor_cache_key_without_descriptor_module                    |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_model_bundle_missing_error_supports_older_flagtree                |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libentry_key_without_vendor_hook                                  |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libentry_key_with_hygon_backend                                   |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libentry_key_normalizes_descriptor_arguments                      |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libentry_run_normalizes_keyword_descriptors                       |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libentry_key_orders_specialization_then_dns_then_constexpr        |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libentry_key_buckets_integers_by_triton_width                     |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libentry_launch_options_key_selects_compile_options               |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libentry_run_separates_compile_options                            |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_hash_generation                                                   |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_hash_changes_when_dependency_modified                             |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled     |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_official_triton_treats_model_annotation_as_unadapted              |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_operator_fuse_invalidates_existing_dispatch_caches                |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_legacy_fallback_prunes_and_restores_tuner_state                   |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_flagtree_policy_is_bypassed_when_cost_model_is_disabled           |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_strict_prune_rejects_illegal_launches                             |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_bench_treats_backend_compile_error_as_non_candidate               |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_bench_still_raises_backend_compile_error_when_strict              |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_strict_prune_cost_model_policy                                    |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_cost_model_retries_pruned_expanded_space                          |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_benchmark_success_count_tracks_finite_uncached_benchmarks         |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol      |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_ordinary_libtuner_keeps_legacy_benchmark_arguments                |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_cost_model_protocol_stays_explicit                                |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_replay_fallback_reuses_event_config_cache_namespace               |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_config_cache_namespace_separates_replay_protocols                 |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_adapted_config_cache_namespace_separates_tuning_modes             |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_benchmark_config_reuses_kernel_context_and_bypasses_caches        |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_run_holds_tensor_arguments_weakly                                 |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_benchmark_config_rejects_released_tensor_context                  |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_libcache_vllm_signal_scenario                                     |      1 |       0 |        1 |
| tests/test_libentry.py                                                 | test_tuner_releases_input_after_failure                                |      1 |       0 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross                                                      |      1 |       0 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross_noncontiguous_input_and_out                          |      1 |       0 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross_rejects_different_input_ranks                        |      1 |       0 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross_conjugated_view                                      |      1 |       0 |        1 |
| tests/test_linalg_householder_product.py                               | test_linalg_householder_product                                        |      1 |       0 |        1 |
| tests/test_linalg_householder_product.py                               | test_linalg_householder_product_batched                                |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_gems_path_active                                     |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_vector                                               |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_matrix                                               |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_batched                                              |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_underdetermined                                      |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_underdetermined_blocked                              |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_underdetermined_blocked_fp64                         |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_underdetermined_matrix                               |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_broadcast                                            |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_tall_monolithic_edge                                 |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_tall_blocked                                         |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_tall_blocked_fp64                                    |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_rank_deficient                                       |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_near_singular                                        |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_fp64                                                 |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_driver_rejected                                      |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_degenerate                                           |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_complex_fallback                                     |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_square_wy                                            |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_square_wy_fp64                                       |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_underdetermined_wy                                   |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                                 | test_linalg_lu_solve_backward                                          |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                                 | test_linalg_lu_solve_backward_lu_only                                  |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                                 | test_linalg_lu_solve_backward_b_only                                   |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                                 | test_linalg_lu_solve_backward_noncontiguous                            |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                                 | test_linalg_lu_solve_backward_forward_unchanged                        |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                                 | test_linalg_lu_solve_backward_flags                                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                             | test_linalg_matrix_sqrth_backward                                      |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                             | test_linalg_matrix_sqrth_backward_noncontiguous_lower_triangle         |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                             | test_linalg_matrix_sqrth_backward_strided_grad_output                  |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                             | test_linalg_matrix_sqrth_backward_large_batch                          |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                             | test_linalg_matrix_sqrth_backward_large_complex                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                             | test_linalg_matrix_sqrth_forward_keeps_inference_path                  |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                       | test_linalg_qr_backward                                                |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                       | test_linalg_qr_backward_partial                                        |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                       | test_linalg_qr_backward_noncontiguous                                  |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                       | test_linalg_qr_backward_loss                                           |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                       | test_linalg_qr_backward_mode_r_raises                                  |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                       | test_linalg_qr_backward_complete_tall_raises                           |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                       | test_linalg_qr_backward_out_has_no_graph                               |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_ind2                                             |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_ind1                                             |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_non_spd                                          |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_zero_diagonal_pivot                              |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_blocked_path                                     |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_ind3                                             |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_ind1_higher_dim                                  |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_singular                                         |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_out                                              |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_non_positive_ind                                 |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_invalid_input                                    |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_non_contiguous                                   |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_non_spd_blocked_path                             |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_blocked_path_singular                            |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_input_not_mutated                                |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_out_overwrites_and_non_contiguous                |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_permutation_4x4                                  |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_degenerate_leading_block                         |      1 |       0 |        1 |
| tests/test_log.py                                                      | test_log                                                               |      1 |       0 |        1 |
| tests/test_log_normal_backward_.py                                     | test_log_normal_backward_                                              |      1 |       0 |        1 |
| tests/test_log_normal_backward_.py                                     | test_log_normal_backward_params                                        |      1 |       0 |        1 |
| tests/test_log_normal_backward_.py                                     | test_log_normal_backward_non_contiguous                                |      1 |       0 |        1 |
| tests/test_log_normal_backward_.py                                     | test_log_normal_backward_empty                                         |      1 |       0 |        1 |
| tests/test_log_normal_backward_.py                                     | test_log_normal_backward_direct                                        |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp                                                      |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_out                                                  |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward                                             |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_autograd_chain                              |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_non_contiguous                              |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_negative_and_middle_dim                     |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_wide_range                                  |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_zero_length                                 |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_scalar_input                                |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_use_gems_entry                              |      1 |       0 |        1 |
| tests/test_logit_backward.py                                           | test_logit_backward                                                    |      1 |       0 |        1 |
| tests/test_logit_backward.py                                           | test_logit_backward_eps                                                |      1 |       0 |        1 |
| tests/test_lt_.py                                                      | test_lt_                                                               |      1 |       0 |        1 |
| tests/test_lt_.py                                                      | test_lt_scalar_                                                        |      1 |       0 |        1 |
| tests/test_lt_.py                                                      | test_lt__value_ranges                                                  |      1 |       0 |        1 |
| tests/test_lt_.py                                                      | test_lt_scalar__value_ranges                                           |      1 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                         | test_make_per_tensor_quantized_tensor                                  |      1 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                         | test_make_per_tensor_quantized_tensor_noncontiguous                    |      1 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                         | test_make_per_tensor_quantized_tensor_empty                            |      1 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                         | test_make_per_tensor_quantized_tensor_out                              |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                           | test_masked_softmax_mask_type_2                                        |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                           | test_masked_softmax_mask_type_1                                        |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                           | test_masked_softmax_mask_type_0                                        |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                           | test_masked_softmax_dispatch                                           |      1 |       0 |        1 |
| tests/test_matrix_power.py                                             | test_matrix_power                                                      |      1 |       0 |        1 |
| tests/test_matrix_power.py                                             | test_matrix_power_negative                                             |      1 |       0 |        1 |
| tests/test_matrix_power.py                                             | test_matrix_power_out                                                  |      1 |       0 |        1 |
| tests/test_matrix_power.py                                             | test_matrix_power_small_k                                              |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                                             | test_max_unpool2d                                                      |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                                             | test_max_unpool2d_non_contiguous                                       |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                                             | test_max_unpool2d_backward                                             |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                                             | test_max_unpool2d_backward_public_entry                                |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                                             | test_max_unpool2d_backward_unbatched                                   |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                                             | test_max_unpool2d_backward_non_contiguous_grad_output                  |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                                             | test_max_unpool2d_backward_conflicting_indices                         |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                                             | test_max_unpool2d_backward_dispatch                                    |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                                             | test_max_unpool2d_rejects_indices_shape_mismatch                       |      1 |       0 |        1 |
| tests/test_mish.py                                                     | test_mish                                                              |      1 |       0 |        1 |
| tests/test_mish.py                                                     | test_mish_                                                             |      1 |       0 |        1 |
| tests/test_mish.py                                                     | test_mish_backward                                                     |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                                    | test_moe_load_balance_loss_matches_reference                           |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                                    | test_tle_path_with_irregular_large_shape                               |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                                    | test_noncontiguous_logits_and_mask                                     |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                                    | test_all_masked_tokens_return_zero                                     |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                                    | test_default_top_k_is_two                                              |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                                    | test_moe_load_balance_loss_validation                                  |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss                                            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_target_patterns                            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_default_reduction                          |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_extra_reduction_values                     |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_out                                        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_noncontiguous                              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_backward                                   |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_backward_duplicate_targets                 |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_backward_strided_grad_out                  |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_backward_large_class_count                 |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_empty_batch                                |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_class_count                                |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_class_split_path                           |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_special_values                             |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_out_of_range_target                        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_out_dtype                                  |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_out_invalid                                |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_invalid_input_dtype                        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_invalid_target_dtype                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_invalid_target_shape                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_invalid_reduction                          |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                                   | test_multilabel_margin_loss_invalid_rank                               |      1 |       0 |        1 |
| tests/test_mvlgamma_.py                                                | test_special_multigammaln                                              |      1 |       0 |        1 |
| tests/test_mvlgamma_.py                                                | test_mvlgamma_                                                         |      1 |       0 |        1 |
| tests/test_nansum.py                                                   | test_nansum                                                            |      1 |       0 |        1 |
| tests/test_nansum.py                                                   | test_nansum_dim                                                        |      1 |       0 |        1 |
| tests/test_nansum.py                                                   | test_nansum_dim_out                                                    |      1 |       0 |        1 |
| tests/test_nansum.py                                                   | test_nansum_out                                                        |      1 |       0 |        1 |
| tests/test_nansum.py                                                   | test_nansum_edge                                                       |      1 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_backward                                                          |      1 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_dispatch_and_compute                                              |      1 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_saved_hooks_and_fresh_data                                        |      1 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_nondefault_stream                                                 |      1 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_constant_mask_scale_boundaries                                    |      1 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_model_loaded_once_per_version                                     |      0 |       1 |        1 |
| tests/flagtune/test_status.py                                          | test_proposer_cache_separates_outer_package_versions                   |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_strided_nan                                        |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_empty_axis                                         |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_wide_dtype                                         |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_strided_out                                        |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_sampled_rows                                       |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_out_alias                                          |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_out_contract                                       |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_negative_output                                    |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_validate_both_outputs_before_write                 |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_inference_output_guard                             |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_shared_output_version                              |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_private_output_version                             |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_grid_stride                                        |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_column_tail                                        |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_overlapping_tail                                   |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_odd_row_pairs                                      |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_same_out                                           |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_legacy_double_nan                                  |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_negative_views                                   |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_rounded_ties                                     |      0 |       1 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_dynamic                                          |      0 |       1 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_strides_and_generator                            |      0 |       1 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_inplace_view                                     |      0 |       1 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_large_stream                                     |      0 |       1 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_negative_views                                   |      0 |       1 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_reject_before_write                              |      0 |       1 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_zero_gradient                                    |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_dynamic_prefix                           |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_strided_prefix                           |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_quantization_boundaries                  |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_special_values                           |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_multi_wave                               |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_invalid_prefix                           |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_expanded_storage                         |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_negative_view                            |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_grad_input                               |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_dispatch                                 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm                                           |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm_with_alpha                                |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm_transpose                                 |      0 |       1 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_ascend_strided_copy                                 |      0 |       1 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_ascend_storage_word_views                           |      0 |       1 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_ascend_grid_stride                                  |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_hygon_alignment                            |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_legacy_ascend_empty_table_invalid          |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_legacy_ascend_sparse_zero_dim_prefix       |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_iluvatar_max                               |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_iluvatar_masked_indices                    |      0 |       1 |        1 |
| tests/test_floor_divide.py                                             | test_floor_divide_int_zero_divisor                                     |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric_backend_distribution                                    |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric__backend_distribution                                   |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric_backend_layout_and_generator                            |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric__backend_layout_and_generator                           |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric_backend_invalid_p                                       |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric__backend_invalid_p                                      |      0 |       1 |        1 |
| tests/test_isfinite.py                                                 | test_isfinite_ascend_large_shapes                                      |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_mthreads_outlier_mean                           |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_mthreads_vendor_dispatch                      |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_contract                                                |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_strides                                                 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_special_values                                          |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_real_shape                                              |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_errors                                                  |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_exact_segments                                          |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_core_shapes                                             |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_large_normalized_extents                                |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_saved_statistics_backward                              |      0 |       1 |        1 |
| tests/test_libentry.py                                                 | test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator   |      0 |       1 |        1 |
| tests/test_libentry.py                                                 | test_enabled_flagtree_policy_propagates_contract_failures              |      0 |       1 |        1 |
| tests/test_libentry.py                                                 | test_cost_model_failures_fuse_only_auto                                |      0 |       1 |        1 |
| tests/test_libentry.py                                                 | test_auto_source_failure_warns_once_retries_and_recovers               |      0 |       1 |        1 |
| tests/test_libentry.py                                                 | test_cost_model_singleton_does_not_load_or_swallow_legacy_failure      |      0 |       1 |        1 |
| tests/test_libentry.py                                                 | test_flagtree_proposer_cache_tracks_resolved_model_version             |      0 |       1 |        1 |
| tests/test_libentry.py                                                 | test_strict_prune_auto_missing_model_retries_legacy_space              |      0 |       1 |        1 |
| tests/test_libentry.py                                                 | test_hopper_mm_config_compiles_without_runtime_registration            |      0 |       1 |        1 |
| tests/test_libentry.py                                                 | test_mul_config_compiles_and_binds_runtime_kernels                     |      0 |       1 |        1 |
| tests/test_libentry.py                                                 | test_libcache_concurrent_write_on_signal                               |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_small_boundaries                                 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_integer_dtype_raises                             |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_complex_dtype_raises                             |      0 |       1 |        1 |
| tests/test_lt_.py                                                      | test_lt__float8                                                        |      0 |       1 |        1 |
| tests/test_lt_.py                                                      | test_lt_scalar__float8                                                 |      0 |       1 |        1 |
| tests/test_lt_.py                                                      | test_lt_float8_out_of_place_reference                                  |      0 |       1 |        1 |
| tests/test_metax_index_offset.py                                       | test_metax_index_large_state_stride                                    |      0 |       1 |        1 |
| TOTAL                                                                  |                                                                        |    701 |      86 |      787 |
|                         filepath                          |                              function                              | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------------------- | ------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/test_neg_backward.py                                | test_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_dispatch_and_compute                                          |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_saved_hooks_and_fresh_data                                    |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_nondefault_stream                                             |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_negative_contiguous_gradients_with_storage_offsets            |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_forward_and_backward_match_native_zero_sign_and_nan_bits      |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_backward_has_gradient_with_respect_to_incoming_gradient       |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_neg_fake_tensor_never_reads_storage                           |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_neg_compile_forward_and_backward                              |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_neg_functionalization_preserves_inplace_update                |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_neg_direct_meta_metadata_and_gradient                         |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_neg_compile_inplace_preserves_values_and_gradient             |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_neg_graph_operator_registration                               |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_neg_compiled_cuda_graph_replays_new_values                    |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_neg_graph_keeps_higher_order_gradient                         |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_neg_without_block_pointer_api                                 |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                | test_neg_nan_payloads_and_signaling_bits                           |      1 |      0 |       0 |        1 |
| tests/test_nested_select_backward.py                      | test_nested_select_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_select_backward.py                      | test_nested_select_backward_1d_components                          |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                     | test_nested_to_padded_tensor                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                     | test_nested_to_padded_tensor_padding                               |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                     | test_nested_to_padded_tensor_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                     | test_nested_to_padded_tensor_output_size                           |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros                                                     |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_inherits_metadata                                   |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_source_is_not_read_or_mutated                       |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_dtype_override                                      |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_explicit_device                                     |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_sparse_layout                                       |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_size_argument_forms                                 |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_bool_extent                                         |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_out_resizes_buffer                                  |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_out_writes_through_strided_buffer                   |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_empty_source_still_supplies_defaults                |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_rejects_non_tensor_self                             |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_new_zeros_rejects_non_sequence_size                           |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_fill_any_uses_active_privateuse1_device                       |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                   | test_fill_any_stages_pageable_host_output_on_active_device         |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                           | test_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                           | test_dispatch_and_compute                                          |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                           | test_saved_hooks_and_fresh_data                                    |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                           | test_nondefault_stream                                             |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_dtypes                                         |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_cases                                          |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_argument_errors                                |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_rejects_bool_arguments                         |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_out                                            |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_cuda_complex                                   |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_cuda_paths                                     |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_accuracy_not_equal                                            |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_accuracy_not_equal_scalar                                     |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_float                                          |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_int                                            |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_bool                                           |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_broadcast                                      |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_identical                                      |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_scalar_spec_float                                   |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_scalar_spec_int                                     |      1 |      0 |       0 |        1 |
| tests/test_or_scalar.py                                   | test_or_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_pad.py                                         | test_pad                                                           |      1 |      0 |       0 |        1 |
| tests/test_patch_util.py                                  | test_vllm_extension_legacy_and_stable_abi_fallback                 |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle.py                               | test_pixel_shuffle                                                 |      1 |      0 |       0 |        1 |
| tests/test_polar.py                                       | test_polar                                                         |      1 |      0 |       0 |        1 |
| tests/test_prelu_kernel_backward.py                       | test_prelu_kernel_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_prelu_kernel_backward.py                       | test_prelu_kernel_backward_per_channel                             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel                                          |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_last_axis                                |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_extremes                                 |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_tie_cases                                |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_round_trip                               |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_float_zero_points                        |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_float_zero_points_tie_cases              |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_float_zero_points_qscheme_differs        |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_out                                      |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_out_matches_aten_out                     |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_out_rejects_wrong_dtype                  |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_out_noncontiguous                        |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_rejects_non_float_input                  |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_rejects_float_zero_point_non_float_input |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_rejects_bad_axis                         |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_rejects_cpu_qparams                      |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_rejects_multi_dim_qparams                |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_rejects_short_qparams                    |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_rejects_integer_scales                   |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_rejects_unsupported_dtype                |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_rejects_out_of_range_zero_point          |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_zero_point_error_matches_native          |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                        | test_quantize_per_channel_accepts_valid_zero_points                |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg                                                       |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg_                                                      |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg_backward_functional                                   |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg_backward_noncontiguous                                |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg_backward_single_kernel                                |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg_spec_float                                            |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg_spec_int_promote                                      |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg__spec                                                 |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg_scalar_params                                         |      1 |      0 |       0 |        1 |
| tests/test_range.py                                       | test_range                                                         |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_3d                                  |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                         | test_remainder_nonfinite_contract                                  |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                         | test_remainder_integer_controls                                    |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                         | test_remainder_empty_contract                                      |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                  | test_replication_pad2d_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                  | test_replication_pad2d_backward_grad_input                         |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as                                                     |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_                                                    |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_mismatched_numel                                    |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_non_broadcastable                                   |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as__non_broadcastable                                  |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_non_contiguous_template                             |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_spec_shapes                                         |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as__spec_shapes                                        |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_non_broadcast_spec_dtype                            |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_error_numel_spec                                    |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_valid_numel_spec                                    |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_empty_spec_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_non_contiguous_spec_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_spec_model_shapes                                   |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as__spec_model_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as__valid_numel_spec                                   |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                                    | test_rnn_relu                                                      |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                                    | test_rnn_relu_direct_wrapper                                       |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                                    | test_rnn_relu_direct_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                                    | test_rnn_relu_large_hidden                                         |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_csc                                          |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_bsc                                          |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_batched                                      |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_wrong_layout                                 |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out                                          |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out_resize                                   |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out_dtype_mismatch_raises                    |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                      | test_rshift_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                      | test_rshift_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                      | test_rshift_output_overloads                                       |      1 |      0 |       0 |        1 |
| tests/test_scalar_tensor.py                               | test_scalar_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                           | test_scaled_grouped_mm                                             |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                           | test_scaled_grouped_mm_fp8_core                                    |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                           | test_scaled_grouped_mm_fp8_encodings                               |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                           | test_scaled_grouped_mm_scale_before_output_cast                    |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                           | test_scaled_grouped_mm_reduction_addressing                        |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                              | test_segment_reduce_lengths                                        |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                              | test_segment_reduce_offsets                                        |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                              | test_segment_reduce_backward_lengths                               |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                              | test_segment_reduce_lengths_out                                    |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                              | test_segment_reduce_offsets_out                                    |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                              | test_segment_reduce_backward_lengths_out                           |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                              | test_segment_reduce_backward_offsets_out                           |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                              | test_segment_reduce_backward_offsets                               |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                              | test_segment_reduce_indices_unsupported                            |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_c_contiguous_stride_normal                                    |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_c_contiguous_stride_with_zero_size                            |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_f_contiguous_stride_normal                                    |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_f_contiguous_stride_with_zero_size                            |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_ordered_stride_normal                                         |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_ordered_stride_with_zero_size                                 |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_stride_order                                                  |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_shape_empty                                      |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_shape1                                           |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_shape2                                           |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_stride_empty                                     |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_stride1                                          |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_stride2                                          |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_c_contiguous_empty                                        |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_c_contiguous1                                             |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_heuristics_for_tile_size                                      |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_heuristics_for_num_warps                                      |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_transposed_is_not_viewable                     |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_keeps_transposed_layout                        |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_unit_dims_any_stride                           |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_scalar_and_empty                               |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_matches_torch_view                             |      1 |      0 |       0 |        1 |
| tests/test_sinc.py                                        | test_sinc                                                          |      1 |      0 |       0 |        1 |
| tests/test_sinc.py                                        | test_sinc_                                                         |      1 |      0 |       0 |        1 |
| tests/test_sinc.py                                        | test_sinc_spec_float                                               |      1 |      0 |       0 |        1 |
| tests/test_sinc.py                                        | test_sinc_spec_int_promote                                         |      1 |      0 |       0 |        1 |
| tests/test_sinc.py                                        | test_sinc__spec                                                    |      1 |      0 |       0 |        1 |
| tests/test_sinc.py                                        | test_sinc_special_values                                           |      1 |      0 |       0 |        1 |
| tests/test_sinc.py                                        | test_sinc_scalar_params                                            |      1 |      0 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                        | test_slow_conv2d_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                        | test_slow_conv2d_backward_dispatches_to_gems                       |      1 |      0 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                        | test_slow_conv2d_backward_output_mask_combinations                 |      1 |      0 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                        | test_slow_conv2d_backward_float64_exact                            |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d                                         |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_bias                                    |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_strided_bias                            |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_output_padding_dilation                 |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_scalar_stride                           |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                     | test_softmax_wide_inner_row                                        |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                     | test_softmax                                                       |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                     | test_softmax_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                     | test_softmax_backward_out                                          |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                     | test_softmax_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                     | test_softmax_backward_split_reduction                              |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                     | test_softmax_backward_dim_and_empty                                |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                     | test_softmax_backward_consumes_forward_output                      |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                     | test_softmax_backward_kernel_attribution                           |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                     | test_softmax_backward_out_and_strided_grad                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_matches_native_autograd                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_broadcast                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_needs_input_grad                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_zero_scalars                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_single_kernel_attribution               |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_empty_pattern                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_inference_unchanged                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py           | test_sparse_compressed_tensor_backward                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py           | test_sparse_compressed_tensor_backward_csc                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py           | test_sparse_compressed_tensor_backward_non_contiguous_values       |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py           | test_sparse_compressed_tensor_backward_needs_input_grad            |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py           | test_sparse_compressed_tensor_backward_dispatch_and_cpu_isolation  |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py           | test_sparse_compressed_tensor_infer_size_cpu_indices               |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                              | test_sparse_csr_sum                                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                              | test_sparse_csr_sum_keeps_layout_not_values                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                              | test_sparse_csr_sum_explicit_zeros                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                              | test_sparse_csr_sum_empty_input                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                              | test_sparse_csr_sum_dtype                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                              | test_sparse_csr_sum_unsorted_columns                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                              | test_sparse_csr_sum_out                                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                              | test_sparse_csr_sum_rejects_bad_request                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py              | test_sparse_mm_reduce_impl_backward                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py              | test_sparse_mm_reduce_impl_backward_output_mask                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py              | test_sparse_mm_reduce_impl_backward_empty_rows                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py              | test_sparse_mm_reduce_impl_backward_large_n                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py              | test_sparse_mm_reduce_impl_backward_rejects_strided_self           |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py              | test_sparse_mm_reduce_impl_backward_rejects_shape_mismatch         |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py              | test_sparse_mm_reduce_impl_backward_rejects_unknown_reduce         |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py              | test_sparse_mm_reduce_impl_backward_rejects_prod                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py              | test_sparse_mm_reduce_impl_backward_strided_inputs                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py              | test_dispatch_reaches_gems_impl                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_semi_structured_tile.py                 | test_sparse_semi_structured_tile                                   |      1 |      0 |       0 |        1 |
| tests/test_special_bessel_j1.py                           | test_special_bessel_j1                                             |      1 |      0 |       0 |        1 |
| tests/test_special_entr.py                                | test_special_entr                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_h.py                | test_special_hermite_polynomial_h                                  |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_h.py                | test_special_hermite_polynomial_h_scalar                           |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_h.py                | test_special_hermite_polynomial_h_out_of_range                     |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_non_tensor                                      |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_out                                             |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_negative                                        |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_nan_inf                                         |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_small_values                                    |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_out_value_ranges                                |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_out_small_int                                   |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_out_special_values                              |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_out_params                                      |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_out_broadcast                                   |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_small_int                          |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1                                    |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_out                                |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_out_rejects_integral_out           |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_zero_pole                          |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_value_ranges                       |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_int_grid                           |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_positive_grids                     |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_scalar_params                      |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_out_grid                           |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_out_zero_pole                      |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_noncontiguous                      |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_u.py      | test_special_shifted_chebyshev_polynomial_u                        |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_u.py      | test_special_shifted_chebyshev_polynomial_u_scalar_n               |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_u.py      | test_special_shifted_chebyshev_polynomial_u_                       |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py_backward_dispatch.py           | test_special_xlog1py_torch_dispatch_and_cpu_isolation              |      1 |      0 |       0 |        1 |
| tests/test_sqrt.py                                        | test_sqrt                                                          |      1 |      0 |       0 |        1 |
| tests/test_sqrt.py                                        | test_sqrt_                                                         |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_tensor_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_tensor_scalar                                             |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_tensor_tensor_                                            |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_tensor_scalar_                                            |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_scalar_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_scalar_scalar                                             |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_complex_complex                                           |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_complex_float_tensor                                      |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_complex_int_tensor                                        |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_complex_int_scalar                                        |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_contract_rejects_integer_alpha_before_writes              |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_contract_uses_result_dtype_for_alpha                      |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_contract_allows_only_cpu_scalars_across_devices           |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_contract_rejects_bool_subtraction                         |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_integral_alpha_range_before_writes                        |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_integral_alpha_range_boundary                             |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_integral_alpha_uses_promoted_dtype_for_inplace            |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_integral_alpha_scalar_abi_before_dispatch                 |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                         | test_sub_inplace_cpu_scalar_destination_stays_on_cpu               |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                                   | test_swapaxes_                                                     |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                                   | test_swapaxes__negative_dims                                       |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                                   | test_swapaxes__non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                                   | test_swapaxes__scalar_and_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                                   | test_swapaxes__aliasing                                            |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                                   | test_swapaxes__version_counter                                     |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                                   | test_swapaxes__version_counter_identity                            |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                                   | test_swapaxes__invalid_dims                                        |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                                   | test_swapaxes__expanded_overlap                                    |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                                   | test_swapaxes__int_dtypes                                          |      1 |      0 |       0 |        1 |
| tests/test_take_backward.py                               | test_take_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_take_backward.py                               | test_take_backward_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_take_backward.py                               | test_take_backward_repeated_indices                                |      1 |      0 |       0 |        1 |
| tests/test_take_backward.py                               | test_take_backward_negative_indices                                |      1 |      0 |       0 |        1 |
| tests/test_take_backward.py                               | test_take_backward_needs_input_grad                                |      1 |      0 |       0 |        1 |
| tests/test_take_backward.py                               | test_take_torch_dispatch_and_cpu_isolation                         |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d                                                   |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_kernel_padding_stride                             |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_without_bias                                      |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_default_bias                                      |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_int_kernel_and_defaults                           |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_noncontiguous_input                               |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_does_not_mutate_operands                          |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_rejects_unsupported_dtype                         |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_rejects_non_tensor_weight                         |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_rejects_rank3_weight                              |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_rejects_cin_mismatch                              |      1 |      0 |       0 |        1 |
| tests/test_threshold_.py                                  | test_threshold_                                                    |      1 |      0 |       0 |        1 |
| tests/test_topk_backward.py                               | test_topk_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz                                                         |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_edge_cases                                              |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_large_reduction                                         |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_empty_input                                             |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_single_length_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_invalid_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_int_promotion                                           |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_fp64                                                    |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_complex                                                 |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_bool                                                    |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_invalid_dx                                              |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_empty_dim_ordering                                      |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_single_length_dim_ordering                              |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_bool_complex_ordering                                   |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                       | test_trapz_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_triton_lang_helper.py                          | test_patch_missing_nearbyint_uses_rint                             |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                     | test_unflatten_dense_tensors                                       |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                     | test_unflatten_dense_tensors_metadata                              |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                     | test_unflatten_dense_tensors_strided_flat                          |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                     | test_unflatten_dense_tensors_exceeds_flat                          |      1 |      0 |       0 |        1 |
| tests/test_unique_consecutive.py                          | test_accuracy_unique_consecutive                                   |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_vjp                                                           |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_registered_forward_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_masked_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_index_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_fresh_gradients                                      |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_current_stream_and_hooks                             |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_saved_tensor_hook_layout                             |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_negative_indices_value_gradients                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa                                         |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_uint8_and_layout                        |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_transposed_input                        |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_out                                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_vec                                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_vec_requires_one_size                   |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py                 | test_upsample_nearest3d_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py                 | test_upsample_nearest3d_backward_with_scales                       |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py                 | test_upsample_nearest3d_backward_grad_input                        |      1 |      0 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py               | test_upsample_trilinear3d_backward                                 |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py          | test_value_selecting_reduction_backward                            |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py          | test_value_selecting_reduction_backward_max_dim                    |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py          | test_value_selecting_reduction_backward_min_dim                    |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_fresh_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_bumps_on_inplace_ops                                  |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_inplace_under_no_grad                                 |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_views_share_base_counter                              |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_noncontiguous_and_strided_views                       |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_dtype_sweep                                           |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_sparse_layouts                                        |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_inference_mode_raises                                 |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_meta_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_matches_reference_table                               |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_dispatch_sentinel_composite_key                       |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_disjoint_from_native_neighbors                        |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_non_tensor_input                                      |      1 |      0 |       0 |        1 |
| tests/test_version.py                                     | test_version_bump_sequence_matches_native                          |      1 |      0 |       0 |        1 |
| tests/test_weight_norm.py                                 | test_weight_norm                                                   |      1 |      0 |       0 |        1 |
| tests/test_xor.py                                         | test_xor                                                           |      1 |      0 |       0 |        1 |
| tests/test_xor.py                                         | test_xor_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_ascend_paths                                   |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_ascend_sparse_group_fallback                   |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_ascend_bfloat16_special_values                 |      0 |      0 |       1 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_fp8                                            |      0 |      0 |       1 |        1 |
| tests/test_rad2deg.py                                     | test_rad2deg_spec_fp8                                              |      0 |      0 |       1 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_edge                         |      0 |      0 |       1 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_dynamic                      |      0 |      0 |       1 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_large_grid                   |      0 |      0 |       1 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_invalid_padding              |      0 |      0 |       1 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_cancellation                 |      0 |      0 |       1 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_spec_fp8                                            |      0 |      0 |       1 |        1 |
| tests/test_sinc.py                                        | test_sinc_spec_fp8                                                 |      0 |      0 |       1 |        1 |
| tests/test_sinc.py                                        | test_sinc__spec_fp8                                                |      0 |      0 |       1 |        1 |
| tests/test_softmax.py                                     | test_softmax_backward_half_to_float                                |      0 |      0 |       1 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_float8                                          |      0 |      0 |       1 |        1 |
| tests/test_special_log1p.py                               | test_special_log1p_out_float8                                      |      0 |      0 |       1 |        1 |
| tests/test_special_modified_bessel_k1.py                  | test_special_modified_bessel_k1_float8                             |      0 |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py           | test_stage_deepseek_v4_mega_moe_inputs_accuracy                    |      0 |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py           | test_stage_deepseek_v4_mega_moe_inputs_rejects_bad_hidden_size     |      0 |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_large_upsample_axis                     |      0 |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_declines_oversized_tiles                |      0 |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_dispatch                                |      0 |      0 |       1 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_strided_tensor_and_scalar                           |      0 |      1 |       0 |        1 |
| TOTAL                                                     |                                                                    |    383 |      1 |      22 |      406 |
