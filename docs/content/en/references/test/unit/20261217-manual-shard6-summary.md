|                                filepath                                |                                 function                                  | passed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/core/test_ref_as_candidate.py                                    | test_default_candidate_is_the_current_public_export                       |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_reference_candidate_does_not_lookup_the_public_export                |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_missing_reference_is_explicit_before_any_candidate_lookup            |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_omitted_reference_and_nested_mode_restoration                        |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_real_hooks_ref_mode_full_grid_and_call_report                        |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_real_hooks_default_and_external_overrides                            |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_missing_declaration_fails_only_when_enabled_and_selected             |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_missing_or_unused_contract_cannot_pass                               |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_fixture_calls_do_not_replace_body                                    |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_fixture_contract_errors_are_failed_in_json                           |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_valid_reference_capability_skip_is_not_validation                    |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_actual_benchmark_methods_require_reference_invocation                |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_options_are_validated_only_when_enabled                              |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_stable_state_skips_mode_resolution_and_device_changes_recheck        |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_expired_auto_failure_invalidates_dispatch_even_after_idle            |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_environment_changes_recheck_and_removal_restores_state               |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_changed_mode_clears_compiled_entries                                 |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_failed_resolution_is_not_cached                                      |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_api_include_state_and_registry_changes_invalidate                    |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_live_mode_switches_preserve_default_cost_and_expanded                |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_invalid_live_setting_raises_until_fixed                              |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_explicit_default_ignores_irrelevant_model_and_include_changes        |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_model_source_is_not_a_mode_selection_dependency                      |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_auto_fuse_invalidates_all_entries_for_the_same_model                 |      1 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_status_uses_stderr_and_flush                                         |      1 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_exception_chain_redacts_url_secrets                                  |      1 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_status_closed_stream_does_not_fail                                   |      1 |       0 |        1 |
| tests/test__addmm_activation.py                                        | test_addmm_activation                                                     |      1 |       0 |        1 |
| tests/test__addmm_activation.py                                        | test_addmm_activation_out                                                 |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual                                                  |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_alias                                            |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_level                                            |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_non_float_dtypes                                 |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_no_active_level                                  |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_shape_mismatch                                   |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_non_contiguous                                   |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_double_dual_rejected                             |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_dispatch_stability                               |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_requires_grad_primal                             |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_reentry_guard_requires_inference_mode            |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_inference_mode                                   |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override           |      1 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_registration_wiring                              |      1 |       0 |        1 |
| tests/test__sobol_engine_scramble_.py                                  | test_sobol_engine_scramble_                                               |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward                                                 |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_shapes                                          |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_dim_forms                                       |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_dim_forms_large                                 |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_zero_nnz_and_zero_axis                          |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_noncontiguous                                   |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_stored_offsets                                  |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_out                                             |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_uncoalesced_self                                |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_duplicate_coordinates                           |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_special_values                                  |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_copy_special_values                             |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_regather_rejects_non_float_dtypes               |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_negative_dense_self                             |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_negative_out_of_range_dim                       |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_negative_aliased_dim                            |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test__sparse_sum_backward_negative_sparse_grad_for_summed_dims            |      1 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                     | test_sparse_sum_backward_dispatch                                         |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos                                                                 |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward                                                        |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_registered_dispatch                                    |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_special_values                                         |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_empty                                                  |      1 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_fused_kernel_count                                     |      1 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_accuracy                                         |      1 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_list_output_size                                 |      1 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_edge_cases                                       |      1 |       0 |        1 |
| tests/test_add_rms_norm.py                                             | test_add_rms_norm                                                         |      1 |       0 |        1 |
| tests/test_addmm_.py                                                   | test_addmm_                                                               |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_backward                                                       |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_backward_noncontiguous                                         |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_backward_registered_dispatch                                   |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_backward_preserves_forward_view_semantics                      |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_backward_single_kernel                                         |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_metadata                                                  |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_mutation_propagates                                       |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_metadata_layouts                                          |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_expanded_input                                            |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_zero_numel                                                |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_zero_dim                                                  |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_storage_offset                                            |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_mutation_propagates_layouts                               |      1 |       0 |        1 |
| tests/test_alias.py                                                    | test_alias_view_non_contiguous                                            |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax                                                              |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_accuracy_aminmax_no_dim                                              |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax                                                             |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_zero                                                        |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_inf                                                         |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_int                                                         |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_scalar                                                      |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_out                                                         |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_nan                                               |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_non_contiguous                                    |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_out_resizes_and_aliases                           |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_out_rejects_mismatch                              |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_empty_matches_aten                                |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_coordinate_view                                              |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_no_dim_strided                                               |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward                                                     |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_ties                                                |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_zero_ties_in_tail                                   |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_selective_gradient                                  |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_noncontiguous_and_nan                               |      1 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_single_kernel                                       |      1 |       0 |        1 |
| tests/test_arange.py                                                   | test_arange                                                               |      1 |       0 |        1 |
| tests/test_arange.py                                                   | test_arange_default_floating_dtype                                        |      1 |       0 |        1 |
| tests/test_arange.py                                                   | test_arange_fp64_scalar_bits                                              |      1 |       0 |        1 |
| tests/test_arange.py                                                   | test_arange_scalar_conversion_and_length                                  |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2                                                              |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_                                                             |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2__integer_rejects                                             |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_special_values                                               |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_broadcast                                                    |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_range                                                        |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_integer                                                      |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_all_integer                                                  |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_boundary_values                                              |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_noncontiguous                                                |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2_zero_size                                                    |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2__range                                                       |      1 |       0 |        1 |
| tests/test_arctan2.py                                                  | test_arctan2__noncontiguous                                               |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy                                             |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_default_storage_offset                      |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_noncontiguous                           |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_resizes                                 |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_aliases_input                           |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                   |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_float8_byte_path                            |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_float8_byte_path                        |      1 |       0 |        1 |
| tests/test_atan2_.py                                                   | test_atan2_                                                               |      1 |       0 |        1 |
| tests/test_atleast_3d.py                                               | test_atleast_3d                                                           |      1 |       0 |        1 |
| tests/test_atleast_3d.py                                               | test_atleast_3d_nan_inf                                                   |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_baddbmm_backward                                                     |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_backward_real_dispatch                                               |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_backward_uses_gems_compute                                           |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_cached_numeric_backward_uses_new_gradients                           |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_matrix_backward_full_benchmark_sizes                                 |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_matrix_backward_saved_tensor_hooks_restore_strides                   |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_matrix_backward_single_matrix_requires_grad                          |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_baddbmm_backward_bias_layout_cache                                   |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_numeric_backward_cached_launch_uses_forward_stream                   |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_backward_matches_cpu_fp64_with_tf32                                  |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_scalar_bias_reduction_keeps_opmath_partials                          |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                         | test_scalar_bias_nonfinite_scale_masks_padding                            |      1 |       0 |        1 |
| tests/test_batch_norm_impl_index.py                                    | test__batch_norm_impl_index                                               |      1 |       0 |        1 |
| tests/test_bernoulli_backward.py                                       | test_bernoulli_backward                                                   |      1 |       0 |        1 |
| tests/test_bernoulli_backward.py                                       | test_backward_real_dispatch                                               |      1 |       0 |        1 |
| tests/test_bernoulli_backward.py                                       | test_backward_uses_gems_compute                                           |      1 |       0 |        1 |
| tests/test_bernoulli_backward.py                                       | test_bernoulli_zero_vjp_does_not_read_upstream                            |      1 |       0 |        1 |
| tests/test_bincount.py                                                 | test_accuracy_bincount                                                    |      1 |       0 |        1 |
| tests/test_bincount.py                                                 | test_accuracy_bincount_with_weights                                       |      1 |       0 |        1 |
| tests/test_bincount.py                                                 | test_accuracy_bincount_with_minlength                                     |      1 |       0 |        1 |
| tests/test_bincount.py                                                 | test_accuracy_bincount_empty                                              |      1 |       0 |        1 |
| tests/test_bincount.py                                                 | test_accuracy_bincount_single                                             |      1 |       0 |        1 |
| tests/test_bincount.py                                                 | test_accuracy_bincount_all_zeros                                          |      1 |       0 |        1 |
| tests/test_bincount.py                                                 | test_accuracy_bincount_weights_edge_cases                                 |      1 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                                        | test_bitwise_or_scalar                                                    |      1 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                                        | test_bitwise_or_scalar_                                                   |      1 |       0 |        1 |
| tests/test_blackman_window.py                                          | test_blackman_window                                                      |      1 |       0 |        1 |
| tests/test_blackman_window.py                                          | test_blackman_window_periodic                                             |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod                                                       |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_int_bool                                              |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_sequence_form                                         |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_row_order                                             |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_backward                                              |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_nan_inf                                               |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_rejects_empty_list                                    |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_rejects_multidim_input                                |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_rejects_mixed_device                                  |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_rejects_mixed_dtype                                   |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_rejects_non_tensor                                    |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                                           | test_cartesian_prod_backward_mixed_requires_grad                          |      1 |       0 |        1 |
| tests/test_cast_Short.py                                               | test_cast_Short                                                           |      1 |       0 |        1 |
| tests/test_cast_Short.py                                               | test_cast_Short_strided                                                   |      1 |       0 |        1 |
| tests/test_cast_Short.py                                               | test_cast_Short_complex_real_component                                    |      1 |       0 |        1 |
| tests/test_cdist_forward.py                                            | test_cdist_forward                                                        |      1 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_channel_shuffle_backward                                             |      1 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_real_dispatch                                               |      1 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_uses_gems_compute                                           |      1 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_cached_launch_stream_and_fresh_values                       |      1 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_keeps_first_order_contract                                  |      1 |       0 |        1 |
| tests/test_chunk_cat.py                                                | test_chunk_cat_1d                                                         |      1 |       0 |        1 |
| tests/test_chunk_cat.py                                                | test_chunk_cat_2d_dim0                                                    |      1 |       0 |        1 |
| tests/test_chunk_cat.py                                                | test_chunk_cat_2d_dim1                                                    |      1 |       0 |        1 |
| tests/test_chunk_cat.py                                                | test_chunk_cat_multiple_tensors                                           |      1 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip                                                        |      1 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_                                                       |      1 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_low_precision                                          |      1 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip__low_precision                                         |      1 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_value_ranges                                           |      1 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip__value_ranges                                          |      1 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_value_ranges_byte                                      |      1 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_scalar_conversion                                      |      1 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_dtype_extremes                                         |      1 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_nan_propagation                                        |      1 |       0 |        1 |
| tests/test_column_stack.py                                             | test_column_stack                                                         |      1 |       0 |        1 |
| tests/test_column_stack.py                                             | test_column_stack_out                                                     |      1 |       0 |        1 |
| tests/test_column_stack.py                                             | test_exception_column_stack                                               |      1 |       0 |        1 |
| tests/test_column_stack.py                                             | test_column_stack_rejects_mismatched_rank                                 |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test_conj_physical                                                        |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test_conj_physical_complex                                                |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test__conj_physical_layout_parity                                         |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test__conj_physical_real_does_not_alias                                   |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test__conj_physical_conj_bit_input                                        |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test__conj_physical_empty                                                 |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test__conj_physical_matches_backward_formula                              |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test__conj_physical_out_layout_parity                                     |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test__conj_physical_out_non_contiguous                                    |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test__conj_physical_out_resizes                                           |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test__conj_physical_out_rejects_wrong_dtype                               |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test_conj_physical_backward_                                              |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test_conj_physical_backward_expanded_grad                                 |      1 |       0 |        1 |
| tests/test_conj_physical.py                                            | test_conj_physical_backward_noncontiguous_input                           |      1 |       0 |        1 |
| tests/test_conv_depthwise2d.py                                         | test_conv_depthwise2d                                                     |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr                                      |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr_out_int32_grid                       |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr_scalar_input                         |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr_offset_view                          |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr_out                                  |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr_out_offset_view                      |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr_rejects_non_vector                   |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr_rejects_unsupported_dtype            |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr_rejects_negative_size                |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr_rejects_invalid_size                 |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr_rejects_invalid_out_int32            |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                          | test_convert_indices_from_coo_to_csr_rejects_out_dtype_mismatch           |      1 |       0 |        1 |
| tests/test_convolution_overrideable.py                                 | test_convolution_overrideable                                             |      1 |       0 |        1 |
| tests/test_convolution_overrideable.py                                 | test_convolution_overrideable_transposed                                  |      1 |       0 |        1 |
| tests/test_convolution_overrideable.py                                 | test_convolution_overrideable_out                                         |      1 |       0 |        1 |
| tests/test_corrcoef.py                                                 | test_corrcoef                                                             |      1 |       0 |        1 |
| tests/test_corrcoef.py                                                 | test_corrcoef_1d                                                          |      1 |       0 |        1 |
| tests/test_corrcoef.py                                                 | test_corrcoef_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_cross_attention_matches_reference                                    |      1 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_cross_attention_mask_contract                                        |      1 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_fully_masked_rows_are_exact_zero                                     |      1 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_noncontiguous_qkv_and_mask                                           |      1 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_cross_attention_validation_contract                                  |      1 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_head_dimension_upper_bound                                           |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward                                             |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_dropout_pos_rejected                        |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_dropout_neg_degrades_to_zero                |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_attn_bias_shapes                            |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_dual_dim_bias                               |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_onesided_cumseq_rejected                    |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_varlen_rejected                             |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_value_head_dim                              |      1 |       0 |        1 |
| tests/test_cudnn_convolution_transpose.py                              | test_cudnn_convolution_transpose                                          |      1 |       0 |        1 |
| tests/test_cudnn_convolution_transpose.py                              | test_cudnn_convolution_transpose_padding_lt_output_padding                |      1 |       0 |        1 |
| tests/test_cummin.py                                                   | test_cummin                                                               |      1 |       0 |        1 |
| tests/test_cummin.py                                                   | test_cummin_with_nan                                                      |      1 |       0 |        1 |
| tests/test_deg2rad_backward.py                                         | test_deg2rad_backward                                                     |      1 |       0 |        1 |
| tests/test_deg2rad_backward.py                                         | test_deg2rad_backward_functional                                          |      1 |       0 |        1 |
| tests/test_deg2rad_backward.py                                         | test_deg2rad_backward_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_diag_embed.py                                               | test_accuracy_diag_embed                                                  |      1 |       0 |        1 |
| tests/test_diag_embed.py                                               | test_diag_embed_backward                                                  |      1 |       0 |        1 |
| tests/test_diag_embed.py                                               | test_diag_embed_backward_default_dims                                     |      1 |       0 |        1 |
| tests/test_diag_embed.py                                               | test_diag_embed_backward_non_contiguous                                   |      1 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma                                                              |      1 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma_byte                                                         |      1 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma_int_rejects_inplace                                          |      1 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma_value_ranges                                                 |      1 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma_params                                                       |      1 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma_broadcast                                                    |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_accuracy                                                        |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_broadcast                                                       |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_non_contiguous                                                  |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_negative_p                                                      |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_fp64                                                            |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty                                                           |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty_raises                                                    |      1 |       0 |        1 |
| tests/test_dropout_.py                                                 | test_dropout_                                                             |      1 |       0 |        1 |
| tests/test_dropout_.py                                                 | test_dropout__noop                                                        |      1 |       0 |        1 |
| tests/test_elu.py                                                      | test_elu                                                                  |      1 |       0 |        1 |
| tests/test_elu.py                                                      | test_elu_                                                                 |      1 |       0 |        1 |
| tests/test_elu.py                                                      | test_elu_backward                                                         |      1 |       0 |        1 |
| tests/test_embedding_renorm_.py                                        | test_embedding_renorm_                                                    |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq                                                                   |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_scalar                                                            |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_integer_precision                                                 |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_scalar_integer_precision                                          |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_scalar_float_scalar                                               |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_range                                                             |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_broadcast                                                         |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_special_values                                                    |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_scalar_range                                                      |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_scalar_wrapped_number                                             |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_scalar_special_values                                             |      1 |       0 |        1 |
| tests/test_exp2.py                                                     | test_special_exp2                                                         |      1 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2                                                                 |      1 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2_                                                                |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py                | test_fake_quantize_learnable_per_tensor_affine                            |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py                | test_fake_quantize_learnable_per_tensor_affine_grad_factor                |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_rounding                                |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_extreme_values                          |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams             |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams_disabled    |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor                                                          |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar                                                          |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_out                                                      |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_out                                                      |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_                                                         |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_backward_                                                       |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_backward                                                        |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_value_gradient_mixed_dtype                               |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_double_backward                                          |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_sliced_view                                              |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_                                                                |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_sliced_view_tensor                                              |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_strided_view                                             |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_strided_view                                             |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors                                                |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_shapes                                         |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_int_bool                                       |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_zero_sized                                     |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_element_order                                  |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_non_contiguous                                 |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_mixed_dtype                                    |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_empty_list                                     |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_single_non_contiguous                          |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_nan_inf                                        |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_rejects_non_tensor_element                     |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax                                                                 |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_with_nan                                                        |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out                                                             |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_range                                                           |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_broadcast                                                       |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_nan_injection_grid                                              |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_special_values                                                  |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out_range                                                       |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out_broadcast                                                   |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out_strided                                                     |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_empty_and_zero_dim                                              |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_ords                                           |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_list                                           |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_zero_tensor                                    |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_inf_tie                                        |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_inf_tie_large                                  |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_nan                                            |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_non_contiguous                                 |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_empty                                          |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_mixed_dtypes                                   |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_ord0_raises                                    |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_length_mismatch                                |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_int_rejected                                   |      1 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                                    | test_fractional_max_pool2d                                                |      1 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                                    | test_fractional_max_pool2d_backward                                       |      1 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py                  | test_functional_sym_constrain_range_for_size                              |      1 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fake_quant.py                          | test_accuracy_fused_moving_avg_obs_fake_quant                             |      1 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd                                                                  |      1 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_out                                                              |      1 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_special_values                                                   |      1 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_empty                                                            |      1 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_noncontiguous_broadcast                                          |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf                                                                |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_non_contiguous                                                 |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_return_structure                                               |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_zero_and_tiny_sizes                                            |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_backward                                                       |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_backward_batched                                               |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_backward_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_backward_dtypes_and_tau_only                                   |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_backward_independent_reference                                 |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_backward_strided_gradcheck                                     |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_backward_dispatch_and_cpu_isolation                            |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal                                                        |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar                                                 |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar_byte                                            |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_                                                       |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__byte                                                  |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__byte_scalar                                           |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar_                                                |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__byte                                           |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__float_range                                           |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_range                                             |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__float_scalar_params                                   |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_scalar_params                                     |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__same_value_extremes                                   |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__float_range                                    |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__int_range                                      |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_scalar_float_wrap                                 |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar_                                                           |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__byte                                                      |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__float_range                                               |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__int_range                                                 |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__float_scalar_params                                       |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__int_scalar_params                                         |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__same_value_extremes                                       |      1 |       0 |        1 |
| tests/test_hardswish.py                                                | test_hardswish_                                                           |      1 |       0 |        1 |
| tests/test_hardswish.py                                                | test_hardswish                                                            |      1 |       0 |        1 |
| tests/test_hardswish.py                                                | test_hardswish_out                                                        |      1 |       0 |        1 |
| tests/test_hardswish.py                                                | test_hardswish_special_values                                             |      1 |       0 |        1 |
| tests/test_heaviside.py                                                | test_heaviside_tensor                                                     |      1 |       0 |        1 |
| tests/test_heaviside.py                                                | test_heaviside_out                                                        |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors                                         |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_weighted                                |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density                                 |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_weighted                        |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_non_uniform_bins                        |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins                               |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins_multidim                      |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins_density_weighted              |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_higher_dim_input                        |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_outliers                                |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_boundary_edges                          |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_dims                                    |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out                                     |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_weighted                            |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_bin_edge_precision                      |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_zero_total                      |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_signed_weights                  |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_weight_dtype_mismatch                   |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_resize                              |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_dtype_mismatch                      |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_non_contiguous                      |      1 |       0 |        1 |
| tests/test_i0.py                                                       | test_i0                                                                   |      1 |       0 |        1 |
| tests/test_i0.py                                                       | test_i0_                                                                  |      1 |       0 |        1 |
| tests/test_i0.py                                                       | test_i0_out                                                               |      1 |       0 |        1 |
| tests/test_i0.py                                                       | test_i0_backward                                                          |      1 |       0 |        1 |
| tests/test_ilshift.py                                                  | test_ilshift                                                              |      1 |       0 |        1 |
| tests/test_ilshift.py                                                  | test_ilshift_int8                                                         |      1 |       0 |        1 |
| tests/test_ilshift.py                                                  | test_ilshift_range                                                        |      1 |       0 |        1 |
| tests/test_ilshift.py                                                  | test_ilshift_broadcast_shift_counts                                       |      1 |       0 |        1 |
| tests/test_ilshift.py                                                  | test_ilshift_broadcast                                                    |      1 |       0 |        1 |
| tests/test_ilshift.py                                                  | test_ilshift_scalar_shift                                                 |      1 |       0 |        1 |
| tests/test_ilshift.py                                                  | test_ilshift_zero_count_range                                             |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_acc_false                                                  |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_acc_true                                                   |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__acc_false                                                 |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__acc_true                                                  |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_error_all_none                                             |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__error_all_none                                            |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_mixed_none_and_tensor                                      |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__large_n_grid                                              |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__generated_grid_is_capped_and_stride_covers_all_tiles      |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_mthreads_index_put__generated_kernel_widens_offsets_and_caps_grid    |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__large_strided_offset                                      |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__bf16_strided_boundary                                     |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__single_element_index                                      |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_backward                                                   |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__empty_selection_noop                                      |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__negative_index_wraps                                      |      1 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__half_accumulate_duplicates                                |      1 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py                  | test_infinitely_differentiable_gelu_backward                              |      1 |       0 |        1 |
| tests/test_ior_tensor.py                                               | test_ior_tensor                                                           |      1 |       0 |        1 |
| tests/test_isin.py                                                     | test_accuracy_isin                                                        |      1 |       0 |        1 |
| tests/test_isin.py                                                     | test_accuracy_isin_scalar_tensor                                          |      1 |       0 |        1 |
| tests/test_isin.py                                                     | test_accuracy_isin_tensor_scalar                                          |      1 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py                           | test_jagged_to_padded_dense_forward                                       |      1 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py                           | test_jagged_to_padded_dense_forward_padding                               |      1 |       0 |        1 |
| tests/test_lcm.py                                                      | test_lcm                                                                  |      1 |       0 |        1 |
| tests/test_lcm.py                                                      | test_lcm_low_precision                                                    |      1 |       0 |        1 |
| tests/test_lerp.py                                                     | test_lerp                                                                 |      1 |       0 |        1 |
| tests/test_lerp.py                                                     | test_lerp_                                                                |      1 |       0 |        1 |
| tests/test_lerp.py                                                     | test_lerp_scalar                                                          |      1 |       0 |        1 |
| tests/test_lerp.py                                                     | test_lerp_scalar_                                                         |      1 |       0 |        1 |
| tests/test_lerp.py                                                     | test_lerp_tensor_backward                                                 |      1 |       0 |        1 |
| tests/test_lerp.py                                                     | test_lerp_scalar_backward                                                 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_generic_and_cached_binding_agree                                     |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_current_tensors_and_unspecialized_values_are_not_frozen              |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_defaults_and_explicit_keyword_values_share_correct_plan              |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_unspecialized_integer_width_matches_generic                          |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry                 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_cached_binding_preserves_backend_tensor_specialization               |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_custom_constexpr_uses_generic_fallback                               |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_hooks_receive_current_arguments                                      |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_replaced_kernel_cache_entry_refreshes_launch_constants               |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_launch_plan_does_not_retain_input_tensors                            |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_offline_benchmark_clear_also_releases_launch_plans                   |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_cached_binding_requires_explicit_opt_in                              |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_unsupported_triton_uses_generic_binding                              |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_disabled_binding_does_not_enter_fast_path                            |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_cold_launch_uses_generic_path                                        |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_cached_binding_preserves_custom_specialization_key                   |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_binding_plans_are_scoped_to_device                                   |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_mode_change_clears_cached_binding_plans                              |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                                    | test_linalg_cross_backward                                                |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                                    | test_linalg_cross_backward_partial_grad                                   |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                                    | test_linalg_cross_backward_noncontiguous                                  |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                                    | test_linalg_cross_backward_large_reduction                                |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                                    | test_linalg_cross_backward_empty                                          |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                                    | test_linalg_cross_backward_complex                                        |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                                    | test_linalg_cross_backward_reused_graph_unaligned_gradient                |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv                                                           |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_empty                                                     |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_noncontiguous                                             |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_round_trip                                                |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_row_swap_pivoting                                         |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_batch_independence                                        |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_binds_single_argument                                     |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_invalid_shape                                             |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_rejects_low_precision                                     |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_singular_does_not_hang_or_crash                           |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_rejects_complex                                           |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_fp64_preserved                                            |      1 |       0 |        1 |
| tests/test_linalg_inv.py                                               | test_linalg_inv_autograd_input_is_detached                                |      1 |       0 |        1 |
| tests/test_linalg_lu.py                                                | test_linalg_lu                                                            |      1 |       0 |        1 |
| tests/test_linalg_lu.py                                                | test_linalg_lu_out                                                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_random                                             |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_random_batch                                       |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_large_norm                                         |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_tiny_norm                                          |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_multitile_a6                                       |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_nan                                                |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_batch_consistency                                  |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_diagonal                                           |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_zero                                               |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_one_by_one                                         |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_empty                                              |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_errors                                             |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_out                                                |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_out_errors                                         |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                              | test_vector_1d                                                            |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                              | test_vector_nd                                                            |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                              | test_matrix_2d                                                            |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                              | test_matrix_2d_svd                                                        |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                              | test_matrix_batch                                                         |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                              | test_keepdim_dtype                                                        |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                              | test_bad_dim_length_rejected                                              |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                              | test_ord_without_dim_requires_1d_2d                                       |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                              | test_unsupported_matrix_ord_rejected                                      |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                              | test_fro_on_1d_rejected                                                   |      1 |       0 |        1 |
| tests/test_linalg_solve.py                                             | test_linalg_solve                                                         |      1 |       0 |        1 |
| tests/test_linalg_solve.py                                             | test_linalg_solve_batched                                                 |      1 |       0 |        1 |
| tests/test_linalg_vander.py                                            | test_linalg_vander                                                        |      1 |       0 |        1 |
| tests/test_linalg_vander.py                                            | test_linalg_vander_with_N                                                 |      1 |       0 |        1 |
| tests/test_linalg_vander.py                                            | test_linalg_vander_complex                                                |      1 |       0 |        1 |
| tests/test_linalg_vander.py                                            | test_linalg_vander_with_N_complex                                         |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p                                                                |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_value_ranges                                                   |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_noncontiguous                                                  |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_                                                               |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p__value_ranges                                                  |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward                                                       |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_expanded_grad                                         |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_special_values                                        |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_matches_aten_rounding                                 |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_via_torch_dispatch                                    |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_fused_kernel_count                                    |      1 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                                     | test_log_sigmoid_backward                                                 |      1 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                                     | test_log_sigmoid_backward_out                                             |      1 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                                     | test_log_sigmoid_backward_out_noncontiguous                               |      1 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                                     | test_log_sigmoid_backward_contiguous_buffer                               |      1 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                                     | test_log_sigmoid_backward_out_contiguous_buffer                           |      1 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                                     | test_log_sigmoid_backward_via_autograd                                    |      1 |       0 |        1 |
| tests/test_logical_and.py                                              | test_logical_and                                                          |      1 |       0 |        1 |
| tests/test_logical_and.py                                              | test_logical_and_                                                         |      1 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward                                          |      1 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_logsumexp_backward_matches_aten_composite                            |      1 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward_large_and_neg_inf                        |      1 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward_non_contiguous                           |      1 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward_empty_reduction                          |      1 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_logsumexp_backward_no_grad_input                                     |      1 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp                                                   |      1 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_logsumexp_backward_high_rank_and_duplicate_dims                      |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                                | test_lu_unpack                                                            |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                                | test_lu_unpack_unpack_data_false                                          |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                                | test_lu_unpack_unpack_pivots_false                                        |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                                | test_lu_unpack_batched                                                    |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                                | test_lu_unpack_out                                                        |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                                | test_lu_unpack_backward                                                   |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                                | test_lu_unpack_backward_entry                                             |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                                | test_lu_unpack_backward_batched                                           |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                                | test_lu_unpack_backward_nondifferentiable_outputs                         |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                                | test_lu_unpack_backward_dispatch                                          |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill                                                          |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_                                                         |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_scalar                                                   |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_scalar_                                                  |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_mutual_broadcast_and_wide_values                         |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_precise_scalar_and_complex                               |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_inplace_view_preserves_outside_storage                   |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_graph_reads_changed_scalar_and_mask                      |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_tensor_checked_conversion_before_writes                  |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_fp64_scalar_overflow_checked                             |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_legal_tensor_checked_conversions                         |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_negative_floating_scalar_to_uint8_rejected               |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_complex_lazy_views                                       |      1 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_complex_aliasing_device_scalar_is_snapshotted            |      1 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward                                                      |      1 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward_self_only                                            |      1 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward_other_only                                           |      1 |       0 |        1 |
| tests/test_max_pool1d.py                                               | test_max_pool1d                                                           |      1 |       0 |        1 |
| tests/test_max_pool1d.py                                               | test_max_pool1d_default_stride                                            |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum                                                              |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_cpu_scalar_operand                                           |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_cpu_scalar_precision                                         |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_rejects_non_scalar_cpu_operand                               |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_backward                                                     |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_backward_ties                                                |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_backward_special_values                                      |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_backward_signed_zeros                                        |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_backward_single_sided                                        |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_backward_broadcast                                           |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_backward_expanded_grad                                       |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_backward_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_backward_mixed_dtype                                         |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_backward_float64                                             |      1 |       0 |        1 |
| tests/test_maximum.py                                                  | test_maximum_backward_empty_broadcast                                     |      1 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_bad_shape                               |      1 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_unsupported_dtype                       |      1 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_bad_padding                             |      1 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_bad_stride                              |      1 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_bad_groups                              |      1 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_bad_input_size                          |      1 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_none_operand                            |      1 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_dense_operand                           |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim                                                              |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_int_dtype                                                    |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_intlist_overload                                             |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_identity                                                     |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_result_aliases_input                                         |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_non_contiguous_input                                         |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_empty_tensor                                                 |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_autograd                                                     |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_out_of_range                                                 |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_destination_out_of_range                                     |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_length_mismatch                                              |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_repeated_axis                                                |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_0d_out_of_range                                              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward                                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_empty_batch                           |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_noncontiguous                         |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_nan_and_inf                           |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_large_class_watchdog_path             |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_large_class_full_target               |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_large_class_duplicate                 |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_large_class_duplicate_tail            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_large_class_empty_prefix              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_large_class_bucket_boundaries         |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_many_rows_target_length_reduce        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_invalid_target_values_raise           |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_invalid_after_distant_sentinel_raises |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_invalid_target_metadata_raises        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_invalid_input_shape_raises            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_backward                              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_backward_dtypes                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                           | test_multilabel_margin_loss_forward_backward_single_kernel                |      1 |       0 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num_                                                          |      1 |       0 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num__low_precision                                            |      1 |       0 |        1 |
| tests/test_narrow_copy.py                                              | test_narrow_copy                                                          |      1 |       0 |        1 |
| tests/test_narrow_copy.py                                              | test_narrow_copy_negative_start                                           |      1 |       0 |        1 |
| tests/test_narrow_copy.py                                              | test_narrow_copy_full_slice                                               |      1 |       0 |        1 |
| tests/test_narrow_copy.py                                              | test_narrow_copy_1d                                                       |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                              | test_native_multi_head_attention                                          |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                              | test_native_multi_head_attention_self_attention                           |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                              | test_native_multi_head_attention_no_weights                               |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                              | test_native_multi_head_attention_no_average                               |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                              | test_native_multi_head_attention_src_mask                                 |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                              | test_native_multi_head_attention_key_padding_mask                         |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                              | test_native_multi_head_attention_generic_mask                             |      1 |       0 |        1 |
| tests/test_negative_.py                                                | test_negative_                                                            |      1 |       0 |        1 |
| tests/test_negative_.py                                                | test_negative__low_precision                                              |      1 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_model_loaded_once_per_version                                        |      0 |       1 |        1 |
| tests/flagtune/test_status.py                                          | test_proposer_cache_separates_outer_package_versions                      |      0 |       1 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_fp8                                                    |      0 |       1 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip__fp8                                                   |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_scale                                       |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8                                                    |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_dtypes_tails                                       |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_changing_expert_rows                               |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_fp8_partial_n_tile                                 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_native                         |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_int8_extremes                  |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_pipeline                       |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_changing_expert_rows           |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_async                          |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_gemv_cache_tail                |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes                 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_fp8_encodings                 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation             |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups        |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes                 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_pipeline                      |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation             |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups        |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_changing_expert_rows          |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_specialized_paths             |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_gemv_long_runs                |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_rejects_bad_input             |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_split_k_fallback              |      0 |       1 |        1 |
| tests/test_log1p.py                                                    | test_log1p_float8                                                         |      0 |       1 |        1 |
| tests/test_masked_fill.py                                              | test_metax_masked_fill_broadcast_expands_input                            |      0 |       1 |        1 |
| tests/test_masked_fill.py                                              | test_metax_masked_fill_preserves_dtype_precision                          |      0 |       1 |        1 |
| tests/test_masked_fill.py                                              | test_metax_masked_fill_rejects_invalid_arguments                          |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_rejects_mismatched_k_before_launch                     |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_valid_dimensions_match_reference                       |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_matches_fp64_and_keeps_default_configs                 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_registered_aten_path                                   |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_tuned_linear_capture_and_two_replays                                 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_parameter_metadata_and_values_preserved                              |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_selection_exclusion_branches                                  |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_selection_metadata_rejections                                        |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_tuned_numerical_boundaries                                           |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_tuned_nonfinite_inputs                                               |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight                                         |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_size_inferred                           |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_params                                  |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_out                                     |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_special_values                          |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                             | test_mkldnn_reorder_conv2d_weight_rejects_backward                        |      0 |       1 |        1 |
| tests/test_negative_.py                                                | test_negative__fp8                                                        |      0 |       1 |        1 |
| TOTAL                                                                  |                                                                           |    660 |      49 |      709 |
|                                filepath                                |                              function                              | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/test_nested_tensor_from_mask_left_aligned.py                     | test_nested_tensor_from_mask_left_aligned                          |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py                     | test_nested_tensor_from_mask_left_aligned_edge                     |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                             | test_nested_view_from_buffer_copy                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                             | test_nested_view_from_buffer_copy_oversized_tail                   |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_                                                    |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_zero_boundary                                       |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_nan                                                 |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_inf                                                 |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_finfo_extremes                                      |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_y                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_x                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_nan_y                                        |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_inf_y                                        |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_rejects_expanding_self_                             |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution                                    |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_kernel_size                        |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_padding_stride                     |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_default_stride                     |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_bias                               |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_out                                |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_noncontiguous                      |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_backward                           |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_special_values                     |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_unsupported_dtype                  |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_invalid_input_shape                |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_invalid_weight_shape               |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_negative_padding                   |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_negative_stride                    |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_non_tensor_weight                  |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_nonsquare_kernel                   |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_                                                       |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_float_float_                                           |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_float_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_tensor_float                                           |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_honors_generator                                       |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_tensor_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot                                                       |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_inference_mode                                        |      1 |      0 |       0 |        1 |
| tests/test_outplace_fused_experts.py                                   | test_outplace_fused_experts_accuracy                               |      1 |      0 |       0 |        1 |
| tests/test_outplace_fused_experts.py                                   | test_outplace_fused_experts_does_not_modify_input                  |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_accuracy                                    |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_broadcast                                   |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_ndim3plus                                   |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_broadcast_ndim3plus                         |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_fp64                                        |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory                                                    |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory_registered_on_composite_key                        |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory_preserves_already_pinned_storage                   |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_dispatch_and_compute                                          |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_saved_hooks_and_fresh_data                                    |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_nondefault_stream                                             |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_gradient_ownership                                       |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_gradient_is_dense_writable_and_fresh                     |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_input_value_mutation_does_not_invalidate_zero_derivative      |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_inference_has_no_backward_plan_or_saved_input                 |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_backward_active_backend_stream                           |      1 |      0 |       0 |        1 |
| tests/test_prelu_kernel.py                                             | test_prelu_kernel                                                  |      1 |      0 |       0 |        1 |
| tests/test_quantile_q_stride_contract.py                               | test_quantile_q_storage_stride                                     |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d                                          |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_quant_params                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_qint_dtypes                              |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_qint_dtypes                          |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_default_stride                           |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_default_stride                       |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_invalid_params                           |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_invalid_params                       |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_invalid_rank                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_zero_sized_dims                          |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_empty_batch                              |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_rejects_non_quantized                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_rejects_per_channel                      |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out                                      |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_resizes                              |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_adopts_input_qparams                 |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_dtype_mismatch                       |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_preserves_storage_offset             |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_non_contiguous                       |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_non_contiguous_input                     |      1 |      0 |       0 |        1 |
| tests/test_randperm.py                                                 | test_randperm                                                      |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d                                              |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_list_padding                                 |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_empty_padding                                |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_3d_input                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out                                          |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out_3d_input                                 |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out_empty_padding                            |      1 |      0 |       0 |        1 |
| tests/test_remainder.py                                                | test_remainder                                                     |      1 |      0 |       0 |        1 |
| tests/test_remainder.py                                                | test_remainder_                                                    |      1 |      0 |       0 |        1 |
| tests/test_remainder.py                                                | test_remainder_scalar                                              |      1 |      0 |       0 |        1 |
| tests/test_remainder.py                                                | test_remainder_scalar_                                             |      1 |      0 |       0 |        1 |
| tests/test_remainder.py                                                | test_remainder_scalar_tensor                                       |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d.py                                        | test_replication_pad2d                                             |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d.py                                        | test_replication_pad2d_out                                         |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d.py                                        | test_replication_pad2d_3d_input                                    |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                                   | test_resize                                                        |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                                   | test_resize_                                                       |      1 |      0 |       0 |        1 |
| tests/test_router_gemm.py                                              | test_router_gemm_accuracy                                          |      1 |      0 |       0 |        1 |
| tests/test_router_gemm.py                                              | test_router_gemm_output_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise_functional.py                              | test_rrelu_with_noise_functional                                   |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet                                              |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_uniform_alpha                                |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_skewed_alpha                                 |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_1d                                           |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_k1                                           |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_large_k                                      |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_tiny_alpha                                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward      |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward_mask |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_nan_inf                                   |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_sorter                                    |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_noncontiguous                             |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar                                           |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_out                                       |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar_out                                       |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_byte_boundaries                                  |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar_byte_boundaries                           |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn                                                           |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_                                                          |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn__low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_complex_extreme_values                                    |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_complex_nonfinite_values                                  |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_out_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_out_resizes_empty_tensor                                  |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_out_rejects_mismatched_dtype                              |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_empty                                                     |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_real                                             |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_registered_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_noncontiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_zero_complex                                     |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_single_kernel                                    |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_vjp                                                           |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_backward_mixed_dtype_contract                                 |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_backward_integral_promotion                                   |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_registered_forward_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_registered_backward_schema                                    |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_out_partial_overlap                                           |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_pointwise_autograd                                            |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_native_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_second_derivatives_input_and_incoming_gradient                |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_double_precision_gradcheck_and_gradgradcheck                  |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_vjp                                                           |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_registered_forward_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_index_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_fresh_gradients                                      |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_current_stream_and_hooks                             |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_saved_tensor_hook_layout                             |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_slice_supplied_gradient                                       |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_fused_forward_layout_and_slice_defaults                       |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_empty_forward                                                 |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_same_device_backend_requirement                               |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_metadata_only_backward_saves_no_tensors                       |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_output_inplace_mutation_then_backward                         |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose2d.py                                    | test_slow_conv_transpose2d                                         |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose2d.py                                    | test_slow_conv_transpose2d_out_variant                             |      1 |      0 |       0 |        1 |
| tests/test_soft_margin_loss.py                                         | test_soft_margin_loss                                              |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_vjp                                                           |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_registered_forward_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_rank9_and_scalar_view                                         |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_index_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_prepared_fresh_gradients                                      |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_prepared_current_stream_and_hooks                             |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_prepared_saved_tensor_hook_layout                             |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_sort_backward_saves_indices_and_allows_input_mutation         |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_sort_backward_preserves_index_version_check                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                                 | test_sparse_bsr_tensor_unsafe                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                                 | test_sparse_bsr_tensor_unsafe_dtype                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                                 | test_sparse_bsr_tensor_unsafe_skips_index_validation               |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod                                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_ignores_unstored_zeros                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_stored_zero_wins                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_empty_input                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_unsorted_columns                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_empty_rows_and_columns                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_out                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_rejects_bad_request                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_output_mask                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_empty_rows                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_large_n                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_rejects_strided_self           |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_rejects_shape_mismatch         |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_rejects_unknown_reduce         |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_rejects_prod                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_strided_inputs                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_dispatch_reaches_gems_impl                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul_structure_and_zeros                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul_out                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul_rejects_shape_mismatch                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul_rejects_dtype_mismatch                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul_rejects_dense_operand                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_dispatch_reaches_gems_impl                                    |      1 |      0 |       0 |        1 |
| tests/test_special_bessel_y0.py                                        | test_special_bessel_y0                                             |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_special_erfc                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_special_erfc_small_int                                        |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc                                                          |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_                                                         |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_byte                                                     |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_int_rejects_inplace                                      |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_value_ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_params                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py                            | test_special_hermite_polynomial_he                                 |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py                            | test_special_hermite_polynomial_he_scalar_x                        |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py                            | test_special_hermite_polynomial_he_scalar_scalar                   |      1 |      0 |       0 |        1 |
| tests/test_special_log_ndtr.py                                         | test_special_log_ndtr                                              |      1 |      0 |       0 |        1 |
| tests/test_special_ndtr.py                                             | test_special_ndtr                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py                   | test_special_shifted_chebyshev_polynomial_v                        |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py                   | test_special_shifted_chebyshev_polynomial_v_scalar_n               |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py                   | test_special_shifted_chebyshev_polynomial_v_out_of_range_tensor    |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py                   | test_special_shifted_chebyshev_polynomial_v_out_of_range_scalar    |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                                            | test_special_xlogy                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                                            | test_special_xlogy_                                                |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                                            | test_special_xlogy_tensor_scalar                                   |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                                            | test_special_xlogy_scalar_tensor                                   |      1 |      0 |       0 |        1 |
| tests/test_square.py                                                   | test_square                                                        |      1 |      0 |       0 |        1 |
| tests/test_square.py                                                   | test_square_                                                       |      1 |      0 |       0 |        1 |
| tests/test_square.py                                                   | test_square_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad                                           |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_near_mode                                 |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_away_from_mode                            |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_small_output                              |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_mismatched_dtype_raises                   |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_integer_dtype_raises                      |      1 |      0 |       0 |        1 |
| tests/test_sum.py                                                      | test_sum                                                           |      1 |      0 |       0 |        1 |
| tests/test_sum.py                                                      | test_sum_dim                                                       |      1 |      0 |       0 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_sum.py                                                      | test_sum_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_sym_size.py                                                 | test_sym_size                                                      |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                                           | test_typed_pointer                                                 |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                                           | test_typed_pointer_reinterpret_with_offset                         |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                                           | test_typed_pointer_as_is                                           |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                                           | test_strided_buffer_slice                                          |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                            | test_thnn_fused_lstm_cell_backward_rejects_unsupported_dtype       |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                            | test_thnn_fused_lstm_cell_backward                                 |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                            | test_thnn_fused_lstm_cell_backward_optional_grads                  |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                            | test_thnn_fused_lstm_cell_backward_noncontiguous                   |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                            | test_thnn_fused_lstm_cell_backward_end_to_end                      |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                            | test_thnn_fused_lstm_cell_backward_reshaped_workspace              |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                            | test_thnn_fused_lstm_cell_backward_empty                           |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                            | test_thnn_fused_lstm_cell_backward_special_values                  |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                            | test_thnn_fused_lstm_cell_backward_requires_no_grad                |      1 |      0 |       0 |        1 |
| tests/test_to_sparse_backward.py                                       | test_to_sparse_backward_sparse_grad                                |      1 |      0 |       0 |        1 |
| tests/test_to_sparse_backward.py                                       | test_to_sparse_backward_dense_grad                                 |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose_                                                    |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose__non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose__permuted                                           |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose__same_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose__int_and_bool                                       |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose__invalid_dims                                       |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_backward_basic                                      |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_backward_reduction                                  |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_backward_expand_broadcast                           |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_backward_expand_rounding                            |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_backward_noncontiguous_and_selective                |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_backward_registered_dispatch                        |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_backward_fused_kernel_count                         |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_basic                                               |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_with_reduction                                      |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_broadcast                                           |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_large_reduction                                     |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_trilinear.py                                                | test_trilinear_backward_regressions                                |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy_value_ranges                                      |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy_negative_dim                                      |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy_zero_numel_dim                                    |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy_one_dim_to_zero_dim                               |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy_zero_dim_raises                                   |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy_out_of_range_dim_raises                           |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy_result_independence                               |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy_dim_meaningful_shape                              |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy                                                   |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy_low_precision                                     |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                                              | test_unbind_copy_default_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_unique2.py                                                  | test_unique2                                                       |      1 |      0 |       0 |        1 |
| tests/test_unique2.py                                                  | test_unique2_empty_input                                           |      1 |      0 |       0 |        1 |
| tests/test_unique2.py                                                  | test_unique2_large_reduce                                          |      1 |      0 |       0 |        1 |
| tests/test_unique2.py                                                  | test_unique2_edge_cases                                            |      1 |      0 |       0 |        1 |
| tests/test_unique2.py                                                  | test_unique2_float_special_values                                  |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py              | test_vjp                                                           |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py              | test_registered_forward_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py              | test_masked_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py              | test_index_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py              | test_prepared_fresh_gradients                                      |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py              | test_prepared_current_stream_and_hooks                             |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py              | test_prepared_saved_tensor_hook_layout                             |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py              | test_negative_indices_value_gradients                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa                                         |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_uint8_and_layout                        |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_transposed_input                        |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_out                                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_vec                                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_vec_requires_one_size                   |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py                              | test_upsample_nearest3d_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py                              | test_upsample_nearest3d_backward_with_scales                       |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py                              | test_upsample_nearest3d_backward_grad_input                        |      1 |      0 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py                            | test_upsample_trilinear3d_backward                                 |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py                       | test_value_selecting_reduction_backward                            |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py                       | test_value_selecting_reduction_backward_max_dim                    |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py                       | test_value_selecting_reduction_backward_min_dim                    |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_fresh_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_bumps_on_inplace_ops                                  |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_inplace_under_no_grad                                 |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_views_share_base_counter                              |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_noncontiguous_and_strided_views                       |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_dtype_sweep                                           |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_sparse_layouts                                        |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_inference_mode_raises                                 |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_meta_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_matches_reference_table                               |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_dispatch_sentinel_composite_key                       |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_disjoint_from_native_neighbors                        |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_non_tensor_input                                      |      1 |      0 |       0 |        1 |
| tests/test_version.py                                                  | test_version_bump_sequence_matches_native                          |      1 |      0 |       0 |        1 |
| tests/test_weight_norm.py                                              | test_weight_norm                                                   |      1 |      0 |       0 |        1 |
| tests/test_xor.py                                                      | test_xor                                                           |      1 |      0 |       0 |        1 |
| tests/test_xor.py                                                      | test_xor_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory_musa_input_ids                                     |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                      | test_rms_norm_w8a16_int8                                           |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                      | test_rms_norm_w8a16_int8_ragged_shapes                             |      0 |      0 |       1 |        1 |
| tests/test_router_gemm.py                                              | test_router_gemm_unaligned_base                                    |      0 |      0 |       1 |        1 |
| tests/test_router_gemm.py                                              | test_router_gemm_negative_views                                    |      0 |      0 |       1 |        1 |
| tests/test_router_gemm.py                                              | test_router_gemm_ascend_negative_views                             |      0 |      0 |       1 |        1 |
| tests/test_sgn.py                                                      | test_sgn__fp8                                                      |      0 |      0 |       1 |        1 |
| tests/test_sgn.py                                                      | test_sgn_fp8                                                       |      0 |      0 |       1 |        1 |
| tests/test_sgn.py                                                      | test_sgn_out_fp8                                                   |      0 |      0 |       1 |        1 |
| tests/test_silu_backward.py                                            | test_backward_input_device_guard                                   |      0 |      0 |       1 |        1 |
| tests/test_special_erfc.py                                             | test_special_erfc_float8                                           |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_full_reduction_fp16_partial_overflow                  |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_large_ascend_reduction_tile                               |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_ascend_grid_stride                                        |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_launch_grid_limit                                         |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_empty_output_does_not_launch                          |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_real_core_dim_limit                                   |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_forced_grid_stride                                    |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_grid_stride_noncontiguous_dtype                       |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_broadcast_gradient_core_dim                           |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_full_reduction_forced_grid_stride                         |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_empty_review                                          |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_empty_review                                              |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_out_noncontiguous_review                                  |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_partial_precision_review                                  |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_bool_counts_true                                      |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_narrow_int_accumulates_in_int64                       |      0 |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_out_preserves_strided_buffer                          |      0 |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_large_upsample_axis                     |      0 |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_declines_oversized_tiles                |      0 |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_dispatch                                |      0 |      0 |       1 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_complex                                          |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                    |    324 |      1 |      31 |      356 |
