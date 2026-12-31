|                           filepath                           |                              function                              | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------------------ | ------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/core/test_ref_as_candidate.py                          | test_default_candidate_is_the_current_public_export                |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_reference_candidate_does_not_lookup_the_public_export         |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_missing_reference_is_explicit_before_any_candidate_lookup     |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_omitted_reference_and_nested_mode_restoration                 |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_real_hooks_ref_mode_full_grid_and_call_report                 |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_real_hooks_default_and_external_overrides                     |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_missing_declaration_fails_only_when_enabled_and_selected      |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_missing_or_unused_contract_cannot_pass                        |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_fixture_calls_do_not_replace_body                             |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_fixture_contract_errors_are_failed_in_json                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_valid_reference_capability_skip_is_not_validation             |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_actual_benchmark_methods_require_reference_invocation         |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                          | test_options_are_validated_only_when_enabled                       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                  | test_stable_state_skips_mode_resolution_and_device_changes_recheck |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                  | test_expired_auto_failure_invalidates_dispatch_even_after_idle     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                  | test_environment_changes_recheck_and_removal_restores_state        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                  | test_changed_mode_clears_compiled_entries                          |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                  | test_failed_resolution_is_not_cached                               |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                  | test_api_include_state_and_registry_changes_invalidate             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                  | test_live_mode_switches_preserve_default_cost_and_expanded         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                  | test_invalid_live_setting_raises_until_fixed                       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                  | test_explicit_default_ignores_irrelevant_model_and_include_changes |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                  | test_model_source_is_not_a_mode_selection_dependency               |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                  | test_auto_fuse_invalidates_all_entries_for_the_same_model          |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                | test_status_uses_stderr_and_flush                                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                | test_exception_chain_redacts_url_secrets                           |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                | test_status_closed_stream_does_not_fail                            |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                              | test_addmm_activation                                              |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                              | test_addmm_activation_out                                          |      1 |      0 |       0 |        1 |
| tests/test__linalg_slogdet.py                                | test__linalg_slogdet                                               |      1 |      0 |       0 |        1 |
| tests/test__resize_output_.py                                | test_resize_output_                                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py            | test__sparse_semi_structured_apply_dense                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py            | test__sparse_semi_structured_apply_dense_special_values            |      1 |      0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py            | test__sparse_semi_structured_apply_dense_mask_layout               |      1 |      0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py            | test__sparse_semi_structured_apply_dense_offset_views              |      1 |      0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py            | test__sparse_semi_structured_apply_dense_unsupported_dtype         |      1 |      0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py            | test__sparse_semi_structured_apply_dense_invalid_input_rank        |      1 |      0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py            | test__sparse_semi_structured_apply_dense_invalid_input_layout      |      1 |      0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py            | test__sparse_semi_structured_apply_dense_invalid_mask              |      1 |      0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py            | test_sparse_semi_structured_apply_dense_dispatch                   |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                            | test_abs                                                           |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                            | test_abs_                                                          |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                            | test_abs_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                            | test_abs_backward_registered_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                            | test_abs_backward_special_values                                   |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                            | test_abs_backward_fused_kernel_count                               |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                            | test_accuracy_adaptive_avg_pool2d_forward                          |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                            | test_accuracy_adaptive_avg_pool2d_boundary_layout                  |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                            | test_accuracy_adaptive_avg_pool2d_out                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                            | test_accuracy_adaptive_avg_pool2d_out_layout                       |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                            | test_accuracy_adaptive_avg_pool2d_out_resizes                      |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add                                                           |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_alpha_one                                                 |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_complex                                                   |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_                                                          |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_alpha_one_                                                |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_tensor_scalar                                             |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_tensor_scalar_                                            |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_scalar_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_scalar_scalar                                             |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_alpha_one_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_backward_broadcast                                        |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_backward_registered_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_backward_complex                                          |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_backward_single_input                                     |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_backward_mixed_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_backward_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_backward_fused_kernel_count                               |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_contract_rejects_integer_alpha_before_writes              |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_contract_uses_result_dtype_for_alpha                      |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_contract_allows_only_cpu_scalars_across_devices           |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_integral_alpha_range_before_writes                        |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_integral_alpha_range_boundary                             |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_integral_alpha_uses_promoted_dtype_for_inplace            |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_integral_alpha_scalar_abi_before_dispatch                 |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_inplace_cpu_scalar_destination_stays_on_cpu               |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_complex_alpha                                             |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_rejects_complex_alpha_for_real_tensors                    |      1 |      0 |       0 |        1 |
| tests/test_add.py                                            | test_add_backward_complex_alpha                                    |      1 |      0 |       0 |        1 |
| tests/test_addcmul.py                                        | test_addcmul                                                       |      1 |      0 |       0 |        1 |
| tests/test_addcmul.py                                        | test_addcmul_out_broadcast                                         |      1 |      0 |       0 |        1 |
| tests/test_addcmul.py                                        | test_addcmul_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_addcmul.py                                        | test_addcmul_backward_registered_dispatch                          |      1 |      0 |       0 |        1 |
| tests/test_addcmul.py                                        | test_addcmul_backward_broadcast                                    |      1 |      0 |       0 |        1 |
| tests/test_addcmul.py                                        | test_addcmul_backward_single_input                                 |      1 |      0 |       0 |        1 |
| tests/test_addcmul.py                                        | test_addcmul_backward_noncontiguous                                |      1 |      0 |       0 |        1 |
| tests/test_addcmul.py                                        | test_addcmul_backward_mixed_dtype_scalar_promotion                 |      1 |      0 |       0 |        1 |
| tests/test_addcmul.py                                        | test_addcmul_backward_fast_plan_scalar_type                        |      1 |      0 |       0 |        1 |
| tests/test_addcmul.py                                        | test_addcmul_backward_fused_kernel_count                           |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                        | test_adjoint_real_dtypes                                           |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                        | test_adjoint_complex_dtypes                                        |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                        | test_adjoint_0d                                                    |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                        | test_adjoint_1d_matches_native_error                               |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                        | test_adjoint_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                        | test_adjoint_mutation_through_view                                 |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                        | test_adjoint_conjugate_bit_input                                   |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                        | test_adjoint_dispatch_stability                                    |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                        | test_adjoint_matches_native_view_table                             |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                        | test_adjoint_diagnostics_parity                                    |      1 |      0 |       0 |        1 |
| tests/test_alpha_dropout_.py                                 | test_alpha_dropout_                                                |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                     | test_and_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                     | test_and_tensor_bool                                               |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                     | test_and_tensor_broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                     | test_and_tensor_dtype_boundaries                                   |      1 |      0 |       0 |        1 |
| tests/test_arccosh_.py                                       | test_arccosh_                                                      |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                         | test_argmin                                                        |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                         | test_argmin_tail_masks                                             |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                         | test_argmin_nan_across_tiles                                       |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                         | test_argmin_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                         | test_argmin_scalar_empty_outer                                     |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                         | test_argmin_invalid                                                |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                         | test_argmin_int64_nonlast                                          |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                         | test_argmin_flat_nan_precedes_neg_inf                              |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                         | test_argmin_fp16_nonlast_dimension                                 |      1 |      0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                         | test_ascend_core_count_is_cached_per_tensor_device                 |      1 |      0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                         | test_ascend_core_count_uses_runtime_for_an_unindexed_device        |      1 |      0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                         | test_ascend_core_count_keeps_the_callers_fallback                  |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                 | test_atan2_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                 | test_atan2_backward_singular                                       |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                 | test_backward_real_dispatch                                        |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                 | test_backward_uses_gems_compute                                    |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                 | test_atan2_backward_bf16_broadcast_rounding                        |      1 |      0 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                       | test_attention_mask_broadcast                                      |      1 |      0 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                       | test_attention_mask_broadcast_graph                                |      1 |      0 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                       | test_attention_mask_broadcast_gqa                                  |      1 |      0 |       0 |        1 |
| tests/test_bartlett_window.py                                | test_bartlett_window                                               |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py                 | test_batch_norm_impl_index_backward_train                          |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py                 | test_batch_norm_impl_index_backward_eval                           |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py                 | test_batch_norm_impl_index_backward_empty                          |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward.py                             | test_bernoulli_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward.py                             | test_backward_real_dispatch                                        |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward.py                             | test_backward_uses_gems_compute                                    |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward.py                             | test_bernoulli_zero_vjp_does_not_read_upstream                     |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py      | test_binary_cross_entropy_with_logits_backward                     |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py      | test_backward_real_dispatch                                        |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py      | test_backward_uses_gems_compute                                    |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py      | test_bce_backward_low_precision_boundaries                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                    | test_bitwise_not                                                   |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                    | test_bitwise_not_                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                             | test_bitwise_xor_tensor                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                             | test_bitwise_xor_tensor_extremes                                   |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                             | test_bitwise_xor_tensor_                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                             | test_bitwise_xor_tensor__extremes                                  |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                       | test_can_cast_category_boundaries                                  |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                       | test_can_cast_full_dtype_grid                                      |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                       | test_can_cast_registered_on_composite_key                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                      | test_cast_Long                                                     |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                      | test_cast_Long_strided                                             |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                                          | test_cdist                                                         |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                                          | test_cdist_batched_mm                                              |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                          | test_chalf_real                                                    |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                          | test_chalf_complex                                                 |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                          | test_chalf_real_low_precision                                      |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                          | test_chalf_real_value_ranges                                       |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                          | test_chalf_real_low_precision_value_ranges                         |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                          | test_chalf_complex_value_ranges                                    |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                          | test_chalf_real_dtype_extremes                                     |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                          | test_chalf_real_memory_format                                      |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_value_ranges                        |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_tiny_scale                          |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_f32_scale_edges                     |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_constant                            |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_inf                                 |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_non_contiguous                      |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_default_reduce_range                |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_rejects_nan                         |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_rejects_empty                       |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_rejects_complex                     |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_rejects_fp8                         |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                      | test_choose_qparams_per_tensor_rejects_non_tensor                  |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                             | test_clamp_min_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                             | test_clamp_min_backward_expanded_grad                              |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                             | test_clamp_min_backward_noncontiguous_input                        |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                             | test_clamp_min_backward_nan_and_boundary                           |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                             | test_clamp_min_backward_rounded_bound                              |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                         | test_col2im                                                        |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                         | test_col2im_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                         | test_col2im_backward_large_rows                                    |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                         | test_col2im_backward_expanded_grad                                 |      1 |      0 |       0 |        1 |
| tests/test_concat_and_cache_mla.py                           | test_concat_and_cache_mla                                          |      1 |      0 |       0 |        1 |
| tests/test_contiguous.py                                     | test_accuracy_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                       | test_conv_tbc                                                      |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                       | test_conv_tbc_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution                                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_empty_batch                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_noncontiguous_input                               |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_noncontiguous_weight                              |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_spatial_rank                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_depthwise                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_transposed                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_bias_is_optional                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_non_positive_groups                               |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_input_channel_mismatch                            |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_groups_do_not_divide_channels                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_empty_weight                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_bias_shape_mismatch                               |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_rank_mismatch                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_non_positive_stride                               |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_non_positive_dilation                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_negative_padding                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_output_padding_too_large                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_kernel_larger_than_padded_input                   |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_dilated_kernel_larger_than_input                  |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_rejects_complex                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                    | test_convolution_autograd_input_is_detached                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_inplace_same_dtype                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_singleton_nonunit_stride                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_flat_grid_cap_stays_in_bounds                            |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_inplace_broadcast                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_inplace_dtype_fallback                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_inplace_float8_e8m0fnu                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_inplace_float8_e8m0fnu_to_float32                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_inplace_mixed_dtype_triton                               |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_inplace_float_to_uint8_beyond_int32                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_functional_same_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_functional_broadcast                                     |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_rejects_expanded_destination                             |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                           | test_copy_capped_grid_unaligned_tail                               |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos                                                           |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_                                                          |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_double_backward                                  |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_high_rank_mixed_dtype                            |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_expanded_grad                                    |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_noncontiguous_input                              |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_broadcast_grad                                   |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_fp64_keeps_double_precision                      |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_large_argument                                   |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_large_argument_noncontiguous                     |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_keeps_cpu_autograd                               |      1 |      0 |       0 |        1 |
| tests/test_cross_entropy_loss.py                             | test_cross_entropy_loss_indices                                    |      1 |      0 |       0 |        1 |
| tests/test_cross_entropy_loss.py                             | test_cross_entropy_loss_probabilities                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_forward.py                        | test_cudnn_attention_forward                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py           | test_cudnn_convolution_transpose_backward                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py           | test_cudnn_convolution_transpose_backward_empty_batch              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py           | test_cudnn_convolution_transpose_backward_reaches_autograd         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py           | test_cudnn_convolution_transpose_backward_through_dispatcher       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py           | test_cudnn_convolution_transpose_backward_wide_channels            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py           | test_cudnn_convolution_transpose_backward_honours_allow_tf32       |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                         | test_cummin                                                        |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                         | test_cummin_with_nan                                               |      1 |      0 |       0 |        1 |
| tests/test_deg2rad_backward.py                               | test_deg2rad_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_deg2rad_backward.py                               | test_deg2rad_backward_functional                                   |      1 |      0 |       0 |        1 |
| tests/test_deg2rad_backward.py                               | test_deg2rad_backward_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                     | test_accuracy_diag_embed                                           |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                     | test_diag_embed_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                     | test_diag_embed_backward_default_dims                              |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                     | test_diag_embed_backward_non_contiguous                            |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                        | test_digamma                                                       |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                        | test_digamma_byte                                                  |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                        | test_digamma_int_rejects_inplace                                   |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                        | test_digamma_value_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                        | test_digamma_params                                                |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                        | test_digamma_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                           | test_dist_accuracy                                                 |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                           | test_dist_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                           | test_dist_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                           | test_dist_negative_p                                               |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                           | test_dist_fp64                                                     |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                           | test_dist_fractional_p                                             |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                           | test_dist_fp64_fractional_p                                        |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                           | test_dist_large_magnitude_p1p5                                     |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                           | test_dist_subnormal                                                |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                           | test_dist_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                           | test_dist_empty_raises                                             |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                       | test_dropout_                                                      |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                       | test_dropout__noop                                                 |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                            | test_elu                                                           |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                            | test_elu_                                                          |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                            | test_elu_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_.py                              | test_embedding_renorm_                                             |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                     | test_enable                                                        |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                     | test_enable_with_exclude                                           |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                     | test_only_enable                                                   |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                     | test_only_enable_with_yaml                                         |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                     | test_only_enable_default                                           |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                                | test_erfinv_backward_bit_exact                                     |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                                | test_erfinv_backward_autograd                                      |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                                | test_erfinv_backward_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                                | test_erfinv_backward_boundary                                      |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                                | test_erfinv_backward_lowp_tail_bit_exact                           |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                                | test_erfinv_backward_dispatch                                      |      1 |      0 |       0 |        1 |
| tests/test_eye.py                                            | test_eye                                                           |      1 |      0 |       0 |        1 |
| tests/test_eye.py                                            | test_eye_m                                                         |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_out       |      1 |      0 |       0 |        1 |
| tests/test_fft.py                                            | test_fft                                                           |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                            | test_fix                                                           |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                            | test_fix_byte                                                      |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                            | test_fix_range                                                     |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                            | test_fix_integer_identity                                          |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                            | test_fix_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                            | test_fix_infinite_values                                           |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                            | test_fix_noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                            | test_fix_empty_and_zero_dim                                        |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                         | test_accuracy_flipud                                               |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                         | test_accuracy_flipud_non_float                                     |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                         | test_accuracy_flipud_low_precision                                 |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                         | test_accuracy_flipud_complex                                       |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                         | test_accuracy_flipud_autograd                                      |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                         | test_accuracy_flipud_noncontiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                         | test_flipud_rejects_zero_dimensional_input                         |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                         | test_accuracy_flipud_range                                         |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                         | test_accuracy_flipud_identity_layout                               |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                         | test_accuracy_flipud_range_noncontiguous                           |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                           | test_fmin                                                          |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                           | test_fmin_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                           | test_fmin_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                           | test_fmin_backward_nan_tie_and_strided                             |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                           | test_fmin_backward_single_input_and_dispatch                       |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                           | test_fmin_nan_forward                                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                       | test_foreach_maximum_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                       | test_foreach_maximum_backward_functional                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                       | test_foreach_maximum_backward_tie                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                       | test_foreach_maximum_backward_non_contiguous                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                       | test_foreach_maximum_backward_inf_nan                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                       | test_foreach_maximum_backward_empty                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                       | test_foreach_maximum_backward_zero_dim                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                       | test_foreach_maximum_backward_autograd_bridge                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                       | test_foreach_maximum_backward_length_mismatch_rejected             |      1 |      0 |       0 |        1 |
| tests/test_foreach_maximum_backward.py                       | test_foreach_maximum_backward_rejects_non_float                    |      1 |      0 |       0 |        1 |
| tests/test_frac_.py                                          | test_frac_                                                         |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range.py                 | test_functional_sym_constrain_range                                |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                         | test_fused_dropout_backward_flat                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                         | test_fused_dropout_backward_shapes                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                         | test_fused_dropout_backward_non_contiguous                         |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                         | test_fused_dropout_backward_forward_autograd_bridge                |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                         | test_fused_dropout_backward_rejects_invalid_inputs                 |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                         | test_fused_dropout_backward_mask_semantics                         |      1 |      0 |       0 |        1 |
| tests/test_gather_block_quantized.py                         | test_gather_block_quantized                                        |      1 |      0 |       0 |        1 |
| tests/test_gelu_and_mul.py                                   | test_gelu_and_mul                                                  |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                        | test_greater                                                       |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                        | test_greater_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                        | test_greater_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                        | test_greater_scalar_out                                            |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                       | test_grid_sampler_3d_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                             | test_gt                                                            |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                             | test_gt_native_nondifferentiability                                |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                             | test_gt_scalar_rounding_no_grad                                    |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                             | test_gt_wrapped_integer_scalar                                     |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                             | test_gt_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                    | test_hardsigmoid_                                                  |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                    | test_hardsigmoid__non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                    | test_hardsigmoid__special_values                                   |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                    | test_hardsigmoid                                                   |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                    | test_hardsigmoid_out                                               |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                         | test__has_same_storage_numel_same_tensors                          |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                         | test__has_same_storage_numel_different_tensors_same_shape          |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                         | test__has_same_storage_numel_view_of_same_storage                  |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                         | test__has_same_storage_numel_as_strided_views                      |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                         | test__has_same_storage_numel_different_dtypes                      |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                         | test__has_same_storage_numel_different_shapes_different_storages   |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                         | test__has_same_storage_numel_empty_tensors                         |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                         | test__has_same_storage_numel_non_contiguous                        |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                         | test__has_same_storage_numel_chunk_views                           |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                         | test__has_same_storage_numel_dtype_sweep                           |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                         | test__has_same_storage_numel_dispatch_stability                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                    | test_histogramdd_basic                                             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                    | test_histogramdd_with_range                                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                    | test_histogramdd_density                                           |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                    | test_histogramdd_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                    | test_histogramdd_degenerate_range                                  |      1 |      0 |       0 |        1 |
| tests/test_igamma_backward.py                                | test_igamma_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add                                                     |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_contiguous_suffix                                   |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_unique_contiguous_gather                            |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_inplace_contiguous_suffix                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_invalid_index                                       |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_empty_index                                         |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_repeated_indices                                    |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_short_invalid_preserves_input                       |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_multiblock_bounds                                   |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_int32_wide_bound                                    |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_inplace_rejects_expanded_destination                |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_bf16_repeated_exact_sum                             |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_bf16_high_precision_reference                       |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_alias_byte_ranges                                   |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_empty_validates_alpha                               |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_layout_contract                                     |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_empty_contract                                      |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_rejects_invalid_metadata                            |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_scalar_contract                                     |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_alias_contract                                      |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_lazy_negative_values                                |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_lazy_negative_index                                 |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_inplace_alias_views                                 |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_revalidates_mutated_index                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_rejects_device_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_large_source_address                                |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_bf16_preserves_fp32_alpha                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_fp16_rejects_finite_alpha_overflow                  |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_fp16_accepts_explicit_nonfinite_alpha_empty         |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_singleton_noncanonical_stride                       |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                      | test_index_add_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                   | test_index_select                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                   | test_index_select_non_contiguous_index                             |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                   | test_index_select_empty_index_and_empty_input                      |      1 |      0 |       0 |        1 |
| tests/test_int64_indexing_kernels.py                         | test_all_target_kernels_widen_program_id_before_multiply           |      1 |      0 |       0 |        1 |
| tests/test_int64_indexing_kernels.py                         | test_adaptive_avg_pool3d_tile_kernel_masks_use_widened_out64       |      1 |      0 |       0 |        1 |
| tests/test_int64_indexing_kernels.py                         | test_cosine_similarity_int64_offset_no_overflow                    |      1 |      0 |       0 |        1 |
| tests/test_int64_indexing_kernels.py                         | test_roll_int64_offset_and_mask_no_overflow                        |      1 |      0 |       0 |        1 |
| tests/test_int64_indexing_kernels.py                         | test_adaptive_avg_pool3d_int64_offset_and_unravel_no_overflow      |      1 |      0 |       0 |        1 |
| tests/test_is_any_true.py                                    | test_is_any_true                                                   |      1 |      0 |       0 |        1 |
| tests/test_is_any_true.py                                    | test_is_any_true_arbitrary_rank                                    |      1 |      0 |       0 |        1 |
| tests/test_is_any_true.py                                    | test_is_any_true_scalar_and_expand                                 |      1 |      0 |       0 |        1 |
| tests/test_is_any_true.py                                    | test_is_any_true_invalid_dtype                                     |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                       | test_isneginf                                                      |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                       | test_isneginf_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                         | test_kl_div                                                        |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                         | test_kl_div_zero_target                                            |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                         | test_kl_div_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                         | test_kl_div_functional                                             |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_integral_exponent_boundaries                            |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_cpu_scalar_operand                                      |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_real_operands_complex_out                               |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_lazy_conjugation                                        |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp                                                         |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_dtype_promotion                                         |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_zero_dim_promotion                                      |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_broadcast_noncontiguous_and_empty                       |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_complex                                                 |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_out_alias_resize_and_stride                             |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_out_dtype_casting                                       |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_out_aliasing                                            |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_out_rejects_partial_overlap                             |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_out_rejects_device_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_out_rejects_invalid_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_backward_int_exponent                                   |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_ldexp_backward_float_exponent                                 |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                          | test_autograd_fallthrough_dispatch_registration                    |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                          | test_less_                                                         |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                          | test_less_scalar_                                                  |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                          | test_less__low_precision                                           |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                          | test_less_scalar__low_precision                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                                 | test_linalg__powsum                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                                 | test_linalg__powsum_dtype_and_public_api                           |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                                 | test_linalg__powsum_integer_input_with_float_dtype                 |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                                 | test_linalg__powsum_complex                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                                 | test_linalg__powsum_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                                 | test_linalg__powsum_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                                 | test_linalg__powsum_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                                 | test_linalg__powsum_special_values                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                                 | test_linalg__powsum_invalid_dim                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                     | test_linalg_eig                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                     | test_linalg_eig_batched                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                  | test_linalg_inv_ex                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                  | test_linalg_inv_ex_singular                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                  | test_linalg_inv_ex_check_errors                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                             | test_linalg_lu_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                             | test_linalg_lu_backward_matches_native                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                             | test_linalg_lu_backward_single_factor                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                             | test_linalg_lu_backward_noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                             | test_linalg_lu_backward_forward_unchanged                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                     | test_linalg_matrix_exp_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                     | test_linalg_matrix_exp_backward_batched                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                     | test_linalg_matrix_exp_backward_noncontiguous                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                     | test_linalg_matrix_exp_backward_zero_grad_output                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                     | test_linalg_matrix_exp_backward_no_grad_input                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                    | test_linalg_pinv                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                    | test_linalg_pinv_batched                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                    | test_linalg_pinv_large                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                    | test_linalg_pinv_large_batched                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                    | test_linalg_pinv_out                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                    | test_linalg_pinv_rejects_complex                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                    | test_linalg_pinv_out_resizes_and_warns                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                    | test_linalg_pinv_out_rejects_unsafe_cast                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                    | test_linalg_pinv_out_noncontiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test_linalg_solve_ex                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test_linalg_solve_ex_batched                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_batched                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_left_false                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_vector_rhs                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_broadcast_batches                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_row_pivoting                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_singular                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_complex                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_dtype_mismatch                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_aux_outputs_usable                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward_directions                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward_vector_rhs                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward_broadcast                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward_formula                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward_only_one_input                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward_aux_not_differentiable              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward_singular_input                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward_grad_fn                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward_non_contiguous                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward_right_solve_two_swaps               |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                                | test__linalg_solve_ex_backward_rank4_broadcast                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                    | test_linalg_vector_norm_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                    | test_linalg_vector_norm_backward_extreme_values                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                    | test_linalg_vector_norm_backward_noncontiguous                     |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_                                                          |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_large_inplace                                             |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_empty                                                     |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_unsupported_dtype_raises                                  |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                   | test_log_sigmoid_forward_backward                                  |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                   | test_log_sigmoid_forward_backward_noncontiguous                    |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                   | test_log_sigmoid_forward_backward_special_values                   |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                   | test_log_sigmoid_forward_backward_outputs                          |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                   | test_log_sigmoid_forward_backward_reused_graph_unaligned_gradient  |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                     | test_logical_or                                                    |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                     | test_logical_or_                                                   |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                         | test_lshift_tensor_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                         | test_lshift_negative_values                                        |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                         | test_lshift_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                         | test_lshift_scalar_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                         | test_lshift_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                         | test_ilshift_tensor_ranges                                         |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                         | test_ilshift_zero_dim_tensor_other                                 |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                         | test_lshift_output_overloads                                       |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                             | test_mH                                                            |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                             | test_mH_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                             | test_mH_complex                                                    |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                             | test_mH_write_through_view                                         |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                             | test_mH_1d_raises                                                  |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                             | test_mH_0d_warns_and_conjugates                                    |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter                                       |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter_                                      |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_broadcasts_input                               |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_strided_inplace                                |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_boolean_tail_public                            |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter_empty                                 |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter_empty_                                |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_negative_views                                 |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_first_tile_and_tail                            |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_preserves_cpu_negative_dispatch                |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_exact_source_pair                              |      1 |      0 |       0 |        1 |
| tests/test_matmul_bias_activation.py                         | test_matmul_bias_activation                                        |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d_with_indices.py                        | test_max_pool1d_with_indices                                       |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum                                                       |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_cpu_scalar_operand                                    |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_cpu_scalar_precision                                  |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_rejects_non_scalar_cpu_operand                        |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_backward_ties                                         |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_backward_special_values                               |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_backward_signed_zeros                                 |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_backward_single_sided                                 |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_backward_broadcast                                    |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_backward_expanded_grad                                |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_backward_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_backward_mixed_dtype                                  |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_backward_float64                                      |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                        | test_maximum_backward_empty_broadcast                              |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_bad_shape                        |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_unsupported_dtype                |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_bad_padding                      |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_bad_stride                       |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_bad_groups                       |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_bad_input_size                   |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_none_operand                     |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_dense_operand                    |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis                                                      |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_int_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_intlist_overload                                     |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_identity                                             |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_result_aliases_input                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_non_contiguous_input                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_empty_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_autograd                                             |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_out_of_range                                         |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_destination_out_of_range                             |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_length_mismatch                                      |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_repeated_axis                                        |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_0d_out_of_range                                      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                | test_model_loaded_once_per_version                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                                | test_proposer_cache_separates_outer_package_versions               |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_trapz.py                                | test_trapz_backward_large_reduction                                |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_trapz.py                                | test_trapz_empty_non_reduction_dim                                 |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_trapz.py                                | test_trapz_empty_input_dtype                                       |      0 |      0 |       1 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py            | test_dense_unaligned_mask_kl3                                      |      0 |      0 |       1 |        1 |
| tests/test_add.py                                            | test_add_backward_create_graph                                     |      0 |      0 |       1 |        1 |
| tests/test_add.py                                            | test_add_backward_layout_and_broadcast_precision                   |      0 |      0 |       1 |        1 |
| tests/test_and_tensor.py                                     | test_and_tensor_non_contiguous                                     |      0 |      0 |       1 |        1 |
| tests/test_atan2_backward.py                                 | test_atan2_backward_large_contiguous                               |      0 |      0 |       1 |        1 |
| tests/test_atan2_backward.py                                 | test_atan2_backward_broadcast_reduction                            |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                          | test_chalf_int_and_bool                                            |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                          | test_chalf_int16_exhaustive                                        |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                          | test_chalf_fp64_and_complex128                                     |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                          | test_chalf_fp8_exhaustive                                          |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                          | test_chalf_edge_layouts_and_log                                    |      0 |      0 |       1 |        1 |
| tests/test_convolution.py                                    | test_convolution_ascend_large_grid                                 |      0 |      0 |       1 |        1 |
| tests/test_convolution.py                                    | test_convolution_ascend_grouped_channel_tiles                      |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_functional_float8                                        |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_contiguous_boundaries_exact                              |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_empty_exact                                              |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_noncontiguous_source_exact                               |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_noncontiguous_destination_exact                          |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_dtype_conversion_matches_cpu                             |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_broadcast_sources_exact                                  |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_unaligned_storage_offset_exact                           |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_preserves_special_values_exact                           |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_across_devices_exact                                     |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_across_devices_is_refused_when_re_entered                |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_identical_alias_is_a_no_op                               |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_functional_shapes_exact                                  |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_functional_strided_template_exact                        |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_functional_cross_dtype_exact                             |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_splits_when_wider_than_pointwise_can_index               |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_flat_grid_never_exceeds_core_dim                              |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_capped_grid_covers_every_tile                            |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_flat_kernel_offset_widths_agree                               |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_real_large_input_exact                                   |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_ascend_review_lazy_bits                                  |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_ascend_review_overlap                                    |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_ascend_review_lazy_same_storage                          |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_copy_ascend_review_component_capped_offsets                   |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                           | test_thead_copy_runtime_row_strides                                |      0 |      0 |       1 |        1 |
| tests/test_dist.py                                           | test_dist_negative_p_zero_inputs                                   |      0 |      0 |       1 |        1 |
| tests/test_embedding_renorm_.py                              | test_embedding_renorm_kunlunxin_requires_grad                      |      0 |      0 |       1 |        1 |
| tests/test_embedding_renorm_.py                              | test_embedding_renorm_kunlunxin_strided_indices                    |      0 |      0 |       1 |        1 |
| tests/test_embedding_renorm_.py                              | test_embedding_renorm_kunlunxin_index_bounds                       |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_strides                                  |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_rounding_and_resize                      |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_scaled_rounding_boundaries               |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_output_alias                             |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_empty                                    |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_extremes                                        |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_invalid                                         |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_interleaved                                     |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_mask_aliases_input                              |      0 |      0 |       1 |        1 |
| tests/test_grid_sampler_3d_backward.py                       | test_grid_sampler_3d_backward_ascend_boundaries                    |      0 |      0 |       1 |        1 |
| tests/test_grid_sampler_3d_backward.py                       | test_grid_sampler_3d_backward_ascend_output_mask                   |      0 |      0 |       1 |        1 |
| tests/test_grid_sampler_3d_backward.py                       | test_grid_sampler_3d_backward_ascend_empty                         |      0 |      0 |       1 |        1 |
| tests/test_grid_sampler_3d_backward.py                       | test_grid_sampler_3d_backward_shared_storage                       |      0 |      0 |       1 |        1 |
| tests/test_grid_sampler_3d_backward.py                       | test_grid_sampler_3d_backward_grid_stride                          |      0 |      0 |       1 |        1 |
| tests/test_grid_sampler_3d_backward.py                       | test_grid_sampler_3d_backward_interleaved_channels                 |      0 |      0 |       1 |        1 |
| tests/test_hygon_remainder_signed_divisors.py                | test_hygon_remainder_signed_divisors                               |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                      | test_index_add_graph_replay                                        |      0 |      0 |       1 |        1 |
| tests/test_index_select.py                                   | test_evas_index_select_long_row_grid                               |      0 |      0 |       1 |        1 |
| tests/test_index_select.py                                   | test_index_select_does_not_iterate_indices                         |      0 |      0 |       1 |        1 |
| tests/test_index_select.py                                   | test_scalar_index_and_dynamic_graph                                |      0 |      0 |       1 |        1 |
| tests/test_less_.py                                          | test_less__fp8_rejected                                            |      0 |      0 |       1 |        1 |
| tests/test_linalg_eig.py                                     | test_linalg_eig_requires_grad_unsupported_on_ascend                |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                                 | test_evas_masked_scatter_capture_bounds                            |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter_non_contiguous_                       |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter_non_contiguous_empty_                 |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_strided_negative_views                         |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_musa_short_source_preserves_destination        |      0 |      0 |       1 |        1 |
| tests/test_max_pool1d_with_indices.py                        | test_max_pool1d_with_indices_special_values                        |      0 |      0 |       1 |        1 |
| tests/test_max_pool1d_with_indices.py                        | test_max_pool1d_with_indices_bit_patterns                          |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                   | test_public_linear_rejects_mismatched_k_before_launch              |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                   | test_public_linear_valid_dimensions_match_reference                |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                   | test_public_linear_matches_fp64_and_keeps_default_configs          |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                   | test_public_linear_registered_aten_path                            |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                   | test_tuned_linear_capture_and_two_replays                          |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                   | test_parameter_metadata_and_values_preserved                       |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                   | test_public_selection_exclusion_branches                           |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                   | test_selection_metadata_rejections                                 |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                   | test_tuned_numerical_boundaries                                    |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                   | test_tuned_nonfinite_inputs                                        |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight                                  |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_size_inferred                    |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_params                           |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_out                              |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_special_values                   |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_rejects_backward                 |      0 |      0 |       1 |        1 |
| tests/test_cos.py                                            | test_cos_backward_large_argument_autograd                          |      0 |      1 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_dispatch_uses_gems_kernel                        |      0 |      1 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_forward_only_override_keeps_aten_autograd        |      0 |      1 |       0 |        1 |
| TOTAL                                                        |                                                                    |    574 |      3 |      92 |      669 |
|                       filepath                       |                                  function                                   | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | --------------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss                                                 |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_target_patterns                                 |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_default_reduction                               |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_extra_reduction_values                          |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_out                                             |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_noncontiguous                                   |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_backward                                        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_backward_duplicate_targets                      |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_backward_strided_grad_out                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_backward_large_class_count                      |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_empty_batch                                     |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_class_count                                     |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_class_split_path                                |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_special_values                                  |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_out_of_range_target                             |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_out_dtype                                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_out_invalid                                     |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_invalid_input_dtype                             |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_invalid_target_dtype                            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_invalid_target_shape                            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_invalid_reduction                               |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                 | test_multilabel_margin_loss_invalid_rank                                    |      1 |       0 |        1 |
| tests/test_mvlgamma_.py                              | test_special_multigammaln                                                   |      1 |       0 |        1 |
| tests/test_mvlgamma_.py                              | test_mvlgamma_                                                              |      1 |       0 |        1 |
| tests/test_nansum.py                                 | test_nansum                                                                 |      1 |       0 |        1 |
| tests/test_nansum.py                                 | test_nansum_dim                                                             |      1 |       0 |        1 |
| tests/test_nansum.py                                 | test_nansum_dim_out                                                         |      1 |       0 |        1 |
| tests/test_nansum.py                                 | test_nansum_out                                                             |      1 |       0 |        1 |
| tests/test_nansum.py                                 | test_nansum_edge                                                            |      1 |       0 |        1 |
| tests/test_native_batch_norm_legit_functional.py     | test_native_batch_norm_legit_functional                                     |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_backward                                                               |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_dispatch_and_compute                                                   |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_leaf_not_modified                                                      |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_saved_hooks_and_fresh_data                                             |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_nondefault_stream                                                      |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_zero_gradient_ownership                                                |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_inplace_ne_respects_each_gradient_requirement                          |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_dense_self_and_other_gradients                                         |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_inplace_broadcast_cannot_expand_destination                            |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_inference_skips_backward_plan_and_updates_version                      |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_no_grad_leaf_and_leaf_view_error_are_native_compatible                 |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_zero_backward_active_backend_stream                                    |      1 |       0 |        1 |
| tests/test_ne_backward_.py                           | test_graph_replay                                                           |      1 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py  | test_nested_from_padded_and_nested_example_3d                               |      1 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py  | test_nested_from_padded_and_nested_example_2d                               |      1 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py  | test_nested_from_padded_and_nested_example_ragged_idx                       |      1 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py  | test_nested_from_padded_and_nested_example_zero_length                      |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py          | test_accuracy_nested_tensor_storage_offsets                                 |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py          | test_nested_tensor_storage_offsets_from_shared_buffer_views                 |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py          | test_nested_tensor_storage_offsets_stored_offsets_with_gap                  |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py          | test_nested_tensor_storage_offsets_empty_nested                             |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py          | test_nested_tensor_storage_offsets_scalar_nesting                           |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py          | test_nested_tensor_storage_offsets_cpu_nested                               |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py          | test_nested_tensor_storage_offsets_aliases_native_metadata                  |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py          | test_nested_tensor_storage_offsets_non_nested_error                         |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py          | test_nested_tensor_storage_offsets_dispatch_stability                       |      1 |       0 |        1 |
| tests/test_new_full.py                               | test_new_full                                                               |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward.py                     | test_nll_loss2d_forward                                                     |      1 |       0 |        1 |
| tests/test_nonzero.py                                | test_nonzero                                                                |      1 |       0 |        1 |
| tests/test_nonzero.py                                | test_nonzero_exact_storage_and_tuple_axes                                   |      1 |       0 |        1 |
| tests/test_nonzero.py                                | test_nonzero_uses_aten_output_strides                                       |      1 |       0 |        1 |
| tests/test_nonzero.py                                | test_nonzero_dynamic_tile_boundaries                                        |      1 |       0 |        1 |
| tests/test_nonzero.py                                | test_nonzero_conjugate_view                                                 |      1 |       0 |        1 |
| tests/test_nonzero.py                                | test_nonzero_matrix_all_and_one_missing                                     |      1 |       0 |        1 |
| tests/test_nonzero.py                                | test_nonzero_wide_column_offsets                                            |      1 |       0 |        1 |
| tests/test_normal_backward_.py                       | test_backward                                                               |      1 |       0 |        1 |
| tests/test_normal_backward_.py                       | test_dispatch_and_compute                                                   |      1 |       0 |        1 |
| tests/test_normal_backward_.py                       | test_leaf_not_modified                                                      |      1 |       0 |        1 |
| tests/test_normal_backward_.py                       | test_saved_hooks_and_fresh_data                                             |      1 |       0 |        1 |
| tests/test_normal_backward_.py                       | test_nondefault_stream                                                      |      1 |       0 |        1 |
| tests/test_normal_backward_.py                       | test_zero_gradient_ownership                                                |      1 |       0 |        1 |
| tests/test_normal_backward_.py                       | test_normal_inplace_generator_dense_grad_and_version                        |      1 |       0 |        1 |
| tests/test_normal_backward_.py                       | test_normal_inplace_zero_backward_active_stream                             |      1 |       0 |        1 |
| tests/test_one_hot.py                                | test_one_hot                                                                |      1 |       0 |        1 |
| tests/test_one_hot.py                                | test_one_hot_inference_mode                                                 |      1 |       0 |        1 |
| tests/test_one_hot.py                                | test_one_hot_wide                                                           |      1 |       0 |        1 |
| tests/test_one_hot.py                                | test_one_hot_offset_and_reuse                                               |      1 |       0 |        1 |
| tests/test_ormqr_backward.py                         | test_backward                                                               |      1 |       0 |        1 |
| tests/test_ormqr_backward.py                         | test_dispatch_and_compute                                                   |      1 |       0 |        1 |
| tests/test_ormqr_backward.py                         | test_saved_hooks_and_fresh_data                                             |      1 |       0 |        1 |
| tests/test_ormqr_backward.py                         | test_nondefault_stream                                                      |      1 |       0 |        1 |
| tests/test_ormqr_backward.py                         | test_batched_ormqr_all_parameter_gradients                                  |      1 |       0 |        1 |
| tests/test_ormqr_backward.py                         | test_householder_vjp_is_independent_of_tf32                                 |      1 |       0 |        1 |
| tests/test_ormqr_backward.py                         | test_ormqr_rejects_unsupported_dtype                                        |      1 |       0 |        1 |
| tests/test_ormqr_backward.py                         | test_backward_private_buffer_does_not_mutate_caller                         |      1 |       0 |        1 |
| tests/test_pad_sequence.py                           | test_pad_sequence_correctness                                               |      1 |       0 |        1 |
| tests/test_pad_sequence.py                           | test_pad_sequence_padding_value                                             |      1 |       0 |        1 |
| tests/test_pad_sequence.py                           | test_pad_sequence_empty_error                                               |      1 |       0 |        1 |
| tests/test_pad_sequence.py                           | test_pad_sequence_high_rank_boundary                                        |      1 |       0 |        1 |
| tests/test_pad_sequence.py                           | test_pad_sequence_large_batch_correctness                                   |      1 |       0 |        1 |
| tests/test_pad_sequence.py                           | test_pad_sequence_invalid_shape                                             |      1 |       0 |        1 |
| tests/test_pad_sequence.py                           | test_pad_sequence_scalar_error                                              |      1 |       0 |        1 |
| tests/test_pad_sequence.py                           | test_pad_sequence_noncontiguous_boundary                                    |      1 |       0 |        1 |
| tests/test_pad_sequence.py                           | test_pad_sequence_mixed_device_error                                        |      1 |       0 |        1 |
| tests/test_pad_sequence.py                           | test_pad_sequence_mixed_dtype                                               |      1 |       0 |        1 |
| tests/test_pad_sequence.py                           | test_pad_sequence_zero_output                                               |      1 |       0 |        1 |
| tests/test_permute_copy.py                           | test_permute_copy                                                           |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_with_non_tensor_input                                  |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_mismatch_input_num1                                    |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_mismatch_input_num2                                    |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_mismatch_input_num3                                    |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_missing_output_dtype_promotion_rules                   |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_mismatch_output_num                                    |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_missing_input_info                                     |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_no_tensor_inputs1                                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_no_tensor_inputs2                                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_no_outputs1                                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_no_outputs2                                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_illegal_dtypes                                         |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_multiple_outputs                                       |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_without_non_tensor_args                               |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_non_tensor_args                                  |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_multiple_outputs                                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_broadcasting                                     |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_broadcasting2                                    |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_predefined_out                                   |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_some_predefined_out1                             |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_some_predefined_out2                             |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_bool_input_and_output                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_manual_instantiation                                  |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_nd_buffer                                        |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_nd_buffer_expand                                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_different_stride_order                           |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_gsl                                                   |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_0d_task                                               |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_zero_sized_task_unary                                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_zero_sized_task_binary                                |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_multithread                                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_multiprocess                                     |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_elementwise_tensor_tensor                                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_elementwise_tensor_scalar                                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_elementwise_broadcast                                          |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_elementwise_mixed_real_complex                                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_cross_tensor_tensor                                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_cross_tensor_scalar                                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_cross_broadcast                                                |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_real_inputs_bypass                                             |      1 |       0 |        1 |
| tests/test_polygamma.py                              | test_polygamma                                                              |      1 |       0 |        1 |
| tests/test_polygamma.py                              | test_polygamma_wide_domain                                                  |      1 |       0 |        1 |
| tests/test_polygamma.py                              | test_polygamma_out                                                          |      1 |       0 |        1 |
| tests/test_polygamma.py                              | test_polygamma_                                                             |      1 |       0 |        1 |
| tests/test_prelu_kernel_backward.py                  | test_prelu_kernel_backward                                                  |      1 |       0 |        1 |
| tests/test_prelu_kernel_backward.py                  | test_prelu_kernel_backward_per_channel                                      |      1 |       0 |        1 |
| tests/test_quantile_q_stride_contract.py             | test_quantile_q_storage_stride                                              |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d                                                   |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_quant_params                                      |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_qint_dtypes                                       |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_out_qint_dtypes                                   |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_default_stride                                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_out_default_stride                                |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_invalid_params                                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_out_invalid_params                                |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_invalid_rank                                      |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_zero_sized_dims                                   |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_empty_batch                                       |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_rejects_non_quantized                             |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_rejects_per_channel                               |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_out                                               |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_out_resizes                                       |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_out_adopts_input_qparams                          |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_out_dtype_mismatch                                |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_out_preserves_storage_offset                      |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_out_non_contiguous                                |      1 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                   | test_quantized_max_pool3d_non_contiguous_input                              |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_float_default_range                                             |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_integer_default_range                                           |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_float64_default_range                                           |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_bool_default_range                                              |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_float_bounded                                                   |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_integer_bounded                                                 |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_float_to_only                                                   |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_covers_every_value_of_small_interval                            |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_matches_reference_moments                                       |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_float_endpoints_are_rounded                                     |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_int32_full_int32_interval                                       |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_int64_wide_interval                                             |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_int64_full_int64_interval                                       |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_rejects_inverted_interval                                       |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_rejects_out_of_bounds_interval                                  |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_empty_tensor_is_a_no_op                                         |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_non_contiguous_tensor                                           |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_tail_shapes                                                     |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_consecutive_calls_advance_generator                             |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_wide_interval_consecutive_calls_advance_generator               |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_uses_the_supplied_generator                                     |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_from_                                                           |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_from_without_to                                                 |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_to_                                                             |      1 |       0 |        1 |
| tests/test_random_.py                                | test_random_to_integer                                                      |      1 |       0 |        1 |
| tests/test_reflection_pad1d.py                       | test_reflection_pad1d                                                       |      1 |       0 |        1 |
| tests/test_reflection_pad1d.py                       | test_reflection_pad1d_out                                                   |      1 |       0 |        1 |
| tests/test_relu6.py                                  | test_relu6                                                                  |      1 |       0 |        1 |
| tests/test_replication_pad1d.py                      | test_replication_pad1d                                                      |      1 |       0 |        1 |
| tests/test_replication_pad1d.py                      | test_replication_pad1d_out                                                  |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy                                                  |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_noncontiguous_input                              |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_broadcast_input                                  |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_storage_offset                                   |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_independent_storage                              |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_zero_dim                                         |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_size_mismatch                                    |      1 |       0 |        1 |
| tests/test_rms_norm.py                               | test_rms_norm                                                               |      1 |       0 |        1 |
| tests/test_rms_norm.py                               | test_rms_norm_pitched_rows                                                  |      1 |       0 |        1 |
| tests/test_rms_norm.py                               | test_rms_norm_compact_fallback                                              |      1 |       0 |        1 |
| tests/test_rms_norm.py                               | test_rms_norm_empty_rows                                                    |      1 |       0 |        1 |
| tests/test_rms_norm.py                               | test_operator_contract_rms_norm_forward                                     |      1 |       0 |        1 |
| tests/test_rms_norm.py                               | test_review_rms_norm_default_eps_public                                     |      1 |       0 |        1 |
| tests/test_rms_norm.py                               | test_review_rms_norm_prelaunch_shape_guard                                  |      1 |       0 |        1 |
| tests/test_rms_norm.py                               | test_review_rms_norm_empty_public_default                                   |      1 |       0 |        1 |
| tests/test_rms_norm.py                               | test_rms_norm_negative_view                                                 |      1 |       0 |        1 |
| tests/test_rot90.py                                  | test_rot90                                                                  |      1 |       0 |        1 |
| tests/test_rot90.py                                  | test_rot90_backward                                                         |      1 |       0 |        1 |
| tests/test_rot90.py                                  | test_rot90_backward_registered_dispatch                                     |      1 |       0 |        1 |
| tests/test_rot90.py                                  | test_rot90_backward_noncontiguous                                           |      1 |       0 |        1 |
| tests/test_rot90.py                                  | test_rot90_backward_nondefault_axes_and_partial_tiles                       |      1 |       0 |        1 |
| tests/test_rot90.py                                  | test_rot90_invalid_integer_dims_error                                       |      1 |       0 |        1 |
| tests/test_rot90.py                                  | test_rot90_backward_single_kernel                                           |      1 |       0 |        1 |
| tests/test_rot90.py                                  | test_rot90_backward_negative_view                                           |      1 |       0 |        1 |
| tests/test_rot90.py                                  | test_rot90_spec_grid                                                        |      1 |       0 |        1 |
| tests/test_rot90.py                                  | test_rot90_dims_high_rank                                                   |      1 |       0 |        1 |
| tests/test_rot90.py                                  | test_rot90_dims_general                                                     |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_eval                                                  |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_eval                                          |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_train                                                 |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_train                                         |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_train_sampling                                        |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_train_sampling                                |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_generator                                             |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_generator                                     |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_eval_is_side_effect_free                              |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_eval_is_side_effect_free                      |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_aliasing                                              |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_aliasing                                      |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_empty                                                 |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_empty                                         |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_non_contiguous                                |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_output_strides                                        |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_output_strides                                |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_invalid_args                                          |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_invalid_args                                  |      1 |       0 |        1 |
| tests/test_rwkv_mm_sparsity.py                       | test_rwkv_mmsparsity                                                        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py | test_scaled_dot_product_efficient_attention                                 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py | test_scaled_dot_product_efficient_attention_causal                          |      1 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py | test_scaled_dot_product_efficient_attention_logsumexp                       |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_vjp                                                                    |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_registered_forward_backward                                            |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_index_autograd                                                         |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_prepared_fresh_gradients                                               |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_prepared_current_stream_and_hooks                                      |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_prepared_saved_tensor_hook_layout                                      |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_scatter_add_saves_index_only                                           |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_scalar_scatter_vjp                                                     |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_scalar_scatter_native_unsupported_gradient_shape                       |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_scalar_scatter_invalid_dim                                             |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_scatter_add_supplied_gradient                                          |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_prepared_plan_rechecks_index_stride                                    |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_frozen_larger_source                                                   |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_backward_invalid_column                                                |      1 |       0 |        1 |
| tests/test_scatter_add_backward.py                   | test_registered_scatter_add_gradient                                        |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy                                                   |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_noncontiguous_input                               |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_strided_input                                     |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_broadcast_input                                   |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_storage_offset                                    |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_independent_storage                               |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_error_paths                                       |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign                                                                   |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign_out                                                               |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign_                                                                  |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign__noncontiguous                                                    |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign_special_values                                                    |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign_noncontiguous                                                     |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign_out_noncontiguous                                                 |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign_out_resizes_empty_tensor                                          |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign_out_rejects_mismatched_dtype                                      |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign_empty                                                             |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign_rejects_complex                                                   |      1 |       0 |        1 |
| tests/test_sign.py                                   | test_sign_out_special_values                                                |      1 |       0 |        1 |
| tests/test_sinc_backward.py                          | test_vjp                                                                    |      1 |       0 |        1 |
| tests/test_sinc_backward.py                          | test_sinc_small_values                                                      |      1 |       0 |        1 |
| tests/test_sinc_backward.py                          | test_registered_forward_backward                                            |      1 |       0 |        1 |
| tests/test_sinc_backward.py                          | test_pointwise_autograd                                                     |      1 |       0 |        1 |
| tests/test_sinc_backward.py                          | test_sinc_double_backward                                                   |      1 |       0 |        1 |
| tests/test_sinc_backward.py                          | test_sinc_half_large_input                                                  |      1 |       0 |        1 |
| tests/test_sinc_backward.py                          | test_mixed_layout_rounding                                                  |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet                                                                |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_complex                                                        |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_near_singular_scaled                                           |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_scaled_identity                                                |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_singular                                                       |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_1x1                                                            |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_empty_matrix                                                   |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_empty_batch                                                    |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_multi_dim_batch                                                |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_non_contiguous                                                 |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_nan_inf                                                        |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_large                                                          |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_large_1025                                                     |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_invalid_inputs                                                 |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_backward                                                       |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_batched_backward                                               |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_identity                                                       |      1 |       0 |        1 |
| tests/test_slow_conv_transpose2d_backward.py         | test_slow_conv_transpose2d_backward                                         |      1 |       0 |        1 |
| tests/test_soft_margin_loss_backward.py              | test_soft_margin_loss_backward                                              |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm                                                           |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_broadcast                                                 |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_out                                                       |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_noncontiguous                                             |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_rejects_shape_mismatch                                    |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_dense_mat1_fallback                                       |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_dense_mat1_uses_gems_addmm                                |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_out_resize                                                |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_dispatch_reaches_gems_impl                                             |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_out_dense_mat1                                            |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_out_overload_dispatch_reaches_gems_impl                                |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py               | test_sparse_compressed_tensor_explicit_size                                 |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py               | test_sparse_compressed_tensor_infer_size                                    |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py               | test_sparse_compressed_tensor_rejects_bad_layout                            |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py               | test_sparse_compressed_tensor_infer_size_scans_past_the_grid_cap            |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod                                                        |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_ignores_unstored_zeros                                 |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_stored_zero_wins                                       |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_empty_input                                            |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_dtype                                                  |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_unsorted_columns                                       |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_empty_rows_and_columns                                 |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_out                                                    |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_rejects_bad_request                                    |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl                                                  |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_selector                                         |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_dense_noncontiguous                              |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_strided_self                             |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_shape_mismatch                           |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_unknown_reduce                           |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_prod                                     |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_mm.py              | test_sparse_semi_structured_mm                                              |      1 |       0 |        1 |
| tests/test_special_bessel_j0.py                      | test_special_bessel_j0                                                      |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_large                                                  |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_small_positive                                         |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_negative                                               |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_mid                                                    |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_small_int                                              |      1 |       0 |        1 |
| tests/test_special_expm1.py                          | test_accuracy_special_expm1                                                 |      1 |       0 |        1 |
| tests/test_special_i1.py                             | test_special_i1                                                             |      1 |       0 |        1 |
| tests/test_special_i1.py                             | test_special_i1_out                                                         |      1 |       0 |        1 |
| tests/test_special_log_softmax.py                    | test_special_log_softmax                                                    |      1 |       0 |        1 |
| tests/test_special_log_softmax.py                    | test_special_log_softmax_large_n                                            |      1 |       0 |        1 |
| tests/test_special_ndtri.py                          | test_special_ndtri                                                          |      1 |       0 |        1 |
| tests/test_special_ndtri.py                          | test_special_ndtri_edge_values                                              |      1 |       0 |        1 |
| tests/test_special_ndtri.py                          | test_special_ndtri_non_contiguous                                           |      1 |       0 |        1 |
| tests/test_special_ndtri.py                          | test_special_ndtri_unsupported_dtype                                        |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v                                 |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v_scalar_n                        |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v_out_of_range_tensor             |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v_out_of_range_scalar             |      1 |       0 |        1 |
| tests/test_special_xlogy.py                          | test_special_xlogy                                                          |      1 |       0 |        1 |
| tests/test_special_xlogy.py                          | test_special_xlogy_                                                         |      1 |       0 |        1 |
| tests/test_special_xlogy.py                          | test_special_xlogy_tensor_scalar                                            |      1 |       0 |        1 |
| tests/test_special_xlogy.py                          | test_special_xlogy_scalar_tensor                                            |      1 |       0 |        1 |
| tests/test_square.py                                 | test_square                                                                 |      1 |       0 |        1 |
| tests/test_square.py                                 | test_square_                                                                |      1 |       0 |        1 |
| tests/test_square.py                                 | test_square_out                                                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma                                                         |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_statistics                                              |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_randomness                                              |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_tiny_alpha                                              |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_generator_reproducible                                  |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_rejects_non_floating                                    |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_rejects_float64                                         |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_generator_advances_state                                |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_native_autograd_contract                                |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward                                                |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_enters_custom_function                         |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_noncontiguous_and_expanded_grad                |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_small_alpha_taylor_branch                      |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_large_alpha                                    |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_empty_and_scalar                               |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_needs_input_grad                               |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_matches_fused_grad                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_first_order_only                               |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward                                                           |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_alpha                                                     |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_needs_input_grad                                          |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_real_scalar                                               |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_complex_tensor_tensor                                     |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_complex_scalar                                            |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_complex_conjugate_semantics                               |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_registered_dispatch                                       |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_cpu_isolation_while_enabled                               |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims                                                               |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_negative_dims                                                 |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_non_contiguous                                                |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_scalar_and_empty                                              |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_storage_offset_preserved                                      |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_shares_storage                                                |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_autograd                                                      |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_invalid_dims                                                  |      1 |       0 |        1 |
| tests/test_tan.py                                    | test_tan                                                                    |      1 |       0 |        1 |
| tests/test_tan.py                                    | test_tan_                                                                   |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward                                 |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_optional_grads                  |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_noncontiguous                   |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_empty                           |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_special_values                  |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_is_differentiable               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_invalid_shape                   |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_all_grads_none_short_circuit    |      1 |       0 |        1 |
| tests/test_threshold_backward_.py                    | test_threshold_backward_                                                    |      1 |       0 |        1 |
| tests/test_topk_backward.py                          | test_topk_backward                                                          |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz                                                                  |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_edge_cases                                                       |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_large_reduction                                                  |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_empty_input                                                      |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_single_length_dim                                                |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_invalid_dim                                                      |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_non_contiguous                                                   |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_int_promotion                                                    |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_fp64                                                             |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_complex                                                          |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_bool                                                             |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_invalid_dx                                                       |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_empty_dim_ordering                                               |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_single_length_dim_ordering                                       |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_bool_complex_ordering                                            |      1 |       0 |        1 |
| tests/test_trapz.py                                  | test_trapz_backward                                                         |      1 |       0 |        1 |
| tests/test_triton_lang_helper.py                     | test_patch_missing_nearbyint_uses_rint                                      |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py           | test_accuracy_underscore_sobol_engine_draw                                  |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py           | test_accuracy_underscore_sobol_engine_draw_with_offset                      |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py           | test_accuracy_underscore_sobol_engine_draw_edge_cases                       |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py           | test_accuracy_underscore_sobol_engine_draw_large                            |      1 |       0 |        1 |
| tests/test_unique2.py                                | test_unique2                                                                |      1 |       0 |        1 |
| tests/test_unique2.py                                | test_unique2_empty_input                                                    |      1 |       0 |        1 |
| tests/test_unique2.py                                | test_unique2_large_reduce                                                   |      1 |       0 |        1 |
| tests/test_unique2.py                                | test_unique2_edge_cases                                                     |      1 |       0 |        1 |
| tests/test_unique2.py                                | test_unique2_float_special_values                                           |      1 |       0 |        1 |
| tests/test_unsafe_masked_index.py                    | test_unsafe_masked_index                                                    |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d.py                    | test_upsample_bilinear2d                                                    |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward                                            |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_with_scale                                 |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_half_scale                                 |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_scale_gap                                  |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_empty                                      |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_uint8                                      |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_invalid_size                               |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_grad_input                                 |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py      | test_upsample_nearest_exact2d_backward                                      |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py      | test_upsample_nearest_exact2d_backward_with_scales                          |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args                                 |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_invalid_indices                 |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_invalid_metadata                |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_empty_nonunit_stride            |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_batch_compressed_stride    |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_nonempty_plain_stride           |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_dispatch                        |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_compressed_axis            |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_axis_metadata              |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_axis_invalid_indices       |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_large_batch                     |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander                                                                 |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_non_contiguous                                                  |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_int                                                             |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_int64_large                                                     |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_negative_values                                                 |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_fp64                                                            |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_complex                                                         |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_zero_n                                                          |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_negative_n                                                      |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_invalid_rank                                                    |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_output_dtype                                                    |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_fresh_tensor                                                   |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_bumps_on_inplace_ops                                           |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_inplace_under_no_grad                                          |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_views_share_base_counter                                       |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_noncontiguous_and_strided_views                                |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_dtype_sweep                                                    |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_sparse_layouts                                                 |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_inference_mode_raises                                          |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_meta_tensor                                                    |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_matches_reference_table                                        |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_dispatch_sentinel_composite_key                                |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_disjoint_from_native_neighbors                                 |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_non_tensor_input                                               |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_bump_sequence_matches_native                                   |      1 |       0 |        1 |
| tests/test_weight_norm.py                            | test_weight_norm                                                            |      1 |       0 |        1 |
| tests/test_xlogy_.py                                 | test_xlogy_                                                                 |      1 |       0 |        1 |
| tests/test_xlogy_.py                                 | test_xlogy_special_values_                                                  |      1 |       0 |        1 |
| tests/test_xlogy_.py                                 | test_xlogy_tensor_scalar_                                                   |      1 |       0 |        1 |
| tests/test_nonzero.py                                | test_nonzero_complex_strided_predicate                                      |      0 |       1 |        1 |
| tests/test_nonzero.py                                | test_nonzero_musa_compact_provider                                          |      0 |       1 |        1 |
| tests/test_one_hot.py                                | test_one_hot_c588_dispatch                                                  |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_int64_index                                           |      0 |       1 |        1 |
| tests/test_prelu_kernel_backward.py                  | test_prelu_kernel_backward_special_values                                   |      0 |       1 |        1 |
| tests/test_prelu_kernel_backward.py                  | test_prelu_kernel_backward_mixed_dtypes                                     |      0 |       1 |        1 |
| tests/test_relu6.py                                  | test_relu6_inplace_non_contiguous                                           |      0 |       1 |        1 |
| tests/test_relu6.py                                  | test_relu6_nan_propagation                                                  |      0 |       1 |        1 |
| tests/test_rms_norm.py                               | test_rms_norm_ascend_core_dim_boundary                                      |      0 |       1 |        1 |
| tests/test_rms_norm.py                               | test_rms_norm_ascend_core_dim_capped                                        |      0 |       1 |        1 |
| tests/test_rms_norm.py                               | test_rms_norm_ascend_small_shapes                                           |      0 |       1 |        1 |
| tests/test_rms_norm.py                               | test_rms_norm_ascend_review_empty                                           |      0 |       1 |        1 |
| tests/test_rms_norm.py                               | test_rms_norm_ascend_review_weight_gradient                                 |      0 |       1 |        1 |
| tests/test_rms_norm.py                               | test_operator_contract_rms_norm_crosses_int32_element_offset                |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_train_ascend                                          |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_train_ascend                                  |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_output_strides_ascend                                 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_output_strides_ascend                         |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_train_stream_advances_ascend                  |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_train_high_seed_ascend                        |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_eval_replay_consistent_ascend                 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                       | test_rrelu_with_noise_inplace_train_multi_device_ascend                     |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__preserves_view_storage                                           |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__all_16bit_values                                                 |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__fp32_wave_storage                                                |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__sparse_matrix_window                                             |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__small_bf16_encodings                                             |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__leaf_rejected_before_write                                       |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__protected_view                                                   |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__nonleaf_view_gradient                                            |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__direct_autograd                                                  |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__dual_view                                                        |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__direct_boundaries                                                |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__inference_guard                                                  |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__persistent_offset                                                |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign__aligned_pipeline_tail                                            |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_int64_extremes                                         |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_dynamic_shapes                                         |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_strides_and_alias                                      |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_dense_alias                                            |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_rejects_partial_overlap                                |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_narrow_strides                                         |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_2d_tiles                                               |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_negative_view_signed_zero                              |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_sliced_storage                                         |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_rejects_expanded_output                                |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_rejects_overlap_before_resize                          |      0 |       1 |        1 |
| tests/test_sign.py                                   | test_sign_out_ascend_resize_shared_storage                                  |      0 |       1 |        1 |
| tests/test_sinc_backward.py                          | test_backward_input_device_guard                                            |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_uncoalesced_coo                                  |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_duplicate_columns                                |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_unsorted_columns                                 |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_nonfinite_other                                  |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_block_layouts                            |      0 |       1 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_float8                                                 |      0 |       1 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_wide_window                                |      0 |       1 |        1 |
| TOTAL                                                |                                                                             |    494 |      56 |      550 |
