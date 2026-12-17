|                         filepath                         |                                 function                                 | passed | failed | skipped | SUBTOTAL |
| -------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/core/test_ref_as_candidate.py                      | test_default_candidate_is_the_current_public_export                      |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_reference_candidate_does_not_lookup_the_public_export               |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_missing_reference_is_explicit_before_any_candidate_lookup           |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_omitted_reference_and_nested_mode_restoration                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_real_hooks_ref_mode_full_grid_and_call_report                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_real_hooks_default_and_external_overrides                           |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_missing_declaration_fails_only_when_enabled_and_selected            |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_missing_or_unused_contract_cannot_pass                              |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_fixture_calls_do_not_replace_body                                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_fixture_contract_errors_are_failed_in_json                          |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_valid_reference_capability_skip_is_not_validation                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_actual_benchmark_methods_require_reference_invocation               |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_options_are_validated_only_when_enabled                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_stable_state_skips_mode_resolution_and_device_changes_recheck       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_expired_auto_failure_invalidates_dispatch_even_after_idle           |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_environment_changes_recheck_and_removal_restores_state              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_changed_mode_clears_compiled_entries                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_failed_resolution_is_not_cached                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_api_include_state_and_registry_changes_invalidate                   |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_live_mode_switches_preserve_default_cost_and_expanded               |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_invalid_live_setting_raises_until_fixed                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_explicit_default_ignores_irrelevant_model_and_include_changes       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_model_source_is_not_a_mode_selection_dependency                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_auto_fuse_invalidates_all_entries_for_the_same_model                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                            | test_status_uses_stderr_and_flush                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                            | test_exception_chain_redacts_url_secrets                                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                            | test_status_closed_stream_does_not_fail                                  |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                          | test_addmm_activation                                                    |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                          | test_addmm_activation_out                                                |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16                                            |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_extreme_values                             |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_boundary                                   |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_nan                                        |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                             | test_gems_log_prefix                                                     |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                             | test_gems_log_logger                                                     |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool3d_backward.py               | test_adaptive_avg_pool3d_backward_grad_input                             |      1 |      0 |       0 |        1 |
| tests/test_add_relu_.py                                  | test_add_relu__tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_addmm_.py                                     | test_addmm_                                                              |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                 | test_alias_copy                                                          |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                 | test_alias_copy_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                 | test_alias_copy_out_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                 | test_alias_copy_out_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                 | test_alias_copy_low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                 | test_and_tensor                                                          |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                 | test_and_tensor_bool                                                     |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                 | test_and_tensor_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                 | test_and_tensor_dtype_boundaries                                         |      1 |      0 |       0 |        1 |
| tests/test_archsinh.py                                   | test_arcsinh_                                                            |      1 |      0 |       0 |        1 |
| tests/test_arm_w4a8_g128.py                              | test_w4a8_g128_packer_rejects_invalid_contracts                          |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                                 | test_atleast_1d                                                          |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                                 | test_atleast_1d_nan_inf                                                  |      1 |      0 |       0 |        1 |
| tests/test_bartlett_window.py                            | test_bartlett_window                                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                         | test_bitwise_and_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                         | test_bitwise_and_scalar_                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                          | test_bitwise_or_tensor                                                   |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                          | test_bitwise_or_tensor_                                                  |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm                                                                 |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_empty_dimensions                                                |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_out_empty_dimensions                                            |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_empty_dimensions_reject_mismatch                                |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_empty_inner_dimension                                           |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_out_preserves_selected_storage                                  |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_rejects_out_of_incompatible_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_launch_grid_above_z_limit                                       |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_preserves_backend_keyword_arguments                             |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_empty_expanded_output                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                  | test_cast_Half                                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                  | test_cast_Half_strided                                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                  | test_cast_Half_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                  | test_cast_Half_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                       | test_celu                                                                |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                       | test_celu_                                                               |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_expanded_grad                                        |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_strided_grad                                         |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_unused_chunk                                         |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_empty_dim                                            |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_more_chunks_than_elems                               |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_accumulates                                          |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_forward_is_a_view                                             |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_through_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                 | test_coalesced_                                                          |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                 | test_coalesced__toggle                                                   |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                 | test_coalesced__invalid_layout                                           |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d.py                           | test_conv_depthwise2d                                                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo                                     |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_flags                               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_empty                               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_strided_inputs                      |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_out                                 |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_zero_dim                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_rank_mismatch               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_batch_mismatch              |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_unsupported_dtype           |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_positional_flags            |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_invalid_flag_type           |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_out_dtype_mismatch          |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                     | test_copy_sparse_to_sparse_                                              |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                     | test_copy_sparse_to_sparse_self_alias                                    |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                     | test_copy_sparse_to_sparse_dtype_conversion                              |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                     | test_copy_sparse_to_sparse_nonempty_shrink_raises                        |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                     | test_copy_sparse_to_sparse_nonempty_grow                                 |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                              | test_count_nonzero                                                       |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod                                                             |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_dtype                                                       |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_low_precision_multitile                                     |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace                                                     |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_long_row_int16                                      |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_low_precision_multitile                             |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_non_contiguous_tile_boundary                        |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_dtype_mismatch                                      |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_bool_unsupported                                    |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                | test_accuracy_detach_copy                                                |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                | test_accuracy_detach_copy_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                | test_accuracy_detach_copy_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                | test_accuracy_detach_copy_empty_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                | test_accuracy_detach_copy_zero_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                | test_accuracy_detach_copy_single_element                                 |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                | test_accuracy_detach_copy_autograd_contract                              |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                | test_accuracy_detach_copy_dispatch_stability                             |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                | test_accuracy_detach_copy_neg_view                                       |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                    | test_digamma                                                             |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                    | test_digamma_byte                                                        |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                    | test_digamma_int_rejects_inplace                                         |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                    | test_digamma_value_ranges                                                |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                    | test_digamma_params                                                      |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                    | test_digamma_broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                               | test_div_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                               | test_div_backward_functional                                             |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                               | test_div_backward_negative_denominator                                   |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                               | test_div_backward_non_contiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                               | test_div_backward_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                               | test_div_backward_zero_denominator                                       |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                               | test_div_backward_use_gems_entry                                         |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                  | test_dunder_or                                                           |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                  | test_dunder_or_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py  | test_embedding_bag_per_sample_weights_backward                           |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq_scalar_                                                          |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq__range                                                           |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq__self_compare                                                    |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq_scalar__range                                                    |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq_scalar__wrapped_number                                           |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq_scalar__special_scalars                                          |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                      | test_expm1                                                               |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                      | test_expm1_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                      | test_expm1_backward_expanded_grad                                        |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                      | test_expm1_                                                              |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                      | test_expm1_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_half_to_even    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_noncontiguous   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_out             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_empty           |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                              | test_fft_ifftshift                                                       |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                              | test_fft_ifftshift_int_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                              | test_fft_ifftshift_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                              | test_fft_ifftshift_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                       | test_flip_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                       | test_flip_backward_empty_or_singleton                                    |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                       | test_flip                                                                |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                       | test_flip_with_non_dense_input                                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_list                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_zero_tensor                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_inf_tie                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_inf_tie_large                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_nan                                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_mixed_dtypes                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_ord0_raises                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_length_mismatch                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_int_rejected                                  |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp                                                               |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp_backward_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp_backward_expanded_grad                                        |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp_backward_dispatch_registration                                |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp_backward_float64_unsupported                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_                                                        |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw__tensor_lr                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_amp                                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_mixed_state                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_channels_last                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_many_tensors                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_invalid                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_invalid_hyperparameter                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_dispatch                                                |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_optimizer                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_graph                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_launch_boundaries                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_bias_correction                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_invalid_lr_dtype                                        |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_bulk_validation                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_storage_offsets                                         |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                     | test_gather                                                              |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                     | test_gather_strided_index                                                |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                     | test_gather_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | test_grouped_gemm_w8a8                                                   |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_native                        |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_int8_extremes                 |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_pipeline                      |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_changing_expert_rows          |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                 | test_hardshrink                                                          |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                 | test_hardshrink_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_backward.py                          | test_hardtanh_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                  | test_accuracy_histogram_bin_ct                                           |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                  | test_accuracy_histogram_bin_ct_with_range                                |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                  | test_accuracy_histogram_bin_ct_with_weight                               |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                  | test_accuracy_histogram_bin_ct_with_density                              |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                  | test_accuracy_histogram_bins_tensor                                      |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                  | test_accuracy_histogram_bins_tensor_nonuniform                           |      1 |      0 |       0 |        1 |
| tests/test_hypot_.py                                     | test_hypot_                                                              |      1 |      0 |       0 |        1 |
| tests/test_igammac_backward.py                           | test_igammac_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                            | test__index_put_impl__acc_false                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                            | test__index_put_impl__acc_true                                           |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                            | test__index_put_impl__unsafe_param                                       |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                            | test__index_put_impl__error_all_none                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                            | test__index_put_impl__mixed_none_indices                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                            | test__index_put_impl__empty_selection_noop                               |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                            | test__index_put_impl__negative_index_wraps                               |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                            | test__index_put_impl__half_accumulate_duplicates                         |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_gems_route                                                   |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out_gems_route                                               |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm                                                              |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_int32_overflow                                               |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out_int32_overflow                                           |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_observes_mat2_inplace_updates                                |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_observes_inference_mat2_inplace_updates                      |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_does_not_reuse_packed_mat2_for_distinct_alias                |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out_noncontiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out_k_zero                                                   |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_invalid_inputs                                               |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_mixed_input_devices                                          |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out_validation                                               |      1 |      0 |       0 |        1 |
| tests/test_isclose.py                                    | test_isclose                                                             |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                       | test_ixor                                                                |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                       | test_ixor_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                        | test_le_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                        | test_le_scalar_                                                          |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_value_ranges                                                 |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma__value_ranges                                                |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_well_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma__well_ranges                                                 |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_large_positive                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma__large_positive                                              |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_negative_poles                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma__special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_missing_lgamma_uses_fallback                                        |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_fallback_lgamma                                                     |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma                                                              |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_                                                             |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_byte_                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_noncontiguous_input_and_out                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_rejects_different_input_ranks                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor.py                          | test_linalg_ldl_factor                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                            | test_linalg_lu_solve                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                            | test_linalg_lu_solve_batched                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                           | test_accuracy_linalg_multi_dot                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                           | test_accuracy_linalg_multi_dot_out                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                           | test_accuracy_linalg_multi_dot_out_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                           | test_error_linalg_multi_dot_requires_two_tensors                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_ind2                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_ind1                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_non_spd                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_zero_diagonal_pivot                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_blocked_path                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_ind3                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_ind1_higher_dim                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_singular                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_out                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_non_positive_ind                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_invalid_input                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_non_spd_blocked_path                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_blocked_path_singular                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_input_not_mutated                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_out_overwrites_and_non_contiguous                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_permutation_4x4                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_degenerate_leading_block                           |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p                                                               |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_value_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_noncontiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_                                                              |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p__value_ranges                                                 |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward_expanded_grad                                        |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward_matches_aten_rounding                                |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward_via_torch_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                       | test_log_sigmoid_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                       | test_log_sigmoid_backward_out                                            |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                       | test_log_sigmoid_backward_out_noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                       | test_log_sigmoid_backward_contiguous_buffer                              |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                       | test_log_sigmoid_backward_out_contiguous_buffer                          |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                       | test_log_sigmoid_backward_via_autograd                                   |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                | test_logical_not                                                         |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                | test_logical_not_                                                        |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                | test_logical_not__value_ranges                                           |      1 |      0 |       0 |        1 |
| tests/test_masked_scale.py                               | test_masked_scale                                                        |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd                                                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py           | test_accuracy_max_pool3d_with_indices_backward                           |      1 |      0 |       0 |        1 |
| tests/test_mixed_dtypes_linear.py                        | test_mixed_dtypes_linear                                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis                                                            |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_int_dtype                                                  |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_intlist_overload                                           |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_identity                                                   |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_result_aliases_input                                       |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_non_contiguous_input                                       |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_empty_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_autograd                                                   |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_out_of_range                                               |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_destination_out_of_range                                   |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_length_mismatch                                            |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_repeated_axis                                              |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_0d_out_of_range                                            |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                         | test_mv                                                                  |      1 |      0 |       0 |        1 |
| tests/test_native_channel_shuffle.py                     | test_native_channel_shuffle                                              |      1 |      0 |       0 |        1 |
| tests/test_negative_.py                                  | test_negative_                                                           |      1 |      0 |       0 |        1 |
| tests/test_negative_.py                                  | test_negative__low_precision                                             |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py           | test_nested_tensor_softmax_with_shape                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py           | test_nested_tensor_softmax_with_shape_full_length                        |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d.py                                 | test_nll_loss2d                                                          |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d.py                                 | test_nll_loss2d_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                             | test_nonzero_static_dtypes                                               |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                             | test_nonzero_static_cases                                                |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                             | test_nonzero_static_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                             | test_nonzero_static_argument_errors                                      |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                             | test_nonzero_static_rejects_bool_arguments                               |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                             | test_nonzero_static_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                             | test_nonzero_static_ascend_paths                                         |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                             | test_nonzero_static_ascend_sparse_group_fallback                         |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                             | test_nonzero_static_ascend_bfloat16_special_values                       |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                 | test_accuracy_not_equal_                                                 |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                 | test_accuracy_not_equal__low_precision                                   |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                 | test_accuracy_not_equal_scalar_                                          |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                 | test_accuracy_not_equal_scalar__low_precision                            |      1 |      0 |       0 |        1 |
| tests/test_or_tensor.py                                  | test_or_tensor                                                           |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                          | test_pairwise_distance_accuracy                                          |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                          | test_pairwise_distance_broadcast                                         |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                          | test_pairwise_distance_ndim3plus                                         |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                          | test_pairwise_distance_broadcast_ndim3plus                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py             | test_balanced_grid_partition                                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py             | test_balanced_grid_partition_rejects_nonpositive_tiles                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py             | test_balanced_grid_partition_rejects_nonpositive_max_grid                |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py             | test_codegen_config_balance_grid_defaults_off                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py             | test_codegen_config_accepts_balance_grid_opt_in                          |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py             | test_balanced_grid_partition_covers_each_tile_once                       |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py             | test_balanced_grid_generated_wrapper_source_and_runtime_partition        |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py             | test_balanced_grid_cache_isolation                                       |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py             | test_balanced_grid_real_kernel_covers_non_power_of_two_tail              |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                       | test_prod                                                                |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                       | test_prod_dim_int                                                        |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                       | test_prod_dim_multi_tile                                                 |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d_backward.py                  | test_reflection_pad3d_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d.py                          | test_replication_pad1d                                                   |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d.py                          | test_replication_pad1d_out                                               |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                          | test_resize_as_sparse__coo_grow                                          |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                          | test_resize_as_sparse__coo_identity                                      |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                          | test_resize_as_sparse__coo_empty_to_dense_dims                           |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                          | test_resize_as_sparse__coo_empty_change_dims                             |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                          | test_resize_as_sparse__coo_nonempty_dense_template_raises                |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                          | test_resize_as_sparse__coo_shrink_raises                                 |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                          | test_resize_as_sparse__unsupported_layouts                               |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                          | test_resize_as_sparse__storage_alias                                     |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                          | test_resize_as_sparse__hybrid                                            |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                              | test_accuracy_rnn_relu_cell                                              |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                              | test_accuracy_rnn_relu_cell_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                              | test_accuracy_rnn_relu_cell_zero_sized                                   |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                              | test_accuracy_rnn_relu_cell_invalid_input                                |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                              | test_accuracy_rnn_relu_cell_autograd_graph                               |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                              | test_accuracy_rnn_relu_cell_keyword_arguments                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu.py                                      | test_rrelu                                                               |      1 |      0 |       0 |        1 |
| tests/test_rrelu.py                                      | test_rrelu_                                                              |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                      | test_runtime_tuple_keys_preserve_nested_abi_without_values               |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                      | test_tensor_tuple_keys_do_not_keep_tensor_storage_alive                  |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                      | test_tensor_tuple_keys_include_dtype_and_alignment                       |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                      | test_pointwise_schema_preserves_explicit_constexpr_arguments             |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                             | test_scatter_reduce_add                                                  |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                             | test_scatter_reduce_multiply                                             |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                             | test_scatter_reduce_add_                                                 |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                             | test_scatter_reduce_multiply_                                            |      1 |      0 |       0 |        1 |
| tests/test_selu.py                                       | test_selu                                                                |      1 |      0 |       0 |        1 |
| tests/test_selu.py                                       | test_selu_                                                               |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                              | test_vjp                                                                 |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                              | test_backward_mixed_dtype_contract                                       |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                              | test_backward_integral_promotion                                         |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                              | test_registered_forward_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                              | test_registered_backward_schema                                          |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                              | test_out_partial_overlap                                                 |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                              | test_pointwise_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                              | test_native_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                              | test_second_derivatives_input_and_incoming_gradient                      |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d_backward.py               | test_slow_conv_dilated2d_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                    | test_softmax_wide_inner_row                                              |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                    | test_softmax                                                             |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                    | test_softmax_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                    | test_softmax_backward_out                                                |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                    | test_softmax_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                    | test_softmax_backward_split_reduction                                    |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                    | test_softmax_backward_consumes_forward_output                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                          | test_sparse_bsr_tensor_explicit_size                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                          | test_sparse_bsr_tensor_infer_size                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                          | test_sparse_bsr_tensor_blocksize                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                          | test_sparse_bsr_tensor_rejects_wrong_layout                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm.py                                  | test_sparse_mm                                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm.py                                  | test_sparse_mm_reduce                                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm.py                                  | test_sparse_mm_dense_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm.py                                  | test_sparse_mm_rejects_dense_sparse                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm.py                                  | test_sparse_mm_rejects_shape_mismatch                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm.py                                  | test_sparse_mm_reduce_rejects_non_csr                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm.py                                  | test_sparse_mm_reduce_rejects_unknown_reduce                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm.py                                  | test_dispatch_reaches_gems_impl                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm.py                                  | test_cpu_inputs_fall_back_without_recursing                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm.py                                  | test_requires_grad_rejected                                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm.py                                  | test_reduce_against_aten_cpu                                             |      1 |      0 |       0 |        1 |
| tests/test_special_bessel_y0.py                          | test_special_bessel_y0                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_expit.py                              | test_special_expit                                                       |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_tensor_tensor_broadcast               |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_fast_degrees                          |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_special_x                             |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_promotion_and_nonfinite_degree        |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_large_degree_fast_exit_and_recurrence |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_is_not_differentiable                 |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_n_scalar                              |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_x_scalar                              |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_scalar_noncontiguous_layouts          |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_out                                   |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_out_resize_and_noncontiguous          |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_n_scalar_out                          |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_x_scalar_out                          |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_rejects_unsupported_compute_dtype     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                            | test_model_loaded_once_per_version                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                            | test_proposer_cache_separates_outer_package_versions                     |      0 |      0 |       1 |        1 |
| tests/test_and_tensor.py                                 | test_and_tensor_non_contiguous                                           |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                              | test_w4a8_g128_matches_reference                                         |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                              | test_w4a8_g128_decode_is_repeatable                                      |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                          | test_beam_search_score                                                   |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                          | test_beam_search_score_                                                  |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8                                                        |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8_channel_graph                                          |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8_channel_layouts                                        |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8_large_stride                                           |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8_dispatch_graph                                         |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8_empty_channel                                          |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_mthreads_bmm_large_batch_routes_to_flattened_fma                    |      0 |      0 |       1 |        1 |
| tests/test_cast_Half.py                                  | test_cast_Half_complex_layout                                            |      0 |      0 |       1 |        1 |
| tests/test_cast_Half.py                                  | test_cast_Half_complex_noncontiguous_grad                                |      0 |      0 |       1 |        1 |
| tests/test_conj.py                                       | test_conj                                                                |      0 |      0 |       1 |        1 |
| tests/test_conj.py                                       | test__conj                                                               |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_forward.py                    | test_cudnn_attention_forward                                             |      0 |      0 |       1 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_ords                                          |      0 |      0 |       1 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_native                                                  |      0 |      0 |       1 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_alignment_classes                                       |      0 |      0 |       1 |        1 |
| tests/test_glu_jvp.py                                    | test_glu_jvp                                                             |      0 |      0 |       1 |        1 |
| tests/test_glu_jvp.py                                    | test_glu_jvp_non_contiguous                                              |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | test_grouped_gemm_w8a8_dtypes_tails                                      |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | test_grouped_gemm_w8a8_changing_expert_rows                              |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | test_grouped_gemm_w8a8_fp8_partial_n_tile                                |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_async                         |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_gemv_cache_tail               |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes                |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_fp8_encodings                |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation            |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                          | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups       |      0 |      0 |       1 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_conjugated_view                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_small_boundaries                                   |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_integer_dtype_raises                               |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_complex_dtype_raises                               |      0 |      0 |       1 |        1 |
| tests/test_log1p.py                                      | test_log1p_float8                                                        |      0 |      0 |       1 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward_fused_kernel_count                                   |      0 |      0 |       1 |        1 |
| tests/test_logical_not.py                                | test_logical_not__float8                                                 |      0 |      0 |       1 |        1 |
| tests/test_long_kthvalue.py                              | test_long_kthvalue                                                       |      0 |      0 |       1 |        1 |
| tests/test_long_kthvalue.py                              | test_long_kthvalue_architecture_fallback                                 |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_strided_other                                             |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_strided_input                                             |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_with_indices_backward.py           | test_accuracy_max_pool3d_with_indices_backward_channels_last_3d          |      0 |      0 |       1 |        1 |
| tests/test_negative_.py                                  | test_negative__fp8                                                       |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                             | test_nonzero_static_cuda_complex                                         |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                             | test_nonzero_static_cuda_paths                                           |      0 |      0 |       1 |        1 |
| tests/test_pairwise_distance.py                          | test_pairwise_distance_fp64                                              |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                              | test_rdna4_softmax_gate_engages                                          |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                              | test_rdna4_softmax_gate_defers                                           |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                              | test_rdna4_softmax_gate_limits_follow_element_width                      |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                              | test_rdna4_softmax                                                       |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                              | test_rdna4_softmax_out                                                   |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                              | test_rdna4_softmax_half_to_float                                         |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                              | test_rdna4_softmax_neg_inf                                               |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                              | test_rdna4_softmax_at_row_cap                                            |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                              | test_rdna4_softmax_non_contiguous                                        |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu_cell.py                              | test_accuracy_rnn_relu_cell_complex_rejected                             |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_cudnn_attention.py         | test_scaled_dot_product_cudnn_attention                                  |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_cudnn_attention.py         | test_scaled_dot_product_cudnn_attention_with_attn_bias                   |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_cudnn_attention.py         | test_scaled_dot_product_cudnn_attention_logsumexp                        |      0 |      0 |       1 |        1 |
| tests/test_silu_backward.py                              | test_backward_input_device_guard                                         |      0 |      0 |       1 |        1 |
| tests/test_silu_backward.py                              | test_double_precision_gradcheck_and_gradgradcheck                        |      0 |      0 |       1 |        1 |
| tests/test_softmax.py                                    | test_softmax_backward_half_to_float                                      |      0 |      0 |       1 |        1 |
| tests/test_special_laguerre_polynomial_l.py              | test_special_laguerre_polynomial_l_scalar_float64_precision              |      0 |      0 |       1 |        1 |
| tests/test_eq_.py                                        | test_eq__broadcast                                                       |      0 |      1 |       0 |        1 |
| tests/test_softmax.py                                    | test_softmax_backward_dim_and_empty                                      |      0 |      1 |       0 |        1 |
| tests/test_softmax.py                                    | test_softmax_backward_kernel_attribution                                 |      0 |      1 |       0 |        1 |
| tests/test_softmax.py                                    | test_softmax_backward_out_and_strided_grad                               |      0 |      1 |       0 |        1 |
| TOTAL                                                    |                                                                          |    439 |      4 |      66 |      509 |
|                  filepath                  |                            function                            | passed | skipped | SUBTOTAL |
| ------------------------------------------ | -------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_special_modified_bessel_i1.py   | test_special_modified_bessel_i1                                |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i1.py   | test_special_modified_bessel_i1_out                            |      1 |       0 |        1 |
| tests/test_special_spherical_bessel_j0.py  | test_special_spherical_bessel_j0                               |      1 |       0 |        1 |
| tests/test_square.py                       | test_square                                                    |      1 |       0 |        1 |
| tests/test_square.py                       | test_square_                                                   |      1 |       0 |        1 |
| tests/test_square.py                       | test_square_out                                                |      1 |       0 |        1 |
| tests/test_stft.py                         | test_stft_unsupported_shell_input_dtype                        |      1 |       0 |        1 |
| tests/test_stft.py                         | test_stft_finite_extremes                                      |      1 |       0 |        1 |
| tests/test_stft.py                         | test_stft_nonfinite_window_support                             |      1 |       0 |        1 |
| tests/test_stft.py                         | test_stft_empty_batch_or_signal_follows_native                 |      1 |       0 |        1 |
| tests/test_stft.py                         | test_stft_invalid_inputs                                       |      1 |       0 |        1 |
| tests/test_stft.py                         | test_stft_center_rejects_explicit_align                        |      1 |       0 |        1 |
| tests/test_stft.py                         | test_stft_empty_batch_gradients                                |      1 |       0 |        1 |
| tests/test_stft.py                         | test_stft_center_empty_batch_gradients                         |      1 |       0 |        1 |
| tests/test_sym_size.py                     | test_sym_size                                                  |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_required_tle_covers_every_primitive_the_ops_call          |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_missing_keywords_reports_only_absent_names                |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_missing_keywords_accepts_var_keyword                      |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_missing_keywords_unreadable_signature_defers              |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_missing_keywords_unwraps_triton_builtins                  |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_probe_honours_the_environment_opt_out                     |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_env_disabled_spellings                                    |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_env_not_disabled_by_other_values                          |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_probe_reports_a_reason_when_unavailable                   |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_probe_handles_runtime_error_from_tle_getattr              |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_compile_error_is_recognised_by_module_and_name            |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_unrelated_errors_are_not_compile_errors                   |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_compile_error_recognised_through_a_subclass               |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_raised_inside_triton_distinguishes_the_deepest_frame      |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_raised_inside_triton_ignores_unrelated_exception_types    |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_tile_helpers_agree_with_each_other                        |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_tile_rows_is_a_power_of_two_within_bounds                 |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_tile_rows_never_returns_zero_for_an_overwide_row          |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_tile_rows_shrinks_as_live_tiles_grow                      |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_next_pow2_matches_triton_above_zero                       |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_next_pow2_documented_difference_at_zero                   |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_has_no_duplicates                                         |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py            | test_has_no_duplicates_on_an_empty_index                       |      1 |       0 |        1 |
| tests/test_to_sparse_backward.py           | test_to_sparse_backward_sparse_grad                            |      1 |       0 |        1 |
| tests/test_to_sparse_backward.py           | test_to_sparse_backward_dense_grad                             |      1 |       0 |        1 |
| tests/test_trilinear.py                    | test_trilinear_basic                                           |      1 |       0 |        1 |
| tests/test_trilinear.py                    | test_trilinear_with_reduction                                  |      1 |       0 |        1 |
| tests/test_trilinear.py                    | test_trilinear_broadcast                                       |      1 |       0 |        1 |
| tests/test_trilinear.py                    | test_trilinear_large_reduction                                 |      1 |       0 |        1 |
| tests/test_trilinear.py                    | test_trilinear_out                                             |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py | test_accuracy_underscore_sobol_engine_draw                     |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py | test_accuracy_underscore_sobol_engine_draw_with_offset         |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py | test_accuracy_underscore_sobol_engine_draw_edge_cases          |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py | test_accuracy_underscore_sobol_engine_draw_large               |      1 |       0 |        1 |
| tests/test_unique_dim.py                   | test_unique_dim_int                                            |      1 |       0 |        1 |
| tests/test_unique_dim.py                   | test_unique_dim_float                                          |      1 |       0 |        1 |
| tests/test_unique_dim.py                   | test_unique_dim_returns_three_tensors                          |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward                               |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_grad_input                    |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_layout                        |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_impulse                       |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_resize                        |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_invalid                       |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_out_error                     |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_deterministic                 |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_nonfinite_cpu_reference       |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_extreme_positive_scale        |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_bfloat16_scalar_rounding      |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward                               |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_grad_input                    |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_grad_input_contiguous         |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_channels_last_tiles           |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_strided_tiles                 |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_cpu_legacy_reference          |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_native_device_scales          |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_scale_contract                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_grad_input_scale_contract     |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_grad_input_resize             |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_grad_input_mismatch           |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_invalid                       |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_requires_positive_scales      |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_deterministic                 |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_accumulates_fp32              |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_int64_address                 |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy                                               |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_out                                           |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_values_view                                   |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_out_into_offset_buffer                        |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_out_into_strided_view                         |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_special_values                                |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_out_special_values                            |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_backward                                      |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_rejects_dense_input                           |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_rejects_non_tensor_input                      |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_out_rejects_mismatched_dtype                  |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test__values_copy                                              |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test__values_copy_empty                                        |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test__values_copy_out                                          |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_noncontiguous_stored_values                   |      1 |       0 |        1 |
| tests/test_values_copy.py                  | test_values_copy_out_noncontiguous_stored_values               |      1 |       0 |        1 |
| tests/test_vstack.py                       | test_accuracy_vstack                                           |      1 |       0 |        1 |
| tests/test_stft.py                         | test_stft_window_promotes_low_precision_input                  |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_ascend_complex_half_promotion                        |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft                                                      |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_center                                               |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_torch_dispatch                                       |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_real_output_and_complex_window_promotion             |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_gradients                                            |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_padding_and_promotion_gradients                      |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_empty_signal_gradients                               |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_lazy_views                                           |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_chunked_forward_and_backward                         |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_nonfinite                                            |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_default_align_odd_window_native_boundary             |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_fused_complex_window_gradients                       |      0 |       1 |        1 |
| tests/test_stft.py                         | test_stft_center_fused_complex_window_gradients                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py            | test_required_tle_keywords_exist_in_this_build                 |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py            | test_call_degrades_on_compile_error_and_memoizes               |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py            | test_call_propagates_a_real_bug                                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py            | test_strict_mode_raises_instead_of_degrading                   |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py            | test_call_passes_arguments_through_and_returns_the_fast_result |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_fp64_opmath                   |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py  | test_upsample_bicubic2d_backward_iluvatar_fp64_rejected        |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_preserves_fp64                |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_uint8                         |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py  | test_upsample_nearest2d_backward_iluvatar_rejects_fp64         |      0 |       1 |        1 |
| tests/test_values_copy.py                  | test_values_copy_rejects_vendor_unsupported_layout             |      0 |       1 |        1 |
| TOTAL                                      |                                                                |     96 |      26 |      122 |
