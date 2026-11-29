|                           filepath                            |                                  function                                   | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------------------- | --------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_reference_only.py                             | test_benchmark_runs_original_baseline_once                                  |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_backward_reference_uses_original_grad_semantics                        |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_skip_native_is_not_a_pass_or_failure                                   |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_failure_is_not_passed                                        |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_capability_failures_are_recorded_individually_and_later_cases_run      |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_failure_categories_do_not_guess_api_or_dtype_support                   |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_capability_failure_does_not_continue_after_sync_failure                |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_interrupt_propagates_and_leaves_unexecuted_cases             |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_capability_failure_before_invocation_keeps_zero_call_count             |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_source_skip_preserves_node_semantics_and_unexecuted_records            |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_unsupported_custom_runner_cannot_execute_candidate                     |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_conflicting_modes_are_rejected                                         |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_report_replaces_stale_data_and_preserves_case_skips          |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_unknown_case_selection_fails                                 |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_partial_calls_before_pytest_skip_do_not_claim_complete_readiness       |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_mode_cannot_run_correctness_pytest                           |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_only_defaults_to_core_without_changing_normal_defaults       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                           | ModelSourceTests.test_defaults_and_once_only                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                           | ModelSourceTests.test_explicit_sources_including_empty_are_preserved        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                           | ModelSourceTests.test_manifest_schema_and_wheel_data                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                           | ModelSourceTests.test_version_preferences_preserved                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                 | test_status_uses_stderr_and_flush                                           |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                 | test_exception_chain_redacts_url_secrets                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                 | test_status_closed_stream_does_not_fail                                     |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                        | test__saturate_weight_to_fp16                                               |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                        | test__saturate_weight_to_fp16_extreme_values                                |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                        | test__saturate_weight_to_fp16_boundary                                      |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                        | test__saturate_weight_to_fp16_nan                                           |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                             | test_accuracy_adaptive_avg_pool2d_forward                                   |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                             | test_accuracy_adaptive_avg_pool2d_boundary_layout                           |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                             | test_accuracy_adaptive_avg_pool2d_out                                       |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                             | test_accuracy_adaptive_avg_pool2d_out_layout                                |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                             | test_accuracy_adaptive_avg_pool2d_out_resizes                               |      1 |      0 |       0 |        1 |
| tests/test_addbmm_.py                                         | test_accuracy_addbmm_                                                       |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py                 | test_validate_sparse_bsc_tensor_args                                        |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py                 | test_validate_sparse_bsc_tensor_args_invalid_indices                        |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py                 | test_validate_sparse_bsc_tensor_args_invalid_metadata                       |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py                 | test_validate_sparse_bsc_tensor_args_dispatch                               |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py                 | test_validate_sparse_bsc_tensor_args_zero_compressed_axis                   |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py                 | test_validate_sparse_bsc_tensor_args_zero_axis_metadata                     |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py                 | test_validate_sparse_bsc_tensor_args_zero_axis_invalid_indices              |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py                 | test_validate_sparse_bsc_tensor_args_empty_plain_stride                     |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py                 | test_validate_sparse_bsc_tensor_args_zero_batch_compressed_stride           |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py                 | test_validate_sparse_bsc_tensor_args_large_batch                            |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos_                                                                |      1 |      0 |       0 |        1 |
| tests/test_arm_w4a8_g128.py                                   | test_w4a8_g128_packer_rejects_invalid_contracts                             |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                                      | test_atleast_1d                                                             |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                                      | test_atleast_1d_nan_inf                                                     |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_elemt.py                                | test_batch_norm_elemt                                                       |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli_                                                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli_various_p                                                    |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli                                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                     | test_bitwise_not                                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                     | test_bitwise_not_                                                           |      1 |      0 |       0 |        1 |
| tests/test_cdist_forward.py                                   | test_cdist_forward                                                          |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                           | test_clamp                                                                  |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                           | test_clamp_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                     | test_concatenate                                                            |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                     | test_concatenate_empty_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc_backward.py                               | test_conv_tbc_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_copysign_.py                                       | test_copysign_                                                              |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                           | test_cross                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                           | test_cross_default_dim                                                      |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                           | test_cross_noncontiguous_input_and_out                                      |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                           | test_cross_rejects_different_input_ranks                                    |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                          | test_cummax                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                          | test_cummax_with_nan                                                        |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                          | test_cummaxmin_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                       | test_cast_Long                                                              |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                       | test_cast_Long_strided                                                      |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                                | test_diagonal_scatter                                                       |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                                | test_diagonal_scatter_offset                                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                                | test_diagonal_scatter_negative_offset                                       |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                                | test_diagonal_scatter_non_last_dims                                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                                | test_diagonal_scatter_large_offset                                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                                | test_diagonal_scatter_non_square                                            |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                        | test_dropout_                                                               |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                        | test_dropout__noop                                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                 | test_embedding_spmdm_matches_embedding_bag                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                 | test_embedding_spmdm_index_dtypes                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                 | test_embedding_spmdm_noncontiguous_inputs                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                 | test_embedding_spmdm_validation                                             |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                            | test_special_exp2                                                           |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                            | test_exp2                                                                   |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                            | test_exp2_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                             | test_diag_embed_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                             | test_diag_embed_backward_bridge                                             |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                             | test_diag_embed_backward_use_gems_entry                                     |      1 |      0 |       0 |        1 |
| tests/test_fft.py                                             | test_fft                                                                    |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                          | test_accuracy_fliplr                                                        |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                          | test_accuracy_fliplr_non_float                                              |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                          | test_accuracy_fliplr_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                          | test_fliplr_rejects_inputs_with_fewer_than_two_dims                         |      1 |      0 |       0 |        1 |
| tests/test_frac_.py                                           | test_frac_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py     | test_q_path                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py     | test_kv_path                                                                |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py     | test_combined                                                               |      1 |      0 |       0 |        1 |
| tests/test_gather_block_quantized.py                          | test_gather_block_quantized                                                 |      1 |      0 |       0 |        1 |
| tests/test_get_paged_mqa_logits_metadata.py                   | test_get_paged_mqa_logits_metadata                                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                 | test_grid_sampler_2d                                                        |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                 | test_grid_sampler_2d_oh_ne_iw                                               |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                 | test_grid_sampler_2d_nearest_half_integer                                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                 | test_grid_sampler_2d_dim_one_reflection                                     |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window                                                         |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic                                                |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic_alpha                                          |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic_alpha_beta                                     |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh_                                                              |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh__explicit                                                     |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh__special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                           | test_accuracy_histc                                                         |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                           | test_accuracy_histc_with_range                                              |      1 |      0 |       0 |        1 |
| tests/test_hypot_.py                                          | test_hypot_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_sparse_backward.py                   | test_embedding_bag_sparse_backward_sum                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_sparse_backward.py                   | test_embedding_bag_sparse_backward_mean                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_sparse_backward.py                   | test_embedding_bag_sparse_backward_per_sample_weights                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_sparse_backward.py                   | test_embedding_bag_sparse_backward_padding_idx                              |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                      | test_gt_scalar_                                                             |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                      | test_gt_scalar__byte                                                        |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                     | test_is_all_true                                                            |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                     | test_accuracy_is_all_true_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                        | test_isposinf                                                               |      1 |      0 |       0 |        1 |
| tests/test_lcm.py                                             | test_lcm                                                                    |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                         | test_missing_lgamma_uses_fallback                                           |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                         | test_fallback_lgamma                                                        |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                         | test_lgamma                                                                 |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                         | test_lgamma_                                                                |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                         | test_lgamma_byte_                                                           |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                 | test_feature_dropout                                                        |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                 | test_feature_dropout_no_train                                               |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                 | test_feature_dropout_p_zero                                                 |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                 | test_feature_dropout_p_one                                                  |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                 | test_feature_dropout_inplace                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                | test_linalg_lu_factor                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                | test_linalg_lu_factor_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                | test_linalg_lu_factor_zero_pivot                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                | test_linalg_lu_factor_zero_pivot_no_pivot_dense                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                | test_accuracy_linalg_multi_dot                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                | test_accuracy_linalg_multi_dot_out                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                | test_accuracy_linalg_multi_dot_out_noncontiguous                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                | test_error_linalg_multi_dot_requires_two_tensors                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_lower_left                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_upper_left                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_right                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_unitriangular                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_batched                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_batched_multiblock                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_grid_above_core_count                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_linalg_solve_triangular_out                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_residual_f64                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_empty                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_large_n_f64                                                            |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                 | test_linear_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                 | test_linear_backward_grad_input_only                                        |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                 | test_linear_backward_grad_weight_only                                       |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                 | test_linear_backward_grad_bias_only                                         |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid.py                                     | test_log_sigmoid                                                            |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                                         | test_glu_jvp                                                                |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                                         | test_glu_jvp_non_contiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                 | test_linalg_lu_solve                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                 | test_linalg_lu_solve_batched                                                |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                | test_make_per_tensor_quantized_tensor                                       |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                | test_make_per_tensor_quantized_tensor_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                | test_make_per_tensor_quantized_tensor_empty                                 |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                | test_make_per_tensor_quantized_tensor_out                                   |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax_backward.py                         | test_masked_softmax_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_add_relu.py                                        | test_add_relu                                                               |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                               | test_median_dim_values                                                      |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                               | test_median_dim_values_keepdim_shapes                                       |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                               | test_median_dim_values_ties                                                 |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                               | test_median_dim_values_strided_nonlast_reduction                            |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                               | test_median_dim_values_out_wrong_device                                     |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                               | test_median_dim_values_out_rejects_bad_index_dtype                          |      1 |      0 |       0 |        1 |
| tests/test_miopen_batch_norm_backward.py                      | test_miopen_batch_norm_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_mse_loss.py                                        | test_mse_loss                                                               |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                                           | test_cdist                                                                  |      1 |      0 |       0 |        1 |
| tests/test_native_channel_shuffle.py                          | test_native_channel_shuffle                                                 |      1 |      0 |       0 |        1 |
| tests/test_negative_.py                                       | test_negative_                                                              |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py                | test_nested_tensor_softmax_with_shape                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py                | test_nested_tensor_softmax_with_shape_full_length                           |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                         | test_digamma                                                                |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                         | test_digamma_byte                                                           |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                         | test_digamma_int_rejects_inplace                                            |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_forward.py                                | test_nll_loss_forward                                                       |      1 |      0 |       0 |        1 |
| tests/test_normed_cumsum.py                                   | test_normed_cumsum                                                          |      1 |      0 |       0 |        1 |
| tests/test_normed_cumsum.py                                   | test_normed_cumsum_output_is_normalized                                     |      1 |      0 |       0 |        1 |
| tests/test_or_tensor.py                                       | test_or_tensor                                                              |      1 |      0 |       0 |        1 |
| tests/test_pad_packed_sequence.py                             | test_pad_packed_sequence                                                    |      1 |      0 |       0 |        1 |
| tests/test_pad_packed_sequence.py                             | test_pad_packed_sequence_padding                                            |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                                   | test_pdist_forward                                                          |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                                   | test_pdist_forward_p1                                                       |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                                   | test_pdist_forward_pinf                                                     |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                                   | test_pdist_forward_general_p                                                |      1 |      0 |       0 |        1 |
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
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_expand                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |      0 |       0 |        1 |
| tests/test_prelu.py                                           | test_prelu                                                                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm                                                   |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_channels_last                                     |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_zero_output_scale                                 |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_bad_size                                          |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_bad_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_out                                               |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_out_mismatched_qparams                            |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_out_resizes                                       |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_out_storage_offset                                |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_out_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_out_wrong_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                            | test_quantized_batch_norm_out_wrong_device                                  |      1 |      0 |       0 |        1 |
| tests/test_rand_like.py                                       | test_rand_like                                                              |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                       | test_accuracy_logsumexp_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                       | test_logsumexp_backward_matches_aten_composite                              |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                       | test_accuracy_logsumexp_backward_large_and_neg_inf                          |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                       | test_accuracy_logsumexp_backward_non_contiguous                             |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                       | test_accuracy_logsumexp_backward_empty_reduction                            |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                       | test_logsumexp_backward_no_grad_input                                       |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                       | test_accuracy_logsumexp                                                     |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                       | test_logsumexp_backward_high_rank_and_duplicate_dims                        |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d.py                               | test_replication_pad1d                                                      |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d.py                               | test_replication_pad1d_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccosh_.py                                        | test_arccosh_                                                               |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign                                                               |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign_byte                                                          |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                     | test_logical_not                                                            |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                     | test_logical_not_                                                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_eval                                                  |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_eval                                          |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_train                                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train                                         |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_train_sampling                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train_sampling                                |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_generator                                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_generator                                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_eval_is_side_effect_free                              |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_eval_is_side_effect_free                      |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_aliasing                                              |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_aliasing                                      |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_output_strides                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_output_strides                                |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_invalid_args                                          |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_invalid_args                                  |      1 |      0 |       0 |        1 |
| tests/test_safe_softmax.py                                    | test_safe_softmax                                                           |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable.py | test_scaled_dot_product_fused_attention_overrideable                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_two_                                                    |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d.py                                | test_conv_depthwise2d                                                       |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg                                                                |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_                                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                              | test_bitwise_xor_tensor                                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                              | test_bitwise_xor_tensor_extremes                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                              | test_bitwise_xor_tensor_                                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                              | test_bitwise_xor_tensor__extremes                                           |      1 |      0 |       0 |        1 |
| tests/test_softplus.py                                        | test_softplus                                                               |      1 |      0 |       0 |        1 |
| tests/test_softplus.py                                        | test_softplus_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_gems_route                                                      |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_out_gems_route                                                  |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm                                                                 |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_int32_overflow                                                  |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_out_int32_overflow                                              |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_observes_mat2_inplace_updates                                   |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_observes_inference_mat2_inplace_updates                         |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_does_not_reuse_packed_mat2_for_distinct_alias                   |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_out_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_out_k_zero                                                      |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_invalid_inputs                                                  |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_mixed_input_devices                                             |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                          | test_int_mm_out_validation                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_airy_ai.py                                 | test_special_airy_ai                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_airy_ai.py                                 | test_special_airy_ai_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                  | test_special_chebyshev_polynomial_w                                         |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                  | test_special_chebyshev_polynomial_w_out_of_domain                           |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                  | test_special_chebyshev_polynomial_w_out                                     |      1 |      0 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc                                                       |      1 |      0 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_boundary_x_zero                                       |      1 |      0 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_boundary_a_one                                        |      1 |      0 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_boundary_large_x                                      |      1 |      0 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_tensor_tensor_broadcast                  |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_fast_degrees                             |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_special_x                                |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_promotion_and_nonfinite_degree           |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_large_degree_fast_exit_and_recurrence    |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_is_not_differentiable                    |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_n_scalar                                 |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_x_scalar                                 |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_scalar_noncontiguous_layouts             |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_scalar_float64_precision                 |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_out                                      |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_out_resize_and_noncontiguous             |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_n_scalar_out                             |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_x_scalar_out                             |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py                   | test_special_laguerre_polynomial_l_rejects_unsupported_compute_dtype        |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_i1.py                      | test_special_modified_bessel_i1                                             |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_i1.py                      | test_special_modified_bessel_i1_out                                         |      1 |      0 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py               | test_special_scaled_modified_bessel_k1                                      |      1 |      0 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py               | test_special_scaled_modified_bessel_k1_out                                  |      1 |      0 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py               | test_special_scaled_modified_bessel_k1_edge_cases                           |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                                 | test_special_xlog1py                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                                 | test_special_xlog1py_x_zero                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                                 | test_special_xlog1py_y_nan                                                  |      1 |      0 |       0 |        1 |
| tests/test_square.py                                          | test_square                                                                 |      1 |      0 |       0 |        1 |
| tests/test_square.py                                          | test_square_                                                                |      1 |      0 |       0 |        1 |
| tests/test_square.py                                          | test_square_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                             | test_sub_tensor_tensor                                                      |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                             | test_sub_tensor_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                             | test_sub_tensor_tensor_                                                     |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                             | test_sub_tensor_scalar_                                                     |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                             | test_sub_scalar_tensor                                                      |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                             | test_sub_scalar_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                             | test_sub_complex_complex                                                    |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                             | test_sub_complex_float_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                             | test_sub_complex_int_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_sub.py                                             | test_sub_complex_int_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_sym_size.py                                        | test_sym_size                                                               |      1 |      0 |       0 |        1 |
| tests/test_tanh.py                                            | test_tanh                                                                   |      1 |      0 |       0 |        1 |
| tests/test_tanh.py                                            | test_tanh_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_tanh.py                                            | test_tanh_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                   | test_thnn_fused_lstm_cell_backward_rejects_unsupported_dtype                |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                   | test_thnn_fused_lstm_cell_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                   | test_thnn_fused_lstm_cell_backward_optional_grads                           |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                   | test_thnn_fused_lstm_cell_backward_noncontiguous                            |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                   | test_thnn_fused_lstm_cell_backward_end_to_end                               |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                   | test_thnn_fused_lstm_cell_backward_reshaped_workspace                       |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                   | test_thnn_fused_lstm_cell_backward_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                   | test_thnn_fused_lstm_cell_backward_special_values                           |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py                   | test_thnn_fused_lstm_cell_backward_requires_no_grad                         |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                              | test_lt                                                                     |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                              | test_lt_scalar                                                              |      1 |      0 |       0 |        1 |
| tests/test_equal.py                                           | test_equal                                                                  |      1 |      0 |       0 |        1 |
| tests/test_equal.py                                           | test_equal_integer_precision                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                 | test_model_loaded_once_per_version                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                                 | test_proposer_cache_separates_outer_package_versions                        |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                                   | test_w4a8_g128_matches_reference                                            |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                                   | test_w4a8_g128_decode_is_repeatable                                         |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_no_tle_fallback                                                        |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_int64_index                                           |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                                   | test_rdna4_softmax_gate_engages                                             |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                                   | test_rdna4_softmax_gate_defers                                              |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                                   | test_rdna4_softmax_gate_limits_follow_element_width                         |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                                   | test_rdna4_softmax                                                          |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                                   | test_rdna4_softmax_out                                                      |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                                   | test_rdna4_softmax_half_to_float                                            |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                                   | test_rdna4_softmax_neg_inf                                                  |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                                   | test_rdna4_softmax_at_row_cap                                               |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                                   | test_rdna4_softmax_non_contiguous                                           |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_train_ascend                                          |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train_ascend                                  |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_output_strides_ascend                                 |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_output_strides_ascend                         |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train_stream_advances_ascend                  |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train_high_seed_ascend                        |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_eval_replay_consistent_ascend                 |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train_multi_device_ascend                     |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_without_non_tensor_args                               |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_non_tensor_args                                  |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multiple_outputs                                 |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_broadcasting                                     |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_broadcasting2                                    |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_predefined_out                                   |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_some_predefined_out1                             |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_some_predefined_out2                             |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_bool_input_and_output                            |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation                                  |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer                                        |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_different_stride_order                           |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_gsl                                                   |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_0d_task                                               |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_zero_sized_task_unary                                 |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_zero_sized_task_binary                                |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multithread                                      |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multiprocess                                     |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_tensor_tensor                                      |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_tensor_scalar                                      |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_broadcast                                          |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_mixed_real_complex                                 |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_tensor_tensor                                            |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_tensor_scalar                                            |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_broadcast                                                |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_real_inputs_bypass                                             |      0 |      1 |       0 |        1 |
| TOTAL                                                         |                                                                             |    353 |     27 |      23 |      403 |
|                                filepath                                |                                function                                | passed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_true_divide.py                                              | test_true_divide                                                       |      1 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_                                                      |      1 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_out                                                   |      1 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_scalar                                         |      1 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_scalar_                                        |      1 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_dispatch                                       |      1 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_inplace_dispatch                               |      1 |       0 |        1 |
| tests/test_unfold_backward.py                                          | test_unfold_backward                                                   |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                                   | test_unique_dim_consecutive_int                                        |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                                   | test_unique_dim_consecutive_float                                      |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                                   | test_unique_dim_consecutive_edge                                       |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                                   | test_unique_dim_consecutive_wide_rows                                  |      1 |       0 |        1 |
| tests/test_round.py                                                    | test_round                                                             |      1 |       0 |        1 |
| tests/test_round.py                                                    | test_round_                                                            |      1 |       0 |        1 |
| tests/test_round.py                                                    | test_round_out                                                         |      1 |       0 |        1 |
| tests/test_round.py                                                    | test_round_decimals                                                    |      1 |       0 |        1 |
| tests/test_round.py                                                    | test_round_half_to_even                                                |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa                                             |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_uint8_and_layout                            |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_transposed_input                            |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_out                                         |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_vec                                         |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_vec_requires_one_size                       |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d.py                                 | test_accuracy__upsample_nearest_exact1d                                |      1 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py                          | test_validate_sparse_csc_tensor_args                                   |      1 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py                          | test_validate_sparse_csc_tensor_args_invalid_indices                   |      1 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py                          | test_validate_sparse_csc_tensor_args_invalid_metadata                  |      1 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp                                                             |      1 |       0 |        1 |
| tests/test_weight_int8pack_mm.py                                       | test_weight_int8pack_mm                                                |      1 |       0 |        1 |
| tests/test_xlogy_.py                                                   | test_xlogy_                                                            |      1 |       0 |        1 |
| tests/test_xlogy_.py                                                   | test_xlogy_special_values_                                             |      1 |       0 |        1 |
| tests/test_xlogy_.py                                                   | test_xlogy_tensor_scalar_                                              |      1 |       0 |        1 |
| tests/test_matrix_power.py                                             | test_matrix_power                                                      |      1 |       0 |        1 |
| tests/test_matrix_power.py                                             | test_matrix_power_negative                                             |      1 |       0 |        1 |
| tests/test_matrix_power.py                                             | test_matrix_power_out                                                  |      1 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_tensor                                                 |      1 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_tensor_                                                |      1 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_scalar                                                 |      1 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_scalar_                                                |      1 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_scalar                                                        |      1 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_                                                           |      1 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_float_float_                                               |      1 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_float_tensor                                               |      1 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_tensor_float                                               |      1 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_honors_generator                                           |      1 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_tensor_tensor                                              |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_                                                      |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_fast                                                  |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_backward_                                             |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_inplace_version                                       |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_lower_tail                                            |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_no_repeated_blocks                                    |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_far_left_tail                                         |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_consecutive_calls_advance_generator                   |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_race_matches_categorical                              |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p                                                             |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_                                                            |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward                                                    |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_expanded_grad                                      |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_special_values                                     |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_matches_aten_rounding                              |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_via_torch_dispatch                                 |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_fused_kernel_count                                 |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim                                                           |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_int_dtype                                                 |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_intlist_overload                                          |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_identity                                                  |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_result_aliases_input                                      |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_non_contiguous_input                                      |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_empty_tensor                                              |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_autograd                                                  |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_out_of_range                                              |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_destination_out_of_range                                  |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_length_mismatch                                           |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_repeated_axis                                             |      1 |       0 |        1 |
| tests/test_movedim.py                                                  | test_movedim_0d_out_of_range                                           |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_tile.py                              | test_sparse_semi_structured_tile                                       |      1 |       0 |        1 |
| tests/test_zeros.py                                                    | test_zeros                                                             |      1 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py                                | test_batch_norm_backward_elemt                                         |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor                                                       |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar                                                       |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_out                                                   |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_out                                                   |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_                                                      |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_backward_                                                    |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_backward                                                     |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_value_gradient_mixed_dtype                            |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_double_backward                                       |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_sliced_view                                           |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_                                                             |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_sliced_view_tensor                                           |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_rounding                             |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_extreme_values                       |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams          |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams_disabled |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet                                                           |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_complex                                                   |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_near_singular_scaled                                      |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_scaled_identity                                           |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_singular                                                  |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_1x1                                                       |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_empty_matrix                                              |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_empty_batch                                               |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_multi_dim_batch                                           |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_non_contiguous                                            |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_nan_inf                                                   |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_large                                                     |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_large_1025                                                |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_invalid_inputs                                            |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_backward                                                  |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_batched_backward                                          |      1 |       0 |        1 |
| tests/test_slogdet.py                                                  | test_slogdet_identity                                                  |      1 |       0 |        1 |
| tests/test_fmod.py                                                     | test_fmod_tensor                                                       |      1 |       0 |        1 |
| tests/test_fmod.py                                                     | test_fmod_scalar                                                       |      1 |       0 |        1 |
| tests/test_fmod.py                                                     | test_fmod_tensor_inplace                                               |      1 |       0 |        1 |
| tests/test_fmod.py                                                     | test_fmod_scalar_inplace                                               |      1 |       0 |        1 |
| tests/test_fmod.py                                                     | test_fmod_scalar_byte                                                  |      1 |       0 |        1 |
| tests/test_fmod.py                                                     | test_fmod_scalar_inplace_byte                                          |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                                     | test_accuracy_view_as_complex_copy                                     |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                                     | test_accuracy_view_as_complex_copy_dtype_mapping                       |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                                     | test_accuracy_view_as_complex_copy_values                              |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                                     | test_accuracy_view_as_complex_copy_noncontiguous_batch                 |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                                     | test_accuracy_view_as_complex_copy_transposed                          |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                                     | test_accuracy_view_as_complex_copy_high_rank_noncontiguous             |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                                     | test_accuracy_view_as_complex_copy_expanded                            |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                                     | test_accuracy_view_as_complex_copy_storage_offset                      |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                                     | test_accuracy_view_as_complex_copy_independent_storage                 |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                                     | test_accuracy_view_as_complex_copy_empty                               |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                                     | test_accuracy_view_as_complex_copy_error_paths                         |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH                                                                |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH_non_contiguous                                                 |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH_complex                                                        |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH_write_through_view                                             |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH_1d_raises                                                      |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH_0d_warns_and_conjugates                                        |      1 |       0 |        1 |
| tests/test_vander.py                                                   | test_vander                                                            |      1 |       0 |        1 |
| tests/test_vander.py                                                   | test_vander_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_vander.py                                                   | test_vander_int                                                        |      1 |       0 |        1 |
| tests/test_vander.py                                                   | test_vander_int64_large                                                |      1 |       0 |        1 |
| tests/test_vander.py                                                   | test_vander_negative_values                                            |      1 |       0 |        1 |
| tests/test_vander.py                                                   | test_vander_fp64                                                       |      1 |       0 |        1 |
| tests/test_vander.py                                                   | test_vander_complex                                                    |      1 |       0 |        1 |
| tests/test_vander.py                                                   | test_vander_zero_n                                                     |      1 |       0 |        1 |
| tests/test_vander.py                                                   | test_vander_negative_n                                                 |      1 |       0 |        1 |
| tests/test_vander.py                                                   | test_vander_invalid_rank                                               |      1 |       0 |        1 |
| tests/test_vander.py                                                   | test_vander_output_dtype                                               |      1 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_real_dtypes                                               |      1 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_complex_dtypes                                            |      1 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_0d                                                        |      1 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_1d_matches_native_error                                   |      1 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_non_contiguous                                            |      1 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_mutation_through_view                                     |      1 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_conjugate_bit_input                                       |      1 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_dispatch_stability                                        |      1 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_matches_native_view_table                                 |      1 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_diagnostics_parity                                        |      1 |       0 |        1 |
| tests/test_arange_start.py                                             | test_arange                                                            |      1 |       0 |        1 |
| tests/test_arange_start.py                                             | test_arange_start_dtype_inference                                      |      1 |       0 |        1 |
| tests/test_arange_start.py                                             | test_arange_start_float_args_follow_default_dtype                      |      1 |       0 |        1 |
| tests/test_index_add.py                                                | test_index_add                                                         |      1 |       0 |        1 |
| tests/test_index_add.py                                                | test_index_add_contiguous_suffix                                       |      1 |       0 |        1 |
| tests/test_index_add.py                                                | test_index_add_                                                        |      1 |       0 |        1 |
| tests/test_index_add.py                                                | test_index_add_inplace_contiguous_suffix                               |      1 |       0 |        1 |
| tests/test_index_add.py                                                | test_index_add_invalid_index                                           |      1 |       0 |        1 |
| tests/test_index_add.py                                                | test_index_add_empty_index                                             |      1 |       0 |        1 |
| tests/test_index_add.py                                                | test_index_add_repeated_indices                                        |      1 |       0 |        1 |
| tests/test_index_add.py                                                | test_index_add_short_invalid_preserves_input                           |      1 |       0 |        1 |
| tests/test_index_add.py                                                | test_index_add_multiblock_bounds                                       |      1 |       0 |        1 |
| tests/test_norm.py                                                     | test_norm                                                              |      1 |       0 |        1 |
| tests/test_norm.py                                                     | test_norm_scalar                                                       |      1 |       0 |        1 |
| tests/test_norm.py                                                     | test_norm_scalaropt_dim                                                |      1 |       0 |        1 |
| tests/test_sum.py                                                      | test_sum                                                               |      1 |       0 |        1 |
| tests/test_sum.py                                                      | test_sum_dim                                                           |      1 |       0 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_out                                                       |      1 |       0 |        1 |
| tests/test_sum.py                                                      | test_sum_out                                                           |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_default                                                |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_default_empty                                          |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_default_uncoalesced                                    |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_dtype                                                  |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_dim                                                    |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_dim_all                                                |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_dim_dtype                                              |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_dim_out                                                |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_dim_negative                                           |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_dim_keeps_structural_zeros                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_hybrid_dense_dims                                      |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_uncoalesced_input                                      |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_zero_size_dims                                         |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_integer_promotion                                      |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_duplicate_dim_raises                                   |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_out_of_range_dim_raises                                |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_dense_input_raises                                     |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_csr_input_raises                                       |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_dim_out_dtype_mismatch_raises                          |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_dtype_accumulator_precision                            |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_complex                                                |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_dispatch_reaches_gems_impl                                        |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_dispatch_covers_every_overload                                    |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                               | test_sparse_sum_uncoalesced_matches_aten                               |      1 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fake_quant.py                          | test_accuracy_fused_moving_avg_obs_fake_quant                          |      1 |       0 |        1 |
| tests/test_sspaddmm.py                                                 | test_sspaddmm                                                          |      1 |       0 |        1 |
| tests/test_sspaddmm.py                                                 | test_sspaddmm_out                                                      |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator                                       |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_identity                              |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_out                                   |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_non_contiguous                        |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_fp64_precision                        |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_out_resizes                           |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_out_non_contiguous                    |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_out_rejects                           |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                                 | test_cudnn_rnn_flatten_weight                                          |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                                 | test_cudnn_rnn_flatten_weight_flatten_parameters                       |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                                 | test_cudnn_rnn_flatten_weight_out                                      |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                                 | test_cudnn_rnn_flatten_weight_other_dtypes                             |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                                 | test_cudnn_rnn_flatten_weight_errors                                   |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                                 | test_cudnn_rnn_flatten_weight_dispatch                                 |      1 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_coo                                                 |      1 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_matches_indices_formula                             |      1 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_unsupported_layouts_raise                           |      1 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_dispatch_stability                                  |      1 |       0 |        1 |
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
| tests/test_flash_attn_varlen_func.py                                   | test_flash_attn_varlen_func                                            |      1 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                                   | test_flash_attn_varlen_func_noncontiguous_kv_cache                     |      1 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                                   | test_flash_attn_varlen_func_swap_qg                                    |      1 |       0 |        1 |
| tests/test_fused_experts_impl.py                                       | test_dispatch_fused_moe_kernel_matches_ref                             |      1 |       0 |        1 |
| tests/test_fused_experts_impl.py                                       | test_fused_moe_vs_ref                                                  |      1 |       0 |        1 |
| tests/test_fused_experts_impl.py                                       | test_fused_moe_int8                                                    |      1 |       0 |        1 |
| tests/test_fused_experts_impl.py                                       | test_fused_moe_int8_w8a16                                              |      1 |       0 |        1 |
| tests/test_fused_experts_impl.py                                       | test_fused_moe_int4_w4a16                                              |      1 |       0 |        1 |
| tests/test_fused_experts_impl.py                                       | test_fused_moe_inplace                                                 |      1 |       0 |        1 |
| tests/test_fused_experts_impl.py                                       | test_fused_moe_apply_router_weight_on_input                            |      1 |       0 |        1 |
| tests/test_index.py                                                    | test_index                                                             |      1 |       0 |        1 |
| tests/test_index.py                                                    | test_index_nonleading_adjacent_tensor_indices                          |      1 |       0 |        1 |
| tests/test_index.py                                                    | test_index_with_none_basic_indexing                                    |      1 |       0 |        1 |
| tests/test_index.py                                                    | test_index_with_none_and_tensor                                        |      1 |       0 |        1 |
| tests/test_index.py                                                    | test_index_boolean_mask                                                |      1 |       0 |        1 |
| tests/test_index.py                                                    | test_index_empty_tensor                                                |      1 |       0 |        1 |
| tests/test_index.py                                                    | test_index_1d_special_case                                             |      1 |       0 |        1 |
| tests/test_index.py                                                    | test_index_error_empty_indices                                         |      1 |       0 |        1 |
| tests/test_index.py                                                    | test_index_error_too_many_indices                                      |      1 |       0 |        1 |
| tests/test_index.py                                                    | test_index_int32_offset_overflow                                       |      1 |       0 |        1 |
| tests/test_index.py                                                    | test_index_large_strided_int32_offset                                  |      1 |       0 |        1 |
| tests/test_istft.py                                                    | test_istft_roundtrip                                                   |      1 |       0 |        1 |
| tests/test_istft.py                                                    | test_istft_1d_signal                                                   |      1 |       0 |        1 |
| tests/test_istft.py                                                    | test_istft_variants                                                    |      1 |       0 |        1 |
| tests/test_istft.py                                                    | test_istft_center_false                                                |      1 |       0 |        1 |
| tests/test_istft.py                                                    | test_istft_errors                                                      |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_accuracy_masked_select_backward                                   |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_accuracy_masked_select_backward_kernel_boundaries                 |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_accuracy_masked_select_backward_mask_extremes                     |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_accuracy_masked_select_backward_extended_dtypes                   |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_accuracy_masked_select_backward_broadcast                         |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_accuracy_masked_select_backward_preserves_layout                  |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_masked_select_backward_broadcast_metadata                         |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_masked_select_backward_broadcast_nonzero_storage_offset           |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_masked_select_backward_incompatible_broadcast                     |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_accuracy_masked_select_backward_noncontiguous_inputs              |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_masked_select_backward_errors                                     |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_masked_select_backward_large_integer_values                       |      1 |       0 |        1 |
| tests/test_masked_select_backward.py                                   | test_masked_select_backward_conjugated_grad                            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_formula_matches_aten_cpu          |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_strided_grad_output               |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_odd_class_count                   |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_hinge_uses_input_dtype            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward                                   |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_target_patterns                   |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_noncontiguous                     |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_class_count                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_extra_reduction_values            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_special_values                    |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_empty_batch                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_scalar_grad_output                |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_half_dtypes                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_invalid_target_dtype              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_invalid_is_target_dtype           |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_invalid_target_shape              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                          | test_multilabel_margin_loss_backward_invalid_reduction                 |      1 |       0 |        1 |
| tests/test_ormqr.py                                                    | test_ormqr                                                             |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                                      | test_reshape_from_tensor                                               |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                                      | test_reshape_from_tensor_lazy_bits                                     |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                                      | test_reshape_from_tensor_gradient                                      |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                                      | test_reshape_from_tensor_invalid_shape                                 |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                                      | test_reshape_from_tensor_tiled_copy                                    |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                                    | test_slow_conv_transpose3d                                             |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                                    | test_slow_conv_transpose3d_bias                                        |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                                    | test_slow_conv_transpose3d_strided_bias                                |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                                    | test_slow_conv_transpose3d_output_padding_dilation                     |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                                    | test_slow_conv_transpose3d_scalar_stride                               |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_dispatch                                    |      0 |       1 |        1 |
| tests/test_zeros.py                                                    | test_zero_inplace_boundaries_exact                                     |      0 |       1 |        1 |
| tests/test_zeros.py                                                    | test_zero_overwrites_special_values_exact                              |      0 |       1 |        1 |
| tests/test_zeros.py                                                    | test_zero_noncontiguous_storage_exact                                  |      0 |       1 |        1 |
| tests/test_zeros.py                                                    | test_zero_repeated_calls_exact                                         |      0 |       1 |        1 |
| tests/test_zeros.py                                                    | test_zeros_factory_poisoned_allocation_exact                           |      0 |       1 |        1 |
| tests/test_zeros.py                                                    | test_zero_launch_core_dim_limit                                        |      0 |       1 |        1 |
| tests/test_zeros.py                                                    | test_zero_real_large_input_exact                                       |      0 |       1 |        1 |
| tests/test_zeros.py                                                    | test_zero_capped_grid_covers_all_tiles_exact                           |      0 |       1 |        1 |
| tests/test_zeros.py                                                    | test_zeros_factory_capped_grid_exact                                   |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8                                                       |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_prequantized                                 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_large_k_scales                               |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_skinny_epilogue                              |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_dense_reuse                                  |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_graph_updates                                         |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_empty                                                 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_output_dtype                                          |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_independent_and_invalid_out                           |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_broadcast                                    |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_invalid_inputs_and_scales                             |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_scalar_shapes                                         |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_scaled_mm_interface                          |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_default_dtype                                |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_invalid_epilogue                             |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_strided_epilogue                             |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_hopper_external_scales                                |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_hopper_torch_interface                                |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_hopper_torch_rowwise                                  |      0 |       1 |        1 |
| tests/test_index_add.py                                                | test_index_add_graph_replay                                            |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_full_reduction_fp16_partial_overflow                      |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_large_ascend_reduction_tile                                   |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_ascend_grid_stride                                            |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_launch_grid_limit                                             |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_empty_output_does_not_launch                              |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_real_core_dim_limit                                       |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_forced_grid_stride                                        |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_grid_stride_noncontiguous_dtype                           |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_broadcast_gradient_core_dim                               |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_full_reduction_forced_grid_stride                             |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_dim_empty_review                                              |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_empty_review                                                  |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_out_noncontiguous_review                                      |      0 |       1 |        1 |
| tests/test_sum.py                                                      | test_sum_partial_precision_review                                      |      0 |       1 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                                 | test_cudnn_rnn_flatten_weight_non_current_device                       |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_hygon_alignment                            |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_legacy_ascend_empty_table_invalid          |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_legacy_ascend_sparse_zero_dim_prefix       |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_iluvatar_max                               |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_iluvatar_masked_indices                    |      0 |       1 |        1 |
| tests/test_fused_experts_impl.py                                       | test_fused_moe_vs_vllm                                                 |      0 |       1 |        1 |
| tests/test_fused_experts_impl.py                                       | test_accuracy_fused_moe_fp8                                            |      0 |       1 |        1 |
| tests/test_fused_experts_impl.py                                       | test_fused_moe_fp8_blockwise                                           |      0 |       1 |        1 |
| tests/test_reshape_from_tensor.py                                      | test_reshape_from_tensor_multi_device                                  |      0 |       1 |        1 |
| TOTAL                                                                  |                                                                        |    299 |      54 |      353 |
