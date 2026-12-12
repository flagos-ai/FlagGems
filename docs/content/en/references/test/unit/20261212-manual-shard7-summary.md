|                         filepath                          |                                 function                                 | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_prune_keywords.py                     | tests/ppu/test_gemm_prune_keywords.py                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_cli_requires_config_and_variant                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_cli_rejects_unsafe_variant                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_cli_rejects_negative_progress_interval                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_status_and_disabled_progress_have_explicit_output_contract          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_rejects_same_platform_with_different_architectures         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_exports_platform_identity_and_retained_architecture        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_routed_training_separates_model_dtype_groups                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_routed_training_excludes_unsupported_rows                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_routed_training_does_not_export_empty_or_failed_collection          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_collection_rows_are_flattened_to_streaming_training_jsonl           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_mul_collection_rows_reuse_derived_variant_inputs                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_collection_failure_uses_workload_not_model_input_dimensions         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_collection_failure_reports_missing_workload_dimensions              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_generic_config_timing_serialization_uses_triton_quantile_order      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_generic_config_progress_interval_handles_environment_values         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_worker_log_forwarding_buffers_partial_lines                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_worker_environment_contains_device_and_database_overrides           |      0 |      0 |       1 |        1 |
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
| tests/core/test_ref_as_candidate_benchmark.py             | test_reference_is_timed_on_both_sides                                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_missing_reference_is_an_error                                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_custom_execution_must_explicitly_support_contract                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_candidate_timer_cannot_be_omitted                                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_timer_must_actually_invoke_reference                                |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss.py                                   | test__ctc_loss_accuracy                                                  |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss.py                                   | test__ctc_loss_blank_and_zero_infinity                                   |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss.py                                   | test__ctc_loss_tensor_overload                                           |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss.py                                   | test__ctc_loss_out                                                       |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss.py                                   | test__ctc_loss_out_resize                                                |      1 |      0 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py        | test_native_batch_norm_legit_no_training                                 |      1 |      0 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py        | test_native_batch_norm_legit_no_training_backward                        |      1 |      0 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py        | test_native_batch_norm_legit_no_training_backward_noncontiguous          |      1 |      0 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py        | test_native_batch_norm_legit_no_training_backward_input_only             |      1 |      0 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py        | test_native_batch_norm_legit_no_training_backward_saved_stats_dtype      |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_int_conversion                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_int_default_dtype                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_special_values                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_int_special_values                              |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_backward                                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_empty_input                                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_uncoalesced_input                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_out                                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_invalid_dim                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_scalar_input                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_unsupported_dtype                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_invalid_dtype_param                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_half_to_float                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_dense_input                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test_sparse_log_softmax_dispatch                                         |      1 |      0 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py      | test_thnn_differentiable_gru_cell_backward                               |      1 |      0 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py      | test_thnn_differentiable_gru_cell_backward_noncontiguous                 |      1 |      0 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py      | test_thnn_differentiable_gru_cell_backward_empty                         |      1 |      0 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py      | test_thnn_differentiable_gru_cell_backward_invalid_shape                 |      1 |      0 |       0 |        1 |
| tests/test_acos_.py                                       | test_acos_                                                               |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                         | test_adaptive_max_pool2d                                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                         | test_adaptive_max_pool2d_nan_and_tie_indices                             |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                      | test_accuracy_addbmm                                                     |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                      | test_addbmm_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                      | test_addbmm_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                      | test_addbmm_backward_single_input                                        |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                      | test_addbmm_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                      | test_addbmm_backward_fused_kernel_count                                  |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv                                                               |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy                                                          |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy_out_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy_out_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py   | test_amp_foreach_non_finite_check_and_unscale_                           |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py   | test_amp_foreach_non_finite_check_and_unscale__inf                       |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py   | test_amp_foreach_non_finite_check_and_unscale__nan                       |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py   | test_amp_foreach_non_finite_check_and_unscale__mutation_contract         |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py   | test_amp_foreach_non_finite_check_and_unscale__empty_list                |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange                                                              |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange_start_dtype_inference                                        |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange_start_float_args_follow_default_dtype                        |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                     | test_arctan                                                              |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                     | test_arctan_                                                             |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter                                                  |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_preserves_storage_geometry                       |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_noncontiguous_self                               |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_backward_registered_dispatch                     |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_backward_selective_gradients                     |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_backward_noncontiguous_grad                      |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_backward_single_kernel                           |      1 |      0 |       0 |        1 |
| tests/test_atan_backward.py                               | test_atan_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_atan_backward.py                               | test_backward_real_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_atan_backward.py                               | test_backward_uses_gems_compute                                          |      1 |      0 |       0 |        1 |
| tests/test_atan_backward.py                               | test_backward_cached_launch_stream_and_fresh_values                      |      1 |      0 |       0 |        1 |
| tests/test_atan_backward.py                               | test_backward_keeps_first_order_contract                                 |      1 |      0 |       0 |        1 |
| tests/test_atleast_3d.py                                  | test_atleast_3d                                                          |      1 |      0 |       0 |        1 |
| tests/test_atleast_3d.py                                  | test_atleast_3d_nan_inf                                                  |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_baddbmm_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_backward_real_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_backward_uses_gems_compute                                          |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_cached_numeric_backward_uses_new_gradients                          |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_matrix_backward_full_benchmark_sizes                                |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_matrix_backward_saved_tensor_hooks_restore_strides                  |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_matrix_backward_single_matrix_requires_grad                         |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_baddbmm_backward_bias_layout_cache                                  |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_numeric_backward_cached_launch_uses_forward_stream                  |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_backward_matches_cpu_fp64_with_tf32                                 |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_scalar_bias_reduction_keeps_opmath_partials                         |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_backward.py                            | test_scalar_bias_nonfinite_scale_masks_padding                           |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_impl_index.py                       | test__batch_norm_impl_index                                              |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli_                                                          |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli_various_p                                                 |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli                                                           |      1 |      0 |       0 |        1 |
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
| tests/test_native_batch_norm_backward.py                  | test_dispatch_and_compute                                                |      0 |      1 |       0 |        1 |
| TOTAL                                                     |                                                                          |    539 |      1 |      42 |      582 |
|                     filepath                     |                                function                                | passed | skipped | SUBTOTAL |
| ------------------------------------------------ | ---------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_nonzero.py                            | test_nonzero                                                           |      1 |       0 |        1 |
| tests/test_normed_cumsum.py                      | test_normed_cumsum                                                     |      1 |       0 |        1 |
| tests/test_normed_cumsum.py                      | test_normed_cumsum_output_is_normalized                                |      1 |       0 |        1 |
| tests/test_ones_like.py                          | test_ones_like                                                         |      1 |       0 |        1 |
| tests/test_ones_like.py                          | test_ones_like_empty                                                   |      1 |       0 |        1 |
| tests/test_pad.py                                | test_pad                                                               |      1 |       0 |        1 |
| tests/test_patch_util.py                         | test_vllm_extension_legacy_and_stable_abi_fallback                     |      1 |       0 |        1 |
| tests/test_pixel_shuffle.py                      | test_pixel_shuffle                                                     |      1 |       0 |        1 |
| tests/test_polygamma.py                          | test_polygamma                                                         |      1 |       0 |        1 |
| tests/test_polygamma.py                          | test_polygamma_wide_domain                                             |      1 |       0 |        1 |
| tests/test_polygamma.py                          | test_polygamma_out                                                     |      1 |       0 |        1 |
| tests/test_polygamma.py                          | test_polygamma_                                                        |      1 |       0 |        1 |
| tests/test_prod_backward.py                      | test_backward                                                          |      1 |       0 |        1 |
| tests/test_prod_backward.py                      | test_dispatch_and_compute                                              |      1 |       0 |        1 |
| tests/test_prod_backward.py                      | test_saved_hooks_and_fresh_data                                        |      1 |       0 |        1 |
| tests/test_prod_backward.py                      | test_nondefault_stream                                                 |      1 |       0 |        1 |
| tests/test_prod_backward.py                      | test_product_single_zero_against_float64_derivative                    |      1 |       0 |        1 |
| tests/test_prod_backward.py                      | test_split_product_with_and_without_zeros                              |      1 |       0 |        1 |
| tests/test_prod_backward.py                      | test_product_zeros_and_nonfinite_values                                |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                     | test_accuracy_quantized_lstm                                           |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                     | test_accuracy_quantized_lstm_bidirectional                             |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                     | test_accuracy_quantized_lstm_no_bias                                   |      1 |       0 |        1 |
| tests/test_randint_like.py                       | test_randint_like                                                      |      1 |       0 |        1 |
| tests/test_reciprocal.py                         | test_reciprocal_dispatch_and_autograd                                  |      1 |       0 |        1 |
| tests/test_reciprocal.py                         | test_reciprocal                                                        |      1 |       0 |        1 |
| tests/test_reciprocal.py                         | test_reciprocal_                                                       |      1 |       0 |        1 |
| tests/test_reciprocal.py                         | test_reciprocal_backward                                               |      1 |       0 |        1 |
| tests/test_reciprocal.py                         | test_reciprocal_backward_functional                                    |      1 |       0 |        1 |
| tests/test_reciprocal.py                         | test_reciprocal_backward_noncontiguous                                 |      1 |       0 |        1 |
| tests/test_reciprocal.py                         | test_reciprocal_backward_single_kernel                                 |      1 |       0 |        1 |
| tests/test_relu.py                               | test_relu                                                              |      1 |       0 |        1 |
| tests/test_relu.py                               | test_relu_                                                             |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                  | test_repeat_interleave_self_int                                        |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                  | test_repeat_interleave_self_int_non_contiguous                         |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                  | test_repeat_interleave_tensor                                          |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                  | test_repeat_interleave_self_tensor                                     |      1 |       0 |        1 |
| tests/test_reshape_as.py                         | test_reshape_as                                                        |      1 |       0 |        1 |
| tests/test_reshape_as.py                         | test_reshape_as_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_reshape_as.py                         | test_reshape_as_view_strided                                           |      1 |       0 |        1 |
| tests/test_reshape_as.py                         | test_reshape_as_materialized_copy                                      |      1 |       0 |        1 |
| tests/test_reshape_as.py                         | test_reshape_as_special                                                |      1 |       0 |        1 |
| tests/test_reshape_as.py                         | test_reshape_as_backward                                               |      1 |       0 |        1 |
| tests/test_reshape_as.py                         | test_reshape_as_other_has_no_gradient                                  |      1 |       0 |        1 |
| tests/test_reshape_as.py                         | test_reshape_as_complex_copy                                           |      1 |       0 |        1 |
| tests/test_reshape_as.py                         | test_reshape_as_dispatch                                               |      1 |       0 |        1 |
| tests/test_reshape_as.py                         | test_reshape_as_tile_kernel                                            |      1 |       0 |        1 |
| tests/test_reshape_as.py                         | test_reshape_as_tile_plan_rejects_inexpressible                        |      1 |       0 |        1 |
| tests/test_resolve_neg.py                        | test_accuracy_resolve_neg                                              |      1 |       0 |        1 |
| tests/test_roll.py                               | test_roll_single_dim                                                   |      1 |       0 |        1 |
| tests/test_roll.py                               | test_roll_multi_dims                                                   |      1 |       0 |        1 |
| tests/test_roll.py                               | test_roll_flatten                                                      |      1 |       0 |        1 |
| tests/test_roll.py                               | test_roll_with_non_dense_input                                         |      1 |       0 |        1 |
| tests/test_roll.py                               | test_roll_backward                                                     |      1 |       0 |        1 |
| tests/test_roll.py                               | test_roll_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_roll.py                               | test_roll_backward_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_roll.py                               | test_roll_backward_single_kernel                                       |      1 |       0 |        1 |
| tests/test_rrelu_.py                             | test_rrelu_                                                            |      1 |       0 |        1 |
| tests/test_rrelu_.py                             | test_rrelu__custom_bounds                                              |      1 |       0 |        1 |
| tests/test_rrelu_.py                             | test_rrelu__inplace                                                    |      1 |       0 |        1 |
| tests/test_rrelu_.py                             | test_rrelu__training                                                   |      1 |       0 |        1 |
| tests/test_rrelu_.py                             | test_rrelu__non_contiguous                                             |      1 |       0 |        1 |
| tests/test_rwkv_ka_fusion.py                     | test_accuracy_rwkv_kafusion                                            |      1 |       0 |        1 |
| tests/test_scaled_dot_product_cudnn_attention.py | test_scaled_dot_product_cudnn_attention                                |      1 |       0 |        1 |
| tests/test_scaled_dot_product_cudnn_attention.py | test_scaled_dot_product_cudnn_attention_with_attn_bias                 |      1 |       0 |        1 |
| tests/test_scatter.py                            | test_scatter_src                                                       |      1 |       0 |        1 |
| tests/test_scatter.py                            | test_scatter_add_                                                      |      1 |       0 |        1 |
| tests/test_scatter.py                            | test_scatter_add_2d_noncontiguous                                      |      1 |       0 |        1 |
| tests/test_scatter.py                            | test_scatter_add                                                       |      1 |       0 |        1 |
| tests/test_scatter.py                            | test_scatter_add_2d                                                    |      1 |       0 |        1 |
| tests/test_scatter.py                            | test_scatter_src_                                                      |      1 |       0 |        1 |
| tests/test_selu.py                               | test_selu                                                              |      1 |       0 |        1 |
| tests/test_selu.py                               | test_selu_                                                             |      1 |       0 |        1 |
| tests/test_signbit.py                            | test_signbit                                                           |      1 |       0 |        1 |
| tests/test_signbit.py                            | test_signbit_out                                                       |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_basic                                                  |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_default_args                                           |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_negative_start_end                                     |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_step                                                   |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_edge_cases                                             |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_negative_dim                                           |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_int_dtype                                              |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_all_dtypes                                             |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_float8_bitwise                                         |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_complex                                                |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_lazy_conj_neg                                          |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_non_contiguous_input                                   |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_invalid_args                                           |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_out                                                    |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_out_vs_aten_all_dtypes                                 |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_out_mismatched_size                                    |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_out_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_out_dtype_mismatch                                     |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_out_device_mismatch                                    |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_out_overlapping                                        |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_out_internal_overlap                                   |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_out_non_contiguous_input                               |      1 |       0 |        1 |
| tests/test_slice_copy.py                         | test_slice_copy_int64_index                                            |      1 |       0 |        1 |
| tests/test_slow_conv_transpose2d.py              | test_slow_conv_transpose2d                                             |      1 |       0 |        1 |
| tests/test_slow_conv_transpose2d.py              | test_slow_conv_transpose2d_out_variant                                 |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_wide_inner_row                                            |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax                                                           |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_out                                                       |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_backward_out                                              |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_backward                                                  |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward                                             |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_matches_native_autograd                     |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_broadcast                                   |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_needs_input_grad                            |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_zero_scalars                                |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_dispatch                                    |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_single_kernel_attribution                   |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_empty_pattern                               |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_inference_unchanged                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py    | test_sparse_compressed_tensor_unsafe                                   |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py    | test_sparse_compressed_tensor_unsafe_dtype                             |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py    | test_sparse_compressed_tensor_unsafe_requires_layout                   |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py    | test_sparse_compressed_tensor_unsafe_skips_index_validation            |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                  | test_sparse_csr_tensor_explicit_size                                   |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                  | test_sparse_csr_tensor_infer_size                                      |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                  | test_sparse_csr_tensor_infer_size_trailing_empty_columns               |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                  | test_sparse_csr_tensor_aliases_values                                  |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                  | test_sparse_csr_tensor_rejects_dtype_mismatch                          |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                  | test_sparse_csr_tensor_autograd_flows_into_values                      |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                  | test_sparse_csr_tensor_infer_size_scans_past_the_grid_cap              |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                  | test_sparse_csr_tensor_infer_size_falls_back_on_unreducible_inputs     |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py           | test_sparse_resize_and_clear_nonempty                                  |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py           | test_sparse_resize_and_clear_empty                                     |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py           | test_sparse_resize_and_clear_hybrid_input                              |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py           | test_sparse_resize_and_clear_uncoalesced_input                         |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py           | test_sparse_resize_and_clear_keeps_old_buffers_intact                  |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py           | test_sparse_resize_and_clear_size_mismatch_raises                      |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py           | test_sparse_resize_and_clear_non_coo_rejected                          |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py           | test_sparse_resize_and_clear_leaf_requires_grad_rejected               |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_single_diagonal                                           |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_multiple_diagonals                                        |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_various_offsets                                           |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_non_square                                                |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_empty                                                     |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_layouts                                                   |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_1d_scalar_promotion                                       |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_offsets_dtype                                             |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_duplicate_offsets                                         |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_v.py     | test_special_chebyshev_polynomial_v                                    |      1 |       0 |        1 |
| tests/test_special_expm1.py                      | test_accuracy_special_expm1                                            |      1 |       0 |        1 |
| tests/test_special_i1e.py                        | test_special_i1e                                                       |      1 |       0 |        1 |
| tests/test_special_i1e.py                        | test_special_i1e_out                                                   |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py         | test_special_modified_bessel_i0                                        |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py         | test_special_modified_bessel_i0_out                                    |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py  | test_special_scaled_modified_bessel_k0                                 |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py  | test_special_scaled_modified_bessel_k0_out                             |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py  | test_special_scaled_modified_bessel_k0_strided                         |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py  | test_special_scaled_modified_bessel_k0_special_values                  |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py  | test_special_scaled_modified_bessel_k0_edge_values                     |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py  | test_special_scaled_modified_bessel_k0_empty                           |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py  | test_special_scaled_modified_bessel_k0_rejects_unsupported_dtype       |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py  | test_special_scaled_modified_bessel_k0_rejects_non_float_out_buffer    |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py  | test_special_scaled_modified_bessel_k0_rejects_positional_out          |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py  | test_special_scaled_modified_bessel_k0_rejects_non_tensor_input        |      1 |       0 |        1 |
| tests/test_special_spherical_bessel_j0.py        | test_special_spherical_bessel_j0                                       |      1 |       0 |        1 |
| tests/test_sqrt.py                               | test_sqrt                                                              |      1 |       0 |        1 |
| tests/test_sqrt.py                               | test_sqrt_                                                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                     | test_standard_gamma                                                    |      1 |       0 |        1 |
| tests/test_standard_gamma.py                     | test_standard_gamma_statistics                                         |      1 |       0 |        1 |
| tests/test_standard_gamma.py                     | test_standard_gamma_randomness                                         |      1 |       0 |        1 |
| tests/test_standard_gamma.py                     | test_standard_gamma_tiny_alpha                                         |      1 |       0 |        1 |
| tests/test_standard_gamma.py                     | test_standard_gamma_generator_reproducible                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                     | test_standard_gamma_rejects_non_floating                               |      1 |       0 |        1 |
| tests/test_standard_gamma.py                     | test_standard_gamma_rejects_float64                                    |      1 |       0 |        1 |
| tests/test_standard_gamma.py                     | test_standard_gamma_generator_advances_state                           |      1 |       0 |        1 |
| tests/test_sum_to_size.py                        | test_sum_to_size                                                       |      1 |       0 |        1 |
| tests/test_sum_to_size.py                        | test_sum_to_size_extreme                                               |      1 |       0 |        1 |
| tests/test_t_copy.py                             | test_accuracy_t_copy                                                   |      1 |       0 |        1 |
| tests/test_t_copy.py                             | test_accuracy_t_copy_out                                               |      1 |       0 |        1 |
| tests/test_threshold.py                          | test_threshold                                                         |      1 |       0 |        1 |
| tests/test_threshold.py                          | test_threshold_backward                                                |      1 |       0 |        1 |
| tests/test_trace.py                              | test_trace                                                             |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve                                                  |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_ignored_entries                                  |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_singular_and_near_singular                       |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_empty                                            |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_out                                              |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_out_nonempty_resize                              |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_out_empty                                        |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_out_aliases_inputs                               |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_invalid_shapes                                   |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_out_invalid_shapes                               |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_rejected_dtype                                   |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_out_rejected_dtype                               |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_mismatched_inputs                                |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_out_invalid_outputs                              |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_out_rejects_expanded_output                      |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_out_rejects_autograd                             |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_autograd_broadcast                               |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_scipy_reference                                  |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_wide_rhs                                         |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_large_ignored_entries                            |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_out_large_ignored_entries                        |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_float64_precision                                |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_finite_inverse_overflow                          |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_chunked_previous_rows                            |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_panel_wide_rhs                                   |      1 |       0 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_float64_offdiagonal_precision                    |      1 |       0 |        1 |
| tests/test_trunc_divide.py                       | test_trunc_div                                                         |      1 |       0 |        1 |
| tests/test_trunc_divide.py                       | test_trunc_divide_                                                     |      1 |       0 |        1 |
| tests/test_trunc_divide.py                       | test_trunc_divide_scalar_scalar                                        |      1 |       0 |        1 |
| tests/test_trunc_divide.py                       | test_trunc_divide_tensor_int                                           |      1 |       0 |        1 |
| tests/test_trunc_divide.py                       | test_trunc_divide_tensor_scalar_int                                    |      1 |       0 |        1 |
| tests/test_trunc_divide.py                       | test_trunc_div_scalar_tensor_int                                       |      1 |       0 |        1 |
| tests/test_unique.py                             | test_unique2                                                           |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate.py | test_unsafe_masked_index_put_accumulate                                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward                                      |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_grad_input                           |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_edges                                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_grad_input_resize                    |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_grad_input_errors                    |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_invalid                              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_scale_contract                       |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_deterministic                        |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_clamped_scale_cpu_reference          |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_grad_input_channels_last             |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_channels_last_cache_reuse            |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_grad_input_channels_last_cache_reuse |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_fp64_opmath                          |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_nonfinite_cpu_reference              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_extreme_positive_scales              |      1 |       0 |        1 |
| tests/test_upsample_nearest3d.py                 | test_upsample_nearest3d                                                |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d.py               | test_upsample_trilinear3d                                              |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py    | test_validate_sparse_csr_tensor_args                                   |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py    | test_validate_sparse_csr_tensor_args_invalid_indices                   |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py    | test_validate_sparse_csr_tensor_args_invalid_metadata                  |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py    | test_validate_sparse_csr_tensor_args_dispatch                          |      1 |       0 |        1 |
| tests/test_vector_norm.py                        | test_accuracy_vectornorm                                               |      1 |       0 |        1 |
| tests/test_weight_int8pack_mm.py                 | test_weight_int8pack_mm                                                |      1 |       0 |        1 |
| tests/test_xlogy_.py                             | test_xlogy_                                                            |      1 |       0 |        1 |
| tests/test_xlogy_.py                             | test_xlogy_special_values_                                             |      1 |       0 |        1 |
| tests/test_xlogy_.py                             | test_xlogy_tensor_scalar_                                              |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_required_tle_covers_every_primitive_the_ops_call                  |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_required_tle_keywords_exist_in_this_build                         |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_missing_keywords_reports_only_absent_names                        |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_missing_keywords_accepts_var_keyword                              |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_missing_keywords_unreadable_signature_defers                      |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_missing_keywords_unwraps_triton_builtins                          |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_probe_honours_the_environment_opt_out                             |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_env_disabled_spellings                                            |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_env_not_disabled_by_other_values                                  |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_probe_reports_a_reason_when_unavailable                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_compile_error_is_recognised_by_module_and_name                    |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_unrelated_errors_are_not_compile_errors                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_compile_error_recognised_through_a_subclass                       |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_raised_inside_triton_distinguishes_the_deepest_frame              |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_raised_inside_triton_ignores_unrelated_exception_types            |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_call_degrades_on_compile_error_and_memoizes                       |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_call_propagates_a_real_bug                                        |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_strict_mode_raises_instead_of_degrading                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_call_passes_arguments_through_and_returns_the_fast_result         |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_tile_helpers_agree_with_each_other                                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_tile_rows_is_a_power_of_two_within_bounds                         |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_tile_rows_never_returns_zero_for_an_overwide_row                  |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_tile_rows_shrinks_as_live_tiles_grow                              |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_next_pow2_matches_triton_above_zero                               |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_next_pow2_documented_difference_at_zero                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_has_no_duplicates                                                 |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_has_no_duplicates_on_an_empty_index                               |      0 |       1 |        1 |
| tests/test_triangular_solve.py                   | test_triangular_solve_rejected_float64                                 |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_unsupported_fp64                     |      0 |       1 |        1 |
| TOTAL                                            |                                                                        |    237 |      29 |      266 |
