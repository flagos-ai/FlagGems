|                         filepath                          |                                 function                                 | passed | skipped | SUBTOTAL |
| --------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/ppu/test_gemm_prune_keywords.py                     | tests/ppu/test_gemm_prune_keywords.py                                    |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_cli_requires_config_and_variant                            |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_cli_rejects_unsafe_variant                                 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_cli_rejects_negative_progress_interval                     |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_status_and_disabled_progress_have_explicit_output_contract          |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_rejects_same_platform_with_different_architectures         |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_exports_platform_identity_and_retained_architecture        |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_routed_training_separates_model_dtype_groups                        |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_routed_training_excludes_unsupported_rows                           |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_routed_training_does_not_export_empty_or_failed_collection          |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_collection_rows_are_flattened_to_streaming_training_jsonl           |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_mul_collection_rows_reuse_derived_variant_inputs                    |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_collection_failure_uses_workload_not_model_input_dimensions         |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_collection_failure_reports_missing_workload_dimensions              |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_generic_config_timing_serialization_uses_triton_quantile_order      |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_generic_config_progress_interval_handles_environment_values         |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_worker_log_forwarding_buffers_partial_lines                         |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_worker_environment_contains_device_and_database_overrides           |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8                                                        |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_channel_graph                                          |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_channel_layouts                                        |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_large_stride                                           |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_dispatch_graph                                         |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_empty_channel                                          |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_mthreads_bmm_large_batch_routes_to_flattened_fma                    |      0 |       1 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                    | test_cudnn_rnn_flatten_weight_non_current_device                         |      0 |       1 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv__fp8                                                         |      0 |       1 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_fp8_range                                                    |      0 |       1 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv__fp8_range                                                   |      0 |       1 |        1 |
| tests/test_flash_attention.py                             | test_hygon_fp32_flash_attention_forward                                  |      0 |       1 |        1 |
| tests/test_flash_attention.py                             | test_hygon_fp32_flash_attention_negative_logit_sentinel                  |      0 |       1 |        1 |
| tests/test_flash_attention.py                             | test_flash_attention_foward_nonsquare_qk                                 |      0 |       1 |        1 |
| tests/test_flash_attention.py                             | test_ascend_varlen_forward_backward_padded_heads                         |      0 |       1 |        1 |
| tests/test_flash_attention.py                             | test_ascend_dense_forward_backward                                       |      0 |       1 |        1 |
| tests/test_fp8_einsum.py                                  | test_accuracy_fp8_einsum                                                 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_ascend_config                                                  |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_tile_boundaries                                                |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_finite_edge_accuracy                                           |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_layout_and_storage                                             |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_public_api_accuracy                                            |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_forward_backward_against_autograd                              |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_more_than_65535_tiles                                          |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                         | test_hardshrink_backward                                                 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                         | test_hardshrink_backward_special_values                                  |      0 |       1 |        1 |
| tests/test_igammac.py                                     | test_igammac_composed_baseline_matches_torch                             |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_small_boundaries                                   |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_integer_dtype_raises                               |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_complex_dtype_raises                               |      0 |       1 |        1 |
| tests/test_max.py                                         | test_max_all_neg_inf                                                     |      0 |       1 |        1 |
| tests/test_max.py                                         | test_max_int                                                             |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py                | test_index_put_large_paged_stride_and_graph                              |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py                | test_index_put_transposed_and_accumulate                                 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                  | test_nan_to_num_hygon_special_values                                     |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                  | test_nan_to_num_hygon_storage_offset                                     |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                  | test_nan_to_num_hygon_fallback                                           |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                  | test_nan_to_num_hygon_scalar_delegates                                   |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                  | test_nan_to_num_hygon_metadata_delegates                                 |      0 |       1 |        1 |
| tests/test_negative_.py                                   | test_negative__fp8                                                       |      0 |       1 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_reference_is_timed_on_both_sides                                    |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_missing_reference_is_an_error                                       |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_custom_execution_must_explicitly_support_contract                   |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_candidate_timer_cannot_be_omitted                                   |      1 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_timer_must_actually_invoke_reference                                |      1 |       0 |        1 |
| tests/test__ctc_loss.py                                   | test__ctc_loss_accuracy                                                  |      1 |       0 |        1 |
| tests/test__ctc_loss.py                                   | test__ctc_loss_blank_and_zero_infinity                                   |      1 |       0 |        1 |
| tests/test__ctc_loss.py                                   | test__ctc_loss_tensor_overload                                           |      1 |       0 |        1 |
| tests/test__ctc_loss.py                                   | test__ctc_loss_out                                                       |      1 |       0 |        1 |
| tests/test__ctc_loss.py                                   | test__ctc_loss_out_resize                                                |      1 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py        | test_native_batch_norm_legit_no_training                                 |      1 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py        | test_native_batch_norm_legit_no_training_backward                        |      1 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py        | test_native_batch_norm_legit_no_training_backward_noncontiguous          |      1 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py        | test_native_batch_norm_legit_no_training_backward_input_only             |      1 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py        | test_native_batch_norm_legit_no_training_backward_saved_stats_dtype      |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax                                                 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_int_conversion                                  |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_int_default_dtype                               |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_special_values                                  |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_int_special_values                              |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_backward                                        |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_empty_input                                     |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_uncoalesced_input                               |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_out                                             |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_invalid_dim                             |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_scalar_input                            |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_unsupported_dtype                       |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_invalid_dtype_param                     |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_half_to_float                           |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_rejects_dense_input                             |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test_sparse_log_softmax_dispatch                                         |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                         | test__sparse_log_softmax_backward_support_diff                           |      1 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py      | test_thnn_differentiable_gru_cell_backward                               |      1 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py      | test_thnn_differentiable_gru_cell_backward_noncontiguous                 |      1 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py      | test_thnn_differentiable_gru_cell_backward_empty                         |      1 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py      | test_thnn_differentiable_gru_cell_backward_invalid_shape                 |      1 |       0 |        1 |
| tests/test_acos_.py                                       | test_acos_                                                               |      1 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                         | test_adaptive_max_pool2d                                                 |      1 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                         | test_adaptive_max_pool2d_nan_and_tie_indices                             |      1 |       0 |        1 |
| tests/test_addbmm.py                                      | test_accuracy_addbmm                                                     |      1 |       0 |        1 |
| tests/test_addbmm.py                                      | test_addbmm_backward                                                     |      1 |       0 |        1 |
| tests/test_addbmm.py                                      | test_addbmm_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_addbmm.py                                      | test_addbmm_backward_single_input                                        |      1 |       0 |        1 |
| tests/test_addbmm.py                                      | test_addbmm_backward_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_addbmm.py                                      | test_addbmm_backward_fused_kernel_count                                  |      1 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv                                                               |      1 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv_out                                                           |      1 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy                                                          |      1 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy_out                                                      |      1 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy_out_non_contiguous                                       |      1 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy_out_empty                                                |      1 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy_low_precision                                            |      1 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py   | test_amp_foreach_non_finite_check_and_unscale_                           |      1 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py   | test_amp_foreach_non_finite_check_and_unscale__inf                       |      1 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py   | test_amp_foreach_non_finite_check_and_unscale__nan                       |      1 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py   | test_amp_foreach_non_finite_check_and_unscale__mutation_contract         |      1 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py   | test_amp_foreach_non_finite_check_and_unscale__empty_list                |      1 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange                                                              |      1 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange_start_dtype_inference                                        |      1 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange_start_float_args_follow_default_dtype                        |      1 |       0 |        1 |
| tests/test_arctan_.py                                     | test_arctan                                                              |      1 |       0 |        1 |
| tests/test_arctan_.py                                     | test_arctan_                                                             |      1 |       0 |        1 |
| tests/test_arctan_.py                                     | test_arctan_byte_promote                                                 |      1 |       0 |        1 |
| tests/test_arctan_.py                                     | test_arctan__integer_rejects                                             |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter                                                  |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_preserves_storage_geometry                       |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_noncontiguous_self                               |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_backward                                         |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_backward_registered_dispatch                     |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_backward_selective_gradients                     |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_backward_noncontiguous_grad                      |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                          | test_as_strided_scatter_backward_single_kernel                           |      1 |       0 |        1 |
| tests/test_atan_backward.py                               | test_atan_backward                                                       |      1 |       0 |        1 |
| tests/test_atan_backward.py                               | test_backward_real_dispatch                                              |      1 |       0 |        1 |
| tests/test_atan_backward.py                               | test_backward_uses_gems_compute                                          |      1 |       0 |        1 |
| tests/test_atan_backward.py                               | test_backward_cached_launch_stream_and_fresh_values                      |      1 |       0 |        1 |
| tests/test_atan_backward.py                               | test_backward_keeps_first_order_contract                                 |      1 |       0 |        1 |
| tests/test_avg_pool1d.py                                  | test_avg_pool1d                                                          |      1 |       0 |        1 |
| tests/test_avg_pool1d.py                                  | test_avg_pool1d_default_stride                                           |      1 |       0 |        1 |
| tests/test_batch_norm.py                                  | test_native_batch_norm                                                   |      1 |       0 |        1 |
| tests/test_batch_norm.py                                  | test_batch_norm                                                          |      1 |       0 |        1 |
| tests/test_batch_norm.py                                  | test_batch_norm_backward                                                 |      1 |       0 |        1 |
| tests/test_batch_norm.py                                  | test_native_batch_norm_no_running_stats                                  |      1 |       0 |        1 |
| tests/test_batch_norm.py                                  | test_native_batch_norm_mismatched_running_stats                          |      1 |       0 |        1 |
| tests/test_batch_norm_no_update.py                        | test_batch_norm_no_update                                                |      1 |       0 |        1 |
| tests/test_bilinear.py                                    | test_bilinear                                                            |      1 |       0 |        1 |
| tests/test_bitwise_and_scalar_tensor.py                   | test_bitwise_and_scalar_tensor                                           |      1 |       0 |        1 |
| tests/test_bitwise_right_shift.py                         | test_bitwise_right_shift                                                 |      1 |       0 |        1 |
| tests/test_bitwise_right_shift.py                         | test_bitwise_right_shift_                                                |      1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm                                                                 |      1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_out                                                             |      1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_dimensions                                                |      1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_out_empty_dimensions                                            |      1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_dimensions_reject_mismatch                                |      1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_inner_dimension                                           |      1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_out_preserves_selected_storage                                  |      1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_rejects_out_of_incompatible_dtype                               |      1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_launch_grid_above_z_limit                                       |      1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_preserves_backend_keyword_arguments                             |      1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_expanded_output                                           |      1 |       0 |        1 |
| tests/test_cast_Double.py                                 | test_cast_Double                                                         |      1 |       0 |        1 |
| tests/test_cast_Double.py                                 | test_cast_Double_strided                                                 |      1 |       0 |        1 |
| tests/test_cast_Double.py                                 | test_cast_Double_special_values                                          |      1 |       0 |        1 |
| tests/test_cast_Double.py                                 | test_cast_Double_integer_limits                                          |      1 |       0 |        1 |
| tests/test_cast_Double.py                                 | test_cast_Double_autograd                                                |      1 |       0 |        1 |
| tests/test_cast_Double.py                                 | test_cast_Double_complex                                                 |      1 |       0 |        1 |
| tests/test_cast_Double.py                                 | test_cast_Double_negative_view                                           |      1 |       0 |        1 |
| tests/test_cast_Double.py                                 | test_cast_Double_cpu                                                     |      1 |       0 |        1 |
| tests/test_cast_Double.py                                 | test_cast_Double_sparse                                                  |      1 |       0 |        1 |
| tests/test_cauchy.py                                      | test_cauchy_accuracy                                                     |      1 |       0 |        1 |
| tests/test_cauchy.py                                      | test_cauchy_out_accuracy                                                 |      1 |       0 |        1 |
| tests/test_cauchy.py                                      | test_cauchy_reproducibility                                              |      1 |       0 |        1 |
| tests/test_cauchy.py                                      | test_cauchy_large_tensors                                                |      1 |       0 |        1 |
| tests/test_celu.py                                        | test_celu                                                                |      1 |       0 |        1 |
| tests/test_celu.py                                        | test_celu_                                                               |      1 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper                                               |      1 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_layouts                                       |      1 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_batch_strides                                 |      1 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_empty                                         |      1 |       0 |        1 |
| tests/test_clamp_min.py                                   | test_clamp_min                                                           |      1 |       0 |        1 |
| tests/test_clamp_min.py                                   | test_clamp_min_                                                          |      1 |       0 |        1 |
| tests/test_col2im.py                                      | test_col2im                                                              |      1 |       0 |        1 |
| tests/test_col2im.py                                      | test_col2im_backward                                                     |      1 |       0 |        1 |
| tests/test_col2im.py                                      | test_col2im_backward_large_rows                                          |      1 |       0 |        1 |
| tests/test_col2im.py                                      | test_col2im_backward_expanded_grad                                       |      1 |       0 |        1 |
| tests/test_concatenate.py                                 | test_concatenate                                                         |      1 |       0 |        1 |
| tests/test_concatenate.py                                 | test_concatenate_empty_tensor                                            |      1 |       0 |        1 |
| tests/test_conv1d.py                                      | test_conv1d                                                              |      1 |       0 |        1 |
| tests/test_conv1d.py                                      | test_conv1d_padding                                                      |      1 |       0 |        1 |
| tests/test_conv1d.py                                      | test_conv1d_dilation                                                     |      1 |       0 |        1 |
| tests/test_conv_transpose1d.py                            | test_conv_transpose1d                                                    |      1 |       0 |        1 |
| tests/test_conv_transpose1d.py                            | test_conv_transpose1d_bias                                               |      1 |       0 |        1 |
| tests/test_conv_transpose1d.py                            | test_conv_transpose1d_groups                                             |      1 |       0 |        1 |
| tests/test_convolution_backward_overrideable.py           | test_convolution_backward_overrideable                                   |      1 |       0 |        1 |
| tests/test_convolution_backward_overrideable.py           | test_convolution_backward_overrideable_out                               |      1 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign                                                            |      1 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_out                                                        |      1 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_byte                                                       |      1 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_value_ranges                                               |      1 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_out_value_ranges                                           |      1 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign__value_ranges                                              |      1 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_params                                                     |      1 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_out_params                                                 |      1 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign__params                                                    |      1 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_broadcast                                                  |      1 |       0 |        1 |
| tests/test_cosine_similarity.py                           | test_cosine_similarity_accuracy                                          |      1 |       0 |        1 |
| tests/test_cosine_similarity.py                           | test_cosine_similarity_broadcast                                         |      1 |       0 |        1 |
| tests/test_cosine_similarity.py                           | test_cosine_similarity_eps_clamp                                         |      1 |       0 |        1 |
| tests/test_cosine_similarity.py                           | test_cosine_similarity_fp64                                              |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_core_matrix                                                |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_edge_cases                                                 |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_unbatched                                                  |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_registered_intlist_forward                                 |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_registered_intlist_backward                                |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_registered_tensor_backward                                 |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_forward_no_grad_path                                       |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_full_length_no_grad_reduce_fast_path                       |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_no_grad_large_concatenated_variable_lengths_regression     |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_no_grad_padded_noncontiguous_blank_zero_infinity_none      |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_invalid_small_shape_inputs_raise                           |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_invalid_log_probs_rank_raises                              |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_invalid_padded_target_width_raises                         |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_invalid_target_rank_raises                                 |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_length_stats_cache_observes_inplace_mutation               |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_invalid_concatenated_target_raises                         |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_invalid_reduction_raises                                   |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_invalid_blank_raises                                       |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_int_log_probs_raises                                       |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_float_lengths_raise                                        |      1 |       0 |        1 |
| tests/test_ctc_loss.py                                    | test_ctc_loss_float_targets_match_pytorch                                |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                  | test_cudnn_convolution_add_relu_reference                                |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                  | test_cudnn_convolution_add_relu                                          |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                  | test_cudnn_convolution_add_relu_alpha_types                              |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                  | test_cudnn_convolution_add_relu_bias_shape                               |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                  | test_cudnn_convolution_add_relu_special_values                           |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                  | test_cudnn_convolution_add_relu_empty                                    |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                  | test_cudnn_convolution_add_relu_invalid_ndim                             |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                  | test_cudnn_convolution_add_relu_out                                      |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                    | test_cudnn_rnn_flatten_weight                                            |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                    | test_cudnn_rnn_flatten_weight_flatten_parameters                         |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                    | test_cudnn_rnn_flatten_weight_out                                        |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                    | test_cudnn_rnn_flatten_weight_other_dtypes                               |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                    | test_cudnn_rnn_flatten_weight_errors                                     |      1 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                    | test_cudnn_rnn_flatten_weight_dispatch                                   |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                             | test_cumsum_backward                                                     |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                             | test_cumsum_backward_autograd_chain                                      |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                             | test_cumsum_backward_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                             | test_cumsum_backward_middle_and_negative_dim                             |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                             | test_cumsum_backward_empty                                               |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                             | test_cumsum_backward_scalar_input                                        |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                             | test_cumsum_backward_use_gems_entry                                      |      1 |       0 |        1 |
| tests/test_device_name_resolution.py                      | test_keeps_declared_name_when_backend_is_available                       |      1 |       0 |        1 |
| tests/test_device_name_resolution.py                      | test_uses_registered_privateuse1_name                                    |      1 |       0 |        1 |
| tests/test_device_name_resolution.py                      | test_env_override_wins                                                   |      1 |       0 |        1 |
| tests/test_device_name_resolution.py                      | test_falls_back_to_declared_name_without_privateuse1                     |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                            | test_diagonal_scatter                                                    |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                            | test_diagonal_scatter_offset                                             |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                            | test_diagonal_scatter_negative_offset                                    |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                            | test_diagonal_scatter_non_last_dims                                      |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                            | test_diagonal_scatter_large_offset                                       |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                            | test_diagonal_scatter_non_square                                         |      1 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_coo                                                   |      1 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_matches_indices_formula                               |      1 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_unsupported_layouts_raise                             |      1 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_dispatch_stability                                    |      1 |       0 |        1 |
| tests/test_dot_backward.py                                | test_dot_backward                                                        |      1 |       0 |        1 |
| tests/test_dot_backward.py                                | test_dot_backward_functional                                             |      1 |       0 |        1 |
| tests/test_dot_backward.py                                | test_dot_backward_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_dot_backward.py                                | test_dot_backward_use_gems_entry                                         |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_portable_abi                             |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_preserves_nibble_bytes_and_segment_order |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_noncontiguous_inputs                     |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_zero_out_features                        |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_rejects_invalid_contract                 |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_rejects_device_mismatch                  |      1 |       0 |        1 |
| tests/test_embedding_bag_dense_backward.py                | test_embedding_bag_dense_backward                                        |      1 |       0 |        1 |
| tests/test_embedding_bag_dense_backward.py                | test_embedding_bag_dense_backward_with_weights                           |      1 |       0 |        1 |
| tests/test_embedding_bag_dense_backward.py                | test_embedding_bag_dense_backward_mode_sum                               |      1 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized                                              |      1 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_memory_format                                |      1 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_device_default_cpu                           |      1 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_out_matches_reference                        |      1 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_requires_quantized_dtype                     |      1 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_rejects_string_memory_format                 |      1 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_registered_in_full_config                    |      1 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv                                                              |      1 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_                                                             |      1 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_low_precision                                                |      1 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_range                                                        |      1 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_int_promotion_range                                          |      1 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_special_values                                               |      1 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv__range                                                       |      1 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_boundary_values                                              |      1 |       0 |        1 |
| tests/test_eye.py                                         | test_eye                                                                 |      1 |       0 |        1 |
| tests/test_eye.py                                         | test_eye_m                                                               |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine                            |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_tensor_qparams             |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_half_to_even               |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_noncontiguous              |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_empty                      |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_fake_quantize_per_tensor_affine_invalid_qparams                     |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                               | test_fft_ifftshift                                                       |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                               | test_fft_ifftshift_int_dim                                               |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                               | test_fft_ifftshift_empty                                                 |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                               | test_fft_ifftshift_scalar                                                |      1 |       0 |        1 |
| tests/test_flash_attention.py                             | test__flash_attention_forward                                            |      1 |       0 |        1 |
| tests/test_flash_attention.py                             | test_sparse_attention                                                    |      1 |       0 |        1 |
| tests/test_flash_attention.py                             | test_flash_attention_forward_gqa_alibi_softcap                           |      1 |       0 |        1 |
| tests/test_flash_attention.py                             | test_flash_attention_foward_splitkv                                      |      1 |       0 |        1 |
| tests/test_flash_attention.py                             | test_flash_attention_foward_swa                                          |      1 |       0 |        1 |
| tests/test_flash_attention.py                             | test_flash_fwd_dropout                                                   |      1 |       0 |        1 |
| tests/test_flash_attention.py                             | test_splitkv_combine_output_layout                                       |      1 |       0 |        1 |
| tests/test_flash_attention.py                             | test_splitkv_combine_graph_replay                                        |      1 |       0 |        1 |
| tests/test_flash_attention.py                             | test_splitkv_mha_output_layout                                           |      1 |       0 |        1 |
| tests/test_float_power_.py                                | test_float_power_                                                        |      1 |       0 |        1 |
| tests/test_float_power_.py                                | test_float_power_scalar                                                  |      1 |       0 |        1 |
| tests/test_fmod_backward.py                               | test_fmod_tensor_backward                                                |      1 |       0 |        1 |
| tests/test_fmod_backward.py                               | test_fmod_single_input_gradient                                          |      1 |       0 |        1 |
| tests/test_fmod_backward.py                               | test_fmod_backward_grad_fn                                               |      1 |       0 |        1 |
| tests/test_fmod_backward.py                               | test_fmod_scalar_backward                                                |      1 |       0 |        1 |
| tests/test_full.py                                        | test_full                                                                |      1 |       0 |        1 |
| tests/test_full.py                                        | test_full_float64_preserves_scalar_bits                                  |      1 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_q_path                                                              |      1 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_kv_path                                                             |      1 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_combined                                                            |      1 |       0 |        1 |
| tests/test_gather.py                                      | test_gather                                                              |      1 |       0 |        1 |
| tests/test_gather.py                                      | test_gather_strided_index                                                |      1 |       0 |        1 |
| tests/test_gather.py                                      | test_gather_backward                                                     |      1 |       0 |        1 |
| tests/test_gelu.py                                        | test_gelu                                                                |      1 |       0 |        1 |
| tests/test_gelu.py                                        | test_gelu_backward                                                       |      1 |       0 |        1 |
| tests/test_gelu.py                                        | test_gelu_                                                               |      1 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_array                                                      |      1 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_scalarint                                                  |      1 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_scalararray                                                |      1 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_scalarrayint                                               |      1 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_tensorarray                                                |      1 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_tensorarrayint_promotion                                   |      1 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_output_order_and_negative_dim                              |      1 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_int_promotion                                              |      1 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_quadratic_exactness                                        |      1 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_error_paths                                                |      1 |       0 |        1 |
| tests/test_grid_sampler_3d.py                             | test_grid_sampler_3d                                                     |      1 |       0 |        1 |
| tests/test_grid_sampler_3d.py                             | test_grid_sampler_3d_varied_output_sizes                                 |      1 |       0 |        1 |
| tests/test_grid_sampler_3d.py                             | test_grid_sampler_3d_explicit_autograd_rejection                         |      1 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell                                                   |      1 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_non_contiguous                                    |      1 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_zero_sized                                        |      1 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_invalid_input                                     |      1 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_complex_rejected                                  |      1 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_autograd_graph                                    |      1 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_keyword_arguments                                 |      1 |       0 |        1 |
| tests/test_hardshrink_backward.py                         | test_hardshrink_backward_grad_input                                      |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type                           |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_dense_family              |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_sparse_family             |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_opaque                    |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_cross_family              |      1 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bin_ct                                           |      1 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bin_ct_with_range                                |      1 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bin_ct_with_weight                               |      1 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bin_ct_with_density                              |      1 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bins_tensor                                      |      1 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bins_tensor_nonuniform                           |      1 |       0 |        1 |
| tests/test_hypot.py                                       | test_hypot                                                               |      1 |       0 |        1 |
| tests/test_hypot.py                                       | test_hypot_out                                                           |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac                                                             |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_out                                                         |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_boundary_x_zero                                             |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_boundary_a_one                                              |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_boundary_large_x                                            |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_extreme_asym                                                |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_extreme_asym_large                                          |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_inf_nan                                                     |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_extreme_ratios                                              |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_large_a_small_x                                             |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_series_cf_boundary                                          |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_asym_threshold                                              |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_large_a_moderate_x                                          |      1 |       0 |        1 |
| tests/test_igammac.py                                     | test_igammac_log_uniform                                                 |      1 |       0 |        1 |
| tests/test_index_copy.py                                  | test_index_copy_backward                                                 |      1 |       0 |        1 |
| tests/test_index_select_backward.py                       | test_index_select_backward                                               |      1 |       0 |        1 |
| tests/test_index_select_backward.py                       | test_index_select_backward_1d                                            |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr                                                            |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_result_is_independent_of_input_storage                     |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_out                                                        |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_out_resizes_buffer                                         |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_out_writes_through_strided_buffer                          |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_reads_layout                                               |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_per_channel_quantization                                   |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_extreme_qparams                                            |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_storage_boundaries                                         |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_quantized_special_values                                   |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_degenerate_shape                                           |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_out_degenerate_shape                                       |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_rejects_non_quantized_dtype                                |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_rejects_non_tensor_argument                                |      1 |       0 |        1 |
| tests/test_int_repr.py                                    | test_int_repr_out_rejects_mismatched_dtype                               |      1 |       0 |        1 |
| tests/test_is_same_size.py                                | test_is_same_size                                                        |      1 |       0 |        1 |
| tests/test_is_same_size.py                                | test_is_same_size_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_is_same_size.py                                | test_is_same_size_scalar_tensor                                          |      1 |       0 |        1 |
| tests/test_is_same_size.py                                | test_is_same_size_needs_no_device_work                                   |      1 |       0 |        1 |
| tests/test_is_same_size.py                                | test_explicit_is_same_size_fullgraph                                     |      1 |       0 |        1 |
| tests/test_is_same_size.py                                | test_is_same_size_nested_scopes                                          |      1 |       0 |        1 |
| tests/test_is_same_size.py                                | test_is_same_size_preserves_existing_handler                             |      1 |       0 |        1 |
| tests/test_isreal.py                                      | test_isreal                                                              |      1 |       0 |        1 |
| tests/test_isreal.py                                      | test_isreal_special_values                                               |      1 |       0 |        1 |
| tests/test_isreal.py                                      | test_isreal_non_contiguous                                               |      1 |       0 |        1 |
| tests/test_isreal.py                                      | test_isreal_empty                                                        |      1 |       0 |        1 |
| tests/test_isreal.py                                      | test_isreal_conj_bit                                                     |      1 |       0 |        1 |
| tests/test_kthvalue.py                                    | test_kthvalue                                                            |      1 |       0 |        1 |
| tests/test_kthvalue.py                                    | test_kthvalue_default_dim                                                |      1 |       0 |        1 |
| tests/test_kthvalue.py                                    | test_kthvalue_invalid_dim                                                |      1 |       0 |        1 |
| tests/test_kthvalue.py                                    | test_kthvalue_empty_tensor                                               |      1 |       0 |        1 |
| tests/test_kthvalue.py                                    | test_kthvalue_backward                                                   |      1 |       0 |        1 |
| tests/test_le_.py                                         | test_le_                                                                 |      1 |       0 |        1 |
| tests/test_le_.py                                         | test_le_scalar_                                                          |      1 |       0 |        1 |
| tests/test_lgamma.py                                      | test_lgamma                                                              |      1 |       0 |        1 |
| tests/test_lgamma.py                                      | test_lgamma_                                                             |      1 |       0 |        1 |
| tests/test_lgamma.py                                      | test_lgamma_backward                                                     |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                 | test_linalg_cholesky_ex_backward                                         |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                 | test_linalg_cholesky_ex_backward_single_element                          |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                 | test_linalg_cholesky_ex_backward_noncontiguous                           |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                 | test_linalg_cholesky_ex_backward_uses_autograd_function                  |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                 | test_linalg_cholesky_ex_backward_requires_grad_mode                      |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                 | test_linalg_cholesky_ex_backward_empty                                   |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh                                                     |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_empty                                               |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_identity                                            |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_degenerate_eigenvalues                              |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_ascending_order                                     |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_trace_is_preserved                                  |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_reads_requested_triangle                            |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_default_uplo_is_lower                               |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_batch_independence                                  |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_invalid_shape                                       |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_invalid_uplo                                        |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_rejects_complex                                     |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_fp64_preserved                                      |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_autograd_input_is_detached                          |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_out                                                 |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_out_resize                                          |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                             | test_linalg_eigvalsh_out_rejects_mismatched_dtype                        |      1 |       0 |        1 |
| tests/test_linalg_ldl_solve.py                            | test_linalg_ldl_solve                                                    |      1 |       0 |        1 |
| tests/test_linalg_ldl_solve.py                            | test_linalg_ldl_solve_batched                                            |      1 |       0 |        1 |
| tests/test_linalg_lu_solve.py                             | test_linalg_lu_solve                                                     |      1 |       0 |        1 |
| tests/test_linalg_lu_solve.py                             | test_linalg_lu_solve_batched                                             |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                         | test_linalg_matrix_sqrth                                                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                         | test_linalg_matrix_sqrth_noncontiguous_and_lower_triangle                |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                         | test_linalg_matrix_sqrth_invalid_input                                   |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                         | test_linalg_matrix_sqrth_out                                             |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                         | test_linalg_matrix_sqrth_out_resize                                      |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                          | test_linalg_qr_backward                                                  |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                          | test_linalg_qr_backward_partial                                          |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                          | test_linalg_qr_backward_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                          | test_linalg_qr_backward_loss                                             |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                          | test_linalg_qr_backward_mode_r_raises                                    |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                          | test_linalg_qr_backward_complete_tall_raises                             |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                          | test_linalg_qr_backward_out_has_no_graph                                 |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_ind2                                               |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_ind1                                               |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_non_spd                                            |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_zero_diagonal_pivot                                |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_blocked_path                                       |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_ind3                                               |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_ind1_higher_dim                                    |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_singular                                           |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_out                                                |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_non_positive_ind                                   |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_invalid_input                                      |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_non_spd_blocked_path                               |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_blocked_path_singular                              |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_input_not_mutated                                  |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_out_overwrites_and_non_contiguous                  |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_permutation_4x4                                    |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_degenerate_leading_block                           |      1 |       0 |        1 |
| tests/test_log10.py                                       | test_log10                                                               |      1 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_                                                              |      1 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_out                                                           |      1 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_special_values                                                |      1 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_empty                                                         |      1 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_noncontiguous                                                 |      1 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_int_promotes_to_float                                         |      1 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_backward                                                      |      1 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_backward_expanded_grad                                        |      1 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_backward_special_values                                       |      1 |       0 |        1 |
| tests/test_log_sigmoid.py                                 | test_log_sigmoid                                                         |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_positive_definite                                            |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_batch                                                        |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_fp64_large_batch_4x4                                         |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_fp64_large_batch_4x4_nonfinite                               |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_fp64_large_batch_4x4_stable_lu                               |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_fp64_large_batch_4x4_pathological                            |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_negative_and_singular                                        |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_tiny_nonzero_pivots                                          |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_noncontiguous_and_exported_api                               |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_empty                                                        |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_rejects_complex                                              |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_rejects_autograd                                             |      1 |       0 |        1 |
| tests/test_logdet.py                                      | test_logdet_errors                                                       |      1 |       0 |        1 |
| tests/test_logspace.py                                    | test_logspace                                                            |      1 |       0 |        1 |
| tests/test_lu_solve.py                                    | test_lu_solve                                                            |      1 |       0 |        1 |
| tests/test_lu_solve.py                                    | test_lu_solve_batch                                                      |      1 |       0 |        1 |
| tests/test_lu_solve.py                                    | test_lu_solve_broadcast                                                  |      1 |       0 |        1 |
| tests/test_lu_solve.py                                    | test_lu_solve_out                                                        |      1 |       0 |        1 |
| tests/test_lu_solve.py                                    | test_lu_solve_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_lu_solve.py                                    | test_lu_solve_out_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_lu_solve.py                                    | test_lu_solve_dtype_mismatch                                             |      1 |       0 |        1 |
| tests/test_lu_solve.py                                    | test_lu_solve_pivots_dtype                                               |      1 |       0 |        1 |
| tests/test_margin_ranking_loss.py                         | test_margin_ranking_loss                                                 |      1 |       0 |        1 |
| tests/test_margin_ranking_loss.py                         | test_margin_ranking_loss_backward                                        |      1 |       0 |        1 |
| tests/test_masked_softmax_backward.py                     | test_masked_softmax_backward                                             |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max                                                                 |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max_propagates_nan                                                  |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max_uncontiguous                                                    |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max_dim                                                             |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max_dim_big_shape                                                   |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_full_reduction                                         |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_full_reduction_ties                                    |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_dim                                                    |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_dim_ties                                               |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_dim_nan                                                |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_full_reduction_nan                                     |      1 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_autograd_dispatch                                      |      1 |       0 |        1 |
| tests/test_max_unpool3d.py                                | test_max_unpool3d                                                        |      1 |       0 |        1 |
| tests/test_max_unpool3d.py                                | test_max_unpool3d_backward                                               |      1 |       0 |        1 |
| tests/test_mixed_dtypes_linear.py                         | test_mixed_dtypes_linear                                                 |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis                                                            |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_int_dtype                                                  |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_intlist_overload                                           |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_identity                                                   |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_result_aliases_input                                       |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_non_contiguous_input                                       |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_empty_tensor                                               |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_autograd                                                   |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_out_of_range                                               |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_destination_out_of_range                                   |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_length_mismatch                                            |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_repeated_axis                                              |      1 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_0d_out_of_range                                            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_formula_matches_aten_cpu            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_strided_grad_output                 |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_odd_class_count                     |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_hinge_uses_input_dtype              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward                                     |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_target_patterns                     |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_noncontiguous                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_class_count                         |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_extra_reduction_values              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_special_values                      |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_empty_batch                         |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_scalar_grad_output                  |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_half_dtypes                         |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_invalid_target_dtype                |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_invalid_is_target_dtype             |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_invalid_target_shape                |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_invalid_reduction                   |      1 |       0 |        1 |
| tests/test_nan_to_num.py                                  | test_nan_to_num                                                          |      1 |       0 |        1 |
| tests/test_narrow_copy.py                                 | test_narrow_copy                                                         |      1 |       0 |        1 |
| tests/test_narrow_copy.py                                 | test_narrow_copy_negative_start                                          |      1 |       0 |        1 |
| tests/test_narrow_copy.py                                 | test_narrow_copy_full_slice                                              |      1 |       0 |        1 |
| tests/test_narrow_copy.py                                 | test_narrow_copy_1d                                                      |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                 | test_native_multi_head_attention                                         |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                 | test_native_multi_head_attention_self_attention                          |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                 | test_native_multi_head_attention_no_weights                              |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                 | test_native_multi_head_attention_no_average                              |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                 | test_native_multi_head_attention_src_mask                                |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                 | test_native_multi_head_attention_key_padding_mask                        |      1 |       0 |        1 |
| tests/test_native_multi_head_attention.py                 | test_native_multi_head_attention_generic_mask                            |      1 |       0 |        1 |
| tests/test_negative_.py                                   | test_negative_                                                           |      1 |       0 |        1 |
| tests/test_negative_.py                                   | test_negative__low_precision                                             |      1 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py        | test_nested_tensor_from_mask_left_aligned                                |      1 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py        | test_nested_tensor_from_mask_left_aligned_edge                           |      1 |       0 |        1 |
| TOTAL                                                     |                                                                          |    515 |      58 |      573 |
|                                filepath                                |                                 function                                 | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/test_nested_view_from_buffer_copy.py                             | test_nested_view_from_buffer_copy                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                             | test_nested_view_from_buffer_copy_oversized_tail                         |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_                                                          |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_zero_boundary                                             |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_nan                                                       |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_inf                                                       |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_finfo_extremes                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_y                                                  |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_x                                                  |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_nan_y                                              |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_inf_y                                              |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_rejects_expanding_self_                                   |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution                                          |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_kernel_size                              |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_padding_stride                           |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_default_stride                           |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_bias                                     |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_out                                      |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_noncontiguous                            |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_backward                                 |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_special_values                           |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_unsupported_dtype                        |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_invalid_input_shape                      |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_invalid_weight_shape                     |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_negative_padding                         |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_negative_stride                          |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_non_tensor_weight                        |      1 |      0 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                               | test_nnpack_spatial_convolution_nonsquare_kernel                         |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_                                                             |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_float_float_                                                 |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_float_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_tensor_float                                                 |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_honors_generator                                             |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_tensor_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot                                                             |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_inference_mode                                              |      1 |      0 |       0 |        1 |
| tests/test_outplace_fused_experts.py                                   | test_outplace_fused_experts_accuracy                                     |      1 |      0 |       0 |        1 |
| tests/test_outplace_fused_experts.py                                   | test_outplace_fused_experts_does_not_modify_input                        |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_accuracy                                          |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_broadcast                                         |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_ndim3plus                                         |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_broadcast_ndim3plus                               |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_fp64                                              |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory                                                          |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory_registered_on_composite_key                              |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory_preserves_already_pinned_storage                         |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_nondefault_stream                                                   |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_gradient_ownership                                             |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_gradient_is_dense_writable_and_fresh                           |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_input_value_mutation_does_not_invalidate_zero_derivative            |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_inference_has_no_backward_plan_or_saved_input                       |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_backward_active_backend_stream                                 |      1 |      0 |       0 |        1 |
| tests/test_prelu_kernel.py                                             | test_prelu_kernel                                                        |      1 |      0 |       0 |        1 |
| tests/test_quantile_q_stride_contract.py                               | test_quantile_q_storage_stride                                           |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d                                                |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_quant_params                                   |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_qint_dtypes                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_qint_dtypes                                |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_default_stride                                 |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_default_stride                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_invalid_params                                 |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_invalid_params                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_invalid_rank                                   |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_zero_sized_dims                                |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_empty_batch                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_rejects_non_quantized                          |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_rejects_per_channel                            |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out                                            |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_resizes                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_adopts_input_qparams                       |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_dtype_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_preserves_storage_offset                   |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_non_contiguous                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_non_contiguous_input                           |      1 |      0 |       0 |        1 |
| tests/test_randperm.py                                                 | test_randperm                                                            |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d                                                    |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_list_padding                                       |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_empty_padding                                      |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_3d_input                                           |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out                                                |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out_3d_input                                       |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out_empty_padding                                  |      1 |      0 |       0 |        1 |
| tests/test_remainder.py                                                | test_remainder                                                           |      1 |      0 |       0 |        1 |
| tests/test_remainder.py                                                | test_remainder_                                                          |      1 |      0 |       0 |        1 |
| tests/test_remainder.py                                                | test_remainder_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_remainder.py                                                | test_remainder_scalar_                                                   |      1 |      0 |       0 |        1 |
| tests/test_remainder.py                                                | test_remainder_scalar_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d.py                                        | test_replication_pad2d                                                   |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d.py                                        | test_replication_pad2d_out                                               |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d.py                                        | test_replication_pad2d_3d_input                                          |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                                   | test_resize                                                              |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                                   | test_resize_                                                             |      1 |      0 |       0 |        1 |
| tests/test_router_gemm.py                                              | test_router_gemm_accuracy                                                |      1 |      0 |       0 |        1 |
| tests/test_router_gemm.py                                              | test_router_gemm_output_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise_functional.py                              | test_rrelu_with_noise_functional                                         |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet                                                    |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_uniform_alpha                                      |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_skewed_alpha                                       |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_1d                                                 |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_k1                                                 |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_large_k                                            |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_tiny_alpha                                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward            |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward_mask       |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_nan_inf                                         |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_sorter                                          |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_out                                             |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar_out                                             |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_byte_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar_byte_boundaries                                 |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn                                                                 |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_                                                                |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn__low_precision                                                  |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_complex_extreme_values                                          |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_complex_nonfinite_values                                        |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_noncontiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_out_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_out_resizes_empty_tensor                                        |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_out_rejects_mismatched_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_real                                                   |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_registered_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_zero_complex                                           |      1 |      0 |       0 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_single_kernel                                          |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_vjp                                                                 |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_backward_mixed_dtype_contract                                       |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_backward_integral_promotion                                         |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_registered_forward_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_registered_backward_schema                                          |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_out_partial_overlap                                                 |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_pointwise_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_native_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_second_derivatives_input_and_incoming_gradient                      |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_double_precision_gradcheck_and_gradgradcheck                        |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_vjp                                                                 |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_registered_forward_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_index_autograd                                                      |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_fresh_gradients                                            |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_current_stream_and_hooks                                   |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_saved_tensor_hook_layout                                   |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_slice_supplied_gradient                                             |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_fused_forward_layout_and_slice_defaults                             |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_empty_forward                                                       |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_same_device_backend_requirement                                     |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_metadata_only_backward_saves_no_tensors                             |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_output_inplace_mutation_then_backward                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose2d.py                                    | test_slow_conv_transpose2d                                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose2d.py                                    | test_slow_conv_transpose2d_out_variant                                   |      1 |      0 |       0 |        1 |
| tests/test_soft_margin_loss.py                                         | test_soft_margin_loss                                                    |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_vjp                                                                 |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_registered_forward_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_rank9_and_scalar_view                                               |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_index_autograd                                                      |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_prepared_fresh_gradients                                            |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_prepared_current_stream_and_hooks                                   |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_prepared_saved_tensor_hook_layout                                   |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_sort_backward_saves_indices_and_allows_input_mutation               |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                                            | test_sort_backward_preserves_index_version_check                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                                 | test_sparse_bsr_tensor_unsafe                                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                                 | test_sparse_bsr_tensor_unsafe_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                                 | test_sparse_bsr_tensor_unsafe_skips_index_validation                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod                                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_ignores_unstored_zeros                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_stored_zero_wins                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_empty_input                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_dtype                                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_unsorted_columns                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_empty_rows_and_columns                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                                          | test_sparse_csr_prod_rejects_bad_request                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_output_mask                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_empty_rows                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_large_n                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_rejects_strided_self                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_rejects_shape_mismatch               |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_rejects_unknown_reduce               |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_rejects_prod                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_sparse_mm_reduce_impl_backward_strided_inputs                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                           | test_dispatch_reaches_gems_impl                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul                                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul_structure_and_zeros                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul_out                                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul_rejects_shape_mismatch                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul_rejects_dtype_mismatch                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_sparse_sparse_matmul_rejects_dense_operand                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                                     | test_dispatch_reaches_gems_impl                                          |      1 |      0 |       0 |        1 |
| tests/test_special_bessel_y0.py                                        | test_special_bessel_y0                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_special_erfc                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_special_erfc_small_int                                              |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc                                                                |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_                                                               |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_byte                                                           |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_int_rejects_inplace                                            |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_value_ranges                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_params                                                         |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                                             | test_erfc_broadcast                                                      |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py                            | test_special_hermite_polynomial_he                                       |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py                            | test_special_hermite_polynomial_he_scalar_x                              |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py                            | test_special_hermite_polynomial_he_scalar_scalar                         |      1 |      0 |       0 |        1 |
| tests/test_special_log_ndtr.py                                         | test_special_log_ndtr                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_ndtr.py                                             | test_special_ndtr                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py                   | test_special_shifted_chebyshev_polynomial_v                              |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py                   | test_special_shifted_chebyshev_polynomial_v_scalar_n                     |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py                   | test_special_shifted_chebyshev_polynomial_v_out_of_range_tensor          |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py                   | test_special_shifted_chebyshev_polynomial_v_out_of_range_scalar          |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                                            | test_special_xlogy                                                       |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                                            | test_special_xlogy_                                                      |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                                            | test_special_xlogy_tensor_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                                            | test_special_xlogy_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_squeeze.py                                                  | test_squeeze_all_size_one_dims                                           |      1 |      0 |       0 |        1 |
| tests/test_squeeze.py                                                  | test_squeeze_dim                                                         |      1 |      0 |       0 |        1 |
| tests/test_squeeze.py                                                  | test_squeeze_dims                                                        |      1 |      0 |       0 |        1 |
| tests/test_squeeze.py                                                  | test_squeeze_noncontiguous_layout                                        |      1 |      0 |       0 |        1 |
| tests/test_squeeze.py                                                  | test_squeeze_keeps_conjugate_bit                                         |      1 |      0 |       0 |        1 |
| tests/test_squeeze.py                                                  | test_squeeze_result_writes_through_to_input                              |      1 |      0 |       0 |        1 |
| tests/test_squeeze.py                                                  | test_squeeze_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_squeeze.py                                                  | test_squeeze_out_of_range_dim_raises                                     |      1 |      0 |       0 |        1 |
| tests/test_squeeze.py                                                  | test_squeeze_out_of_range_dims_raises                                    |      1 |      0 |       0 |        1 |
| tests/test_squeeze.py                                                  | test_squeeze_duplicate_dims_raises                                       |      1 |      0 |       0 |        1 |
| tests/test_squeeze.py                                                  | test_squeeze_rejects_non_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_std.py                                                      | test_std                                                                 |      1 |      0 |       0 |        1 |
| tests/test_swapaxes.py                                                 | test_swapaxes                                                            |      1 |      0 |       0 |        1 |
| tests/test_swapaxes.py                                                 | test_swapaxes_negative_dims                                              |      1 |      0 |       0 |        1 |
| tests/test_swapaxes.py                                                 | test_swapaxes_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_swapaxes.py                                                 | test_swapaxes_scalar_and_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_swapaxes.py                                                 | test_swapaxes_storage_offset_preserved                                   |      1 |      0 |       0 |        1 |
| tests/test_swapaxes.py                                                 | test_swapaxes_shares_storage                                             |      1 |      0 |       0 |        1 |
| tests/test_swapaxes.py                                                 | test_swapaxes_autograd                                                   |      1 |      0 |       0 |        1 |
| tests/test_swapaxes.py                                                 | test_swapaxes_invalid_axes                                               |      1 |      0 |       0 |        1 |
| tests/test_swapaxes.py                                                 | test_swapaxes_dispatch_reaches_gems_impl                                 |      1 |      0 |       0 |        1 |
| tests/test_take_along_dim.py                                           | test_take_along_dim                                                      |      1 |      0 |       0 |        1 |
| tests/test_take_along_dim.py                                           | test_take_along_dim_dtypes                                               |      1 |      0 |       0 |        1 |
| tests/test_take_along_dim.py                                           | test_take_along_dim_none                                                 |      1 |      0 |       0 |        1 |
| tests/test_take_along_dim.py                                           | test_take_along_dim_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_take_along_dim.py                                           | test_take_along_dim_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward                              |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_optional_grads               |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_noncontiguous                |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_empty                        |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_special_values               |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_is_differentiable            |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_invalid_shape                |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_all_grads_none_short_circuit |      1 |      0 |       0 |        1 |
| tests/test_threshold_backward_.py                                      | test_threshold_backward_                                                 |      1 |      0 |       0 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_w8a16_fp8                                                      |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_tril_indices                                                        |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_triu_indices                                                        |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_tril_indices_default_options                                        |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_triu_indices_default_options                                        |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_tril_indices_sparse_int64_extremes                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_triu_indices_sparse_int64_extremes                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_tril_indices_far_offset_fast_paths                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_triu_indices_far_offset_fast_paths                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_tril_indices_int32_emitted_value_boundary                           |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_triu_indices_int32_emitted_value_boundary                           |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_tril_indices_rejects_unrepresentable_int32_value                    |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_triu_indices_rejects_unrepresentable_int32_value                    |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_tril_indices_invalid_arguments                                      |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_triu_indices_invalid_arguments                                      |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_tril_indices_rejects_size_overflow                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_triu_indices_rejects_size_overflow                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_tril_indices_rejects_allocation_size_overflow                       |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                                       | test_triu_indices_rejects_allocation_size_overflow                       |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide                                                         |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_broadcast_singleton_axis                                |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_inplace_router_normalization                            |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_                                                        |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_scalar                                           |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_scalar_                                          |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_scalar_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_dispatch                                         |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_inplace_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_unfold_copy.py                                              | test_unfold_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index.py                                             | test_unsafe_index                                                        |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index.py                                             | test_unsafe_index_with_none_and_tensor                                   |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index.py                                             | test_unsafe_index_error_bad_index_dtype                                  |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index.py                                             | test_unsafe_index_error_non_broadcastable_indices                        |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index.py                                             | test_unsafe_index_error_empty_indices                                    |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index.py                                             | test_unsafe_index_error_too_many_indices                                 |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index.py                                             | test_unsafe_index_non_contiguous_input                                   |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index.py                                             | test_unsafe_index_non_contiguous_input_with_none                         |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index.py                                             | test_unsafe_index_zero_dim_index_negative                                |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d.py                                      | test_upsample_bilinear2d                                                 |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py                              | test_upsample_nearest1d_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py                              | test_upsample_nearest1d_backward_with_scale                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py                              | test_upsample_nearest1d_backward_half_scale                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py                              | test_upsample_nearest1d_backward_empty                                   |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py                              | test_upsample_nearest1d_backward_uint8                                   |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py                              | test_upsample_nearest1d_backward_invalid_size                            |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py                              | test_upsample_nearest1d_backward_grad_input                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py                        | test_upsample_nearest_exact2d_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py                        | test_upsample_nearest_exact2d_backward_with_scales                       |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args                              |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_invalid_indices              |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_invalid_metadata             |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_empty_nonunit_stride         |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_zero_batch_compressed_stride |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_nonempty_plain_stride        |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_dispatch                     |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_zero_compressed_axis         |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_zero_axis_metadata           |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_zero_axis_invalid_indices    |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_large_batch                  |      1 |      0 |       0 |        1 |
| tests/test_var.py                                                      | test_accuracy_var                                                        |      1 |      0 |       0 |        1 |
| tests/test_var.py                                                      | test_accuracy_var_dim                                                    |      1 |      0 |       0 |        1 |
| tests/test_var.py                                                      | test_accuracy_var_correction                                             |      1 |      0 |       0 |        1 |
| tests/test_vstack.py                                                   | test_accuracy_vstack                                                     |      1 |      0 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                                   | test_wrapped_linear_prepack                                              |      1 |      0 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                                   | test_wrapped_linear_prepack_rounds_ties_to_even_and_clamps               |      1 |      0 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                                   | test_wrapped_linear_prepack_rejects_invalid_shapes                       |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory_musa_input_ids                                           |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                      | test_rms_norm_w8a16_int8                                                 |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                      | test_rms_norm_w8a16_int8_ragged_shapes                                   |      0 |      0 |       1 |        1 |
| tests/test_router_gemm.py                                              | test_router_gemm_unaligned_base                                          |      0 |      0 |       1 |        1 |
| tests/test_router_gemm.py                                              | test_router_gemm_negative_views                                          |      0 |      0 |       1 |        1 |
| tests/test_router_gemm.py                                              | test_router_gemm_ascend_negative_views                                   |      0 |      0 |       1 |        1 |
| tests/test_sgn.py                                                      | test_sgn__fp8                                                            |      0 |      0 |       1 |        1 |
| tests/test_sgn.py                                                      | test_sgn_fp8                                                             |      0 |      0 |       1 |        1 |
| tests/test_sgn.py                                                      | test_sgn_out_fp8                                                         |      0 |      0 |       1 |        1 |
| tests/test_silu_backward.py                                            | test_backward_input_device_guard                                         |      0 |      0 |       1 |        1 |
| tests/test_special_erfc.py                                             | test_special_erfc_float8                                                 |      0 |      0 |       1 |        1 |
| tests/test_take_along_dim.py                                           | test_take_along_dim_large                                                |      0 |      0 |       1 |        1 |
| tests/test_take_along_dim.py                                           | test_take_along_dim_large_transposed                                     |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_w8a16_fp8_grouped_scale_nvidia                                 |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_w8a16_fp8_row_scale                                            |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_edges                                                      |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_all_encodings                                              |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_empty                                                      |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_strides_graph_and_ties                                     |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_validation                                                 |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_partition_tails                                            |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_single_group_scales                                        |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_ascend                                                     |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_edges_ascend                                               |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_maximum_row_ascend                                         |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_all_finite_encodings_ascend                                |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_graph_replay_changed_inputs_ascend                         |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_large_cutoff_ties_and_zero_scale_ascend                    |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_unaligned_storage_and_current_stream_ascend                |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_large_k_ascend                                             |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_over_sort_capacity_ascend                                  |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                           | test_topk_fp8_output_dtype_and_strides_ascend                            |      0 |      0 |       1 |        1 |
| tests/test_upsample_nearest1d_backward.py                              | test_upsample_nearest1d_backward_wide_window                             |      0 |      0 |       1 |        1 |
| tests/test_upsample_nearest1d_backward.py                              | test_upsample_nearest1d_backward_scale_gap                               |      0 |      0 |       1 |        1 |
| tests/test_sgn.py                                                      | test_sgn_backward_complex                                                |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                          |    321 |      1 |      34 |      356 |
