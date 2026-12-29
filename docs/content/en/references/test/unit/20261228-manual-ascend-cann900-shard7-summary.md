|                           filepath                           |                               function                               | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------------------ | -------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_runtime.py                               | tests/ppu/test_gemm_runtime.py                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_training_cli_requires_config_and_variant                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_training_cli_rejects_unsafe_variant                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_training_cli_rejects_negative_progress_interval                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_status_and_disabled_progress_have_explicit_output_contract      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_training_rejects_same_platform_with_different_architectures     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_training_exports_platform_identity_and_retained_architecture    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_routed_training_separates_model_dtype_groups                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_routed_training_excludes_unsupported_rows                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_routed_training_does_not_export_empty_or_failed_collection      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_collection_rows_are_flattened_to_streaming_training_jsonl       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_mul_collection_rows_reuse_derived_variant_inputs                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_collection_failure_uses_workload_not_model_input_dimensions     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_collection_failure_reports_missing_workload_dimensions          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_generic_config_timing_serialization_uses_triton_quantile_order  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_generic_config_progress_interval_handles_environment_values     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_worker_log_forwarding_buffers_partial_lines                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                        | test_worker_environment_contains_device_and_database_overrides       |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_addmv_kl3.py                            | test_addmv_empty_backward_nonfinite                                  |      0 |      0 |       1 |        1 |
| tests/test_addbmm.py                                         | test_addbmm_backward_fused_kernel_count                              |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_stats.py                               | test_batch_norm_stats_empty                                          |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_accuracy_conv_transpose2d_supported                             |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_accuracy_conv_transpose2d_extended_parameters                   |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_invalid_groups_raise                           |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_invalid_arguments_raise                        |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_unsupported_dtype_raise                        |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_unbatched_3d_matches_pytorch                   |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_noncontiguous_tensors_match_pytorch            |      0 |      0 |       1 |        1 |
| tests/test_cos.py                                            | test_cos_backward_fp64_keeps_double_precision                        |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_accuracy                                              |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_accuracy_no_bias                                      |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_projection                                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_dropout_training                                      |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_dropout_state                                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_dropout_eval                                          |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_dropout_applied                                       |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_cy_shape                                              |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_lstm_no_cx                                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_weight_buf                                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_packed                                                |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_packed_bidirectional                                  |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_dispatch                                              |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_deterministic                                         |      0 |      0 |       1 |        1 |
| tests/test_dot_backward.py                                   | test_dot_backward_large_bf16_scalar_in_place_update                  |      0 |      0 |       1 |        1 |
| tests/test_embedding_sparse_backward.py                      | test_embedding_sparse_backward                                       |      0 |      0 |       1 |        1 |
| tests/test_exponential_.py                                   | test_exponential_race_matches_categorical                            |      0 |      0 |       1 |        1 |
| tests/test_fft_irfftn.py                                     | test_fft_irfftn                                                      |      0 |      0 |       1 |        1 |
| tests/test_fft_irfftn.py                                     | test_fft_irfftn_complex32                                            |      0 |      0 |       1 |        1 |
| tests/test_fft_irfftn.py                                     | test_fft_irfftn_complex128                                           |      0 |      0 |       1 |        1 |
| tests/test_ge_.py                                            | test_ge__unsupported_dtype                                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_underdetermined_blocked_fp64                       |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_tall_blocked_fp64                                  |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_fp64                                               |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_complex_fallback                                   |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_square_wy_fp64                                     |      0 |      0 |       1 |        1 |
| tests/test_linalg_matmul.py                                  | test_linalg_matmul_complex                                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_kunlunxin_paths                                       |      0 |      0 |       1 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_out_kunlunxin_tsqr                                    |      0 |      0 |       1 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_tsqr_complete_not_supported                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_tsqr_wide_not_supported                               |      0 |      0 |       1 |        1 |
| tests/test_log_softmax.py                                    | test_log_softmax_backward_fp64                                       |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                           | test_mean_backward_fp64_large_grad                                   |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight                                    |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_size_inferred                      |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_params                             |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_out                                |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_special_values                     |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_rejects_backward                   |      0 |      0 |       1 |        1 |
| tests/test_mv.py                                             | test_mv_backward_single_kernel                                       |      0 |      0 |       1 |        1 |
| tests/test_mv.py                                             | test_mv_backward_undefined_gradcheck                                 |      0 |      0 |       1 |        1 |
| tests/test_ne_backward_.py                                   | test_nondefault_stream                                               |      0 |      0 |       1 |        1 |
| tests/test_ne_backward_.py                                   | test_graph_replay                                                    |      0 |      0 |       1 |        1 |
| tests/test_nll_loss_backward.py                              | test_nondefault_stream                                               |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_correctness_shapes                                              |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_correctness_dtypes                                              |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_correctness_dst_types                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_correctness_scale_alg                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_correctness_block_sizes                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_correctness_batched_input                                       |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_correctness_boundary_blocks                                     |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_scale_shape                                                     |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_should_use_triton_returns_bool                                  |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_pick_rows_valid                                                 |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_plan_reuse                                                      |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_plan_repr                                                       |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_plan_shape_mismatch_raises                                      |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_invalid_dst_type_raises                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_invalid_scale_alg_raises                                        |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_invalid_block_size_raises                                       |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_invalid_round_mode_raises                                       |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_invalid_axis_raises                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_1d_input_raises                                                 |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_non_contiguous_input                                            |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_output_dtype_fp8_e4m3                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_output_dtype_fp8_e5m2                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_output_shape                                                    |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                           | test_output_device                                                   |      0 |      0 |       1 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                 | test_padded_dense_to_jagged_forward_float64_preserves_bits           |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                          | test_ravel_complex                                                   |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                          | test_ravel_complex_strided_copy_path                                 |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                          | test_ravel_lazy_conj_bit_kept_on_view_path                           |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                          | test_ravel_strided_offset_lazy_bits                                  |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                          | test_ravel_bfloat16_lazy_neg_copy                                    |      0 |      0 |       1 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_graph_consumes_new_counts                     |      0 |      0 |       1 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_spec_fp8                                              |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                       | test_rnn_relu                                                        |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                       | test_rnn_relu_direct_wrapper                                         |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                       | test_rnn_relu_direct_backward                                        |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                       | test_rnn_relu_large_hidden                                           |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                           | test_evas_rsub_wide_integer                                          |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                           | test_rsub_backward_tensor                                            |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                           | test_rsub_backward_scalar                                            |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                           | test_rsub_backward_noncontiguous                                     |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                           | test_rsub_backward_single_kernel                                     |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                           | test_rsub_backward_mixed_dtype_broadcast                             |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py      | test_scaled_dot_product_attention_math_for_mps_negative_nonsquare    |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py      | test_kunlunxin_flash_negative_tail                                   |      0 |      0 |       1 |        1 |
| tests/test_scatter.py                                        | test_scatter_gcu300_add_slice_owners                                 |      0 |      0 |       1 |        1 |
| tests/test_scatter.py                                        | test_scatter_gcu300_negative_destination_zero_sign                   |      0 |      0 |       1 |        1 |
| tests/test_scatter.py                                        | test_scatter_gcu300_negative_destination_strided_source              |      0 |      0 |       1 |        1 |
| tests/test_scatter.py                                        | test_scatter_gcu300_negative_destination_bf16_rounds_to_nearest_even |      0 |      0 |       1 |        1 |
| tests/test_sinh.py                                           | test_sinh_spec_fp8                                                   |      0 |      0 |       1 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                | test_reference_is_timed_on_both_sides                                |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                | test_missing_reference_is_an_error                                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                | test_custom_execution_must_explicitly_support_contract               |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                | test_candidate_timer_cannot_be_omitted                               |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                | test_timer_must_actually_invoke_reference                            |      1 |      0 |       0 |        1 |
| tests/test__linalg_slogdet.py                                | test__linalg_slogdet                                                 |      1 |      0 |       0 |        1 |
| tests/test__sobol_engine_scramble_.py                        | test_sobol_engine_scramble_                                          |      1 |      0 |       0 |        1 |
| tests/test_acos_.py                                          | test_acos_                                                           |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d                                             |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d_nan_and_tie_indices                         |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d_layout                                      |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d_infinite_and_equal_windows                  |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d_signed_zero_windows                         |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d_nan_precedes_signed_zero                    |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d_sliced_input_and_indices                    |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d_large_strided_output                        |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d_partial_tiles                               |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d_window_offsets                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                            | test_adaptive_max_pool2d_full_strip_indices                          |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                         | test_accuracy_addbmm                                                 |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                         | test_addbmm_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                         | test_addbmm_backward_registered_dispatch                             |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                         | test_addbmm_backward_single_input                                    |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                         | test_addbmm_backward_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_addmv_.py                                         | test_addmv_                                                          |      1 |      0 |       0 |        1 |
| tests/test_allclose.py                                       | test_allclose                                                        |      1 |      0 |       0 |        1 |
| tests/test_any.py                                            | test_any                                                             |      1 |      0 |       0 |        1 |
| tests/test_any.py                                            | test_any_dims                                                        |      1 |      0 |       0 |        1 |
| tests/test_any.py                                            | test_any_dim                                                         |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2                                                         |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_                                                        |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__integer_rejects                                        |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_broadcast                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_range                                                   |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_integer                                                 |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_all_integer                                             |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_boundary_values                                         |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_zero_size                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__range                                                  |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_ieee                                            |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_broadcast_strides                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_cpu_scalar_and_empty                            |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_aliasing                                        |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_binary64_range                                  |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_layouts                                         |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_incompatible_shape                              |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_offset_and_guards                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_version_guards                                  |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_lazy_sign                                       |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_grad                                            |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_binary64_grad                                   |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_broadcast_grad                                  |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_grad_axes                                       |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py                 | test_ascend_only_uses_the_native_raw_stream_for_native_torch_npu     |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh                                                           |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_range                                                     |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_integer                                                   |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_all_integer                                               |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_boundary_values                                           |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_zero_size                                                 |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh__integer_rejects                                          |      1 |      0 |       0 |        1 |
| tests/test_backend_heuristics.py                             | test_non_nvidia_heuristic_import_failure_does_not_fallback           |      1 |      0 |       0 |        1 |
| tests/test_backend_heuristics.py                             | test_mthreads_softmax_non_inner_uses_mthreads_heuristic              |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                               | test_batch_norm_stats                                                |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                               | test_batch_norm_stats_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_bilinear.py                                       | test_bilinear                                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift.py                             | test_bitwise_left_shift                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar_extremes                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar_tensor_bounds                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar_                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar__tensor_bounds                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar__extremes                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar__bool_edge                                   |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                       | test_can_cast_category_boundaries                                    |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                       | test_can_cast_full_dtype_grid                                        |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                       | test_can_cast_registered_on_composite_key                            |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat                                                             |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_empty_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_matches_reference                                       |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_single_input_is_a_copy                                      |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_multi_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_empty_participates_in_promotion                             |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_independent_stride_and_cast                             |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_overlap_guard_precedes_launch                           |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_empty_cast_checked_before_resize                        |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_shared_storage_disjoint_public                          |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_resize_overlap_rejected_before_metadata_change          |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_empty_alias_is_legal                                    |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_fake_tensor_never_reads_storage                             |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_export_uses_custom_op                                       |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_fake_meta_and_functionalize                             |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_meta_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_meta_empty_operand_participates_in_promotion                |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_meta_accepts_wider_output                               |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul                                                    |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_out                                                |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_nan_inf                                            |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_empty_list                                 |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_non_tensor                                 |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_1d_matrix                                  |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_3d_tensor                                  |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_mismatched_dims                            |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_int_dtype                                  |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_out_rejects_wrong_dtype                            |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_one_sided                                        |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_expanded_grad                                    |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_noncontiguous_input                              |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_nan_and_boundary                                 |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_rounded_bounds                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_integer_bounds                                   |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                     | test_coalesced_                                                      |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                     | test_coalesced__toggle                                               |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                     | test_coalesced__invalid_layout                                       |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                    | test_concatenate                                                     |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                    | test_concatenate_empty_tensor                                        |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                         | test_conv3d                                                          |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                         | test_conv3d_padding                                                  |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_rejects_triplet_hyperparameters                |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_2d                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_2d_dilation                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_1d                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_3d                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_invalid_padding                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_same_strided_raises                            |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos                                                             |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_                                                            |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_double_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_high_rank_mixed_dtype                              |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_expanded_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_noncontiguous_input                                |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_broadcast_grad                                     |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_large_argument                                     |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_large_argument_noncontiguous                       |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_large_argument_autograd                            |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_dispatch_uses_gems_kernel                          |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_keeps_cpu_autograd                                 |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_forward_only_override_keeps_aten_autograd          |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices                                                    |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_bsr                                                |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_batched                                            |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_int32_buffer                                       |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_alias_and_mutation                                 |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_dispatch_stability                                 |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_dispatch_sentinel                                  |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_unsupported_layout_raises                          |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_autograd_chain                                  |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_middle_and_negative_dim                         |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_scalar_input                                    |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_use_gems_entry                                  |      1 |      0 |       0 |        1 |
| tests/test_diag.py                                           | test_diag                                                            |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_strided                                                     |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_strided_views                                               |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_sparse_coo                                                  |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_sparse_compressed                                           |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_nested                                                      |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_matches_reference_table                                     |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_aliases_agree                                               |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_is_dispatch_free                                            |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_dtype_and_device_independence                               |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_requires_grad_and_meta                                      |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_arg_validation                                              |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_with_registration_active                                    |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                   | test_dot_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                   | test_dot_backward_functional                                         |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                   | test_dot_backward_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                   | test_dot_backward_use_gems_entry                                     |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                            | test_elu                                                             |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                            | test_elu_                                                            |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                            | test_elu_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                            | test_special_erf                                                     |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                            | test_erf                                                             |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                            | test_erf_                                                            |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_                                                    |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_fast                                                |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_backward_                                           |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_inplace_version                                     |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_lower_tail                                          |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_no_repeated_blocks                                  |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_far_left_tail                                       |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_consecutive_calls_advance_generator                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_out         |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_strides                                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_rounding_and_resize                        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_scaled_rounding_boundaries                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_output_alias                               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_empty                                      |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_extremes                                          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_invalid                                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_interleaved                                       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_mask_aliases_input                                |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                     | test_fft_irfftn_default_s                                            |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr                                                 |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_non_float                                       |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_low_precision                                   |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_fliplr_rejects_inputs_with_fewer_than_two_dims                  |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_range                                           |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_identity_layout                                 |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_range_noncontiguous                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_fast_path                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_fallback_cases                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_int_fallback                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_writes_through_view                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_registration_is_live                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_rejects_empty_list                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_fast_path                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_half_to_even                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_large_magnitude                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_fallback_cases                            |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_writes_through_view                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_registration_is_live                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_rejects_empty_list                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_fast_path                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_fallback_cases                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_int_fallback                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_writes_through_view                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_registration_is_live                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_rejects_empty_list                         |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                          | test_fractional_max_pool2d                                           |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                          | test_fractional_max_pool2d_backward                                  |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py        | test_functional_sym_constrain_range_for_size                         |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fake_quant.py                | test_accuracy_fused_moving_avg_obs_fake_quant                        |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__tensor                                                      |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__backward_other                                              |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__backward_view                                               |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__scalar_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__backward_rejects_leaf                                       |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__scalar_backward_rejects_leaf                                |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__aliased_operand                                             |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__view_receiver                                               |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge__invalid_operand                                             |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge_empty_rejects_invalid_broadcast                              |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge_illegal_view_does_not_overwrite_storage                      |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge_backward_public_api                                          |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge_plan_distinguishes_equal_shapes_with_different_strides       |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                            | test_ge_broadcast_only_other_requires_grad                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                       | test_grid_sampler_2d_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                       | test_accuracy_grid_sampler_2d_backward_grad_input_only               |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                       | test_accuracy_grid_sampler_2d_backward_grad_grid_only                |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                       | test_grid_sampler_2d_backward_out_of_range_grid                      |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                       | test_grid_sampler_2d_backward_bicubic_raises                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                       | test_grid_sampler_2d_backward_reflection_boundaries                  |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                     | test_gt_scalar_                                                      |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                     | test_gt_scalar__byte                                                 |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                     | test_gt_scalar__float_range                                          |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                     | test_gt_scalar__int_range                                            |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                     | test_gt_scalar__float_scalar_params                                  |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                     | test_gt_scalar__int_scalar_params                                    |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                     | test_gt_scalar__same_value_extremes                                  |      1 |      0 |       0 |        1 |
| tests/test_hardswish_backward.py                             | test_hardswish_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_hinge_embedding_loss.py                           | test_hinge_embedding_loss                                            |      1 |      0 |       0 |        1 |
| tests/test_huber_loss.py                                     | test_huber_loss                                                      |      1 |      0 |       0 |        1 |
| tests/test_huber_loss.py                                     | test_huber_loss_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_igamma.py                                         | test_igamma                                                          |      1 |      0 |       0 |        1 |
| tests/test_im2col_backward.py                                | test_im2col_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_select_backward.py                          | test_index_select_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_index_select_backward.py                          | test_index_select_backward_1d                                        |      1 |      0 |       0 |        1 |
| tests/test_ior_tensor.py                                     | test_ior_tensor                                                      |      1 |      0 |       0 |        1 |
| tests/test_isinf.py                                          | test_isinf                                                           |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                         | test_kl_div                                                          |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                         | test_kl_div_zero_target                                              |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                         | test_kl_div_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                         | test_kl_div_functional                                               |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu_backward_.py                           | test_leaky_relu_backward_                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_generic_and_cached_binding_agree                                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_current_tensors_and_unspecialized_values_are_not_frozen         |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_defaults_and_explicit_keyword_values_share_correct_plan         |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_unspecialized_integer_width_matches_generic                     |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry            |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_cached_binding_preserves_backend_tensor_specialization          |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_custom_constexpr_uses_generic_fallback                          |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_hooks_receive_current_arguments                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_replaced_kernel_cache_entry_refreshes_launch_constants          |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_launch_plan_does_not_retain_input_tensors                       |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_offline_benchmark_clear_also_releases_launch_plans              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_cached_binding_requires_explicit_opt_in                         |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_unsupported_triton_uses_generic_binding                         |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_disabled_binding_does_not_enter_fast_path                       |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_cold_launch_uses_generic_path                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_cached_binding_preserves_custom_specialization_key              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_binding_plans_are_scoped_to_device                              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                        | test_mode_change_clears_cached_binding_plans                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                     | test_linalg_det_random                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                     | test_linalg_det_random_batch                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                     | test_linalg_det_positive_definite                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                     | test_linalg_det_negative_determinant                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                     | test_linalg_det_diagonal                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                     | test_linalg_det_singular                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                     | test_linalg_det_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                     | test_linalg_det_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                     | test_linalg_det_errors                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                     | test_linalg_det_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                     | test_linalg_det_out_errors                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_gems_path_active                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_vector                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_matrix                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_batched                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_underdetermined                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_underdetermined_blocked                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_underdetermined_matrix                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_tall_monolithic_edge                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_tall_blocked                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_rank_deficient                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_near_singular                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_driver_rejected                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_degenerate                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_square_wy                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                   | test_linalg_lstsq_underdetermined_wy                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                  | test_linalg_matmul_2d                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                  | test_linalg_matmul_3d                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                  | test_linalg_matmul_broadcast                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                  | test_linalg_matmul_zero_sized                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                  | test_linalg_matmul_mixed_dtype                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                  | test_linalg_matmul_grad                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                  | test_linalg_matmul_double_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_out_invalid                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_invalid_mode                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_input_not_mutated                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_zero_column                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_rank_deficient                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_transposed_input                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_unsupported_dtype                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                      | test_linalg_qr_dim_lt_2                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                    | test_linalg_vector_norm_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                    | test_linalg_vector_norm_backward_extreme_values                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                    | test_linalg_vector_norm_backward_noncontiguous                       |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_                                                            |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_large_inplace                                               |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_empty                                                       |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                           | test_log_unsupported_dtype_raises                                    |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                    | test_log_softmax                                                     |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                    | test_accuracy_log_softmax_out                                        |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                    | test_log_softmax_backward_data                                       |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                    | test_log_softmax_backward_data_large_reduction                       |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                    | test_accuracy_log_softmax_backward_out                               |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                    | test_log_softmax_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                    | test_log_softmax_backward_autograd                                   |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                    | test_log_softmax_backward_non_last_dim                               |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                    | test_log_softmax_backward_expanded_grad                              |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                    | test_log_softmax_backward_invalid_dim                                |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                   | test_logical_xor_                                                    |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                   | test_logical_xor_bool_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                   | test_logical_xor_broadcast                                           |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                   | test_logical_xor_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                   | test_logical_xor__value_ranges                                       |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                   | test_logical_xor__broadcast_1d                                       |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                   | test_logical_xor__broadcast_multi                                    |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                   | test_lu_with_info                                                    |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                   | test_lu_with_info_singular                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                   | test_lu_with_info_singular_positions                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                   | test_lu_with_info_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                   | test_lu_with_info_info_shape                                         |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                   | test_lu_info_ignores_nonfinite_pivots                                |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                   | test_lu_info_reports_nan_only_as_nonzero_when_zero_absent            |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                   | test_lu_with_info_empty_batch_dimensions                             |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                   | test_lu_with_info_exact_zero_pivot_position                          |      1 |      0 |       0 |        1 |
| tests/test_masked_select.py                                  | test_masked_select                                                   |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                     | test_linalg_matrix_exp                                               |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                     | test_linalg_matrix_exp_batch                                         |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                     | test_linalg_matrix_exp_identity                                      |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                     | test_linalg_matrix_exp_zero                                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean                                                            |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_empty_explicit_dtype                                       |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_empty_rejects_non_floating_input                           |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_empty_rejects_non_floating_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_dim_reduce_all                                             |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_dim                                                        |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_dim_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_dim_empty_explicit_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_dim_large_k                                                |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_dim_large_innerdim                                         |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_backward_keepdim_all_reduce                                |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_dim_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_dim_backward_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_backward_explicit_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_backward_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_backward_use_gems                                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_backward_no_grad_input                                     |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_backward_cpu_keeps_native_path                             |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_backward_rejects_complex                                   |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_backward_public_rejects_complex                            |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_dim_none_keepdim                                           |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_reduction_mean_explicit_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_reduction_mean_fp64_cancellation                                |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_reduction_mean_fp64_across_tiles                                |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_reduction_mean_fp64_partial_row_groups                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_reduction_mean_fp64_scalar                                      |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                           | test_mean_backward_large_rows_grid_y                                 |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_bad_shape                          |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_unsupported_dtype                  |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_bad_padding                        |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_bad_stride                         |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_bad_groups                         |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_bad_input_size                     |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_none_operand                       |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                   | test_mkldnn_reorder_conv2d_weight_dense_operand                      |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis                                                        |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_int_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_intlist_overload                                       |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_identity                                               |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_result_aliases_input                                   |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_non_contiguous_input                                   |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_empty_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_autograd                                               |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_out_of_range                                           |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_destination_out_of_range                               |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_length_mismatch                                        |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_repeated_axis                                          |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                       | test_moveaxis_0d_out_of_range                                        |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                             | test_mv                                                              |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                             | test_mv_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                             | test_mv_backward_selective_gradient                                  |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                             | test_mv_backward_empty_matrix_vector_gradient_is_zero                |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                    | test_narrow_copy                                                     |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                    | test_narrow_copy_negative_start                                      |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                    | test_narrow_copy_full_slice                                          |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                    | test_narrow_copy_1d                                                  |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                   | test_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                   | test_dispatch_and_compute                                            |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                   | test_leaf_not_modified                                               |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                   | test_saved_hooks_and_fresh_data                                      |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                   | test_zero_gradient_ownership                                         |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                   | test_inplace_ne_respects_each_gradient_requirement                   |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                   | test_dense_self_and_other_gradients                                  |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                   | test_inplace_broadcast_cannot_expand_destination                     |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                   | test_inference_skips_backward_plan_and_updates_version               |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                   | test_no_grad_leaf_and_leaf_view_error_are_native_compatible          |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                   | test_zero_backward_active_backend_stream                             |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                            | test_nested_sum_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                            | test_nested_sum_backward_edge                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                            | test_nested_sum_backward_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_new_full.py                                       | test_new_full                                                        |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                              | test_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                              | test_dispatch_and_compute                                            |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                              | test_saved_hooks_and_fresh_data                                      |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                                | test_norm_except_dim                                                 |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                                | test_norm_except_dim_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                                | test_norm_except_dim_pow                                             |      1 |      0 |       0 |        1 |
| tests/test_or_tensor.py                                      | test_or_tensor                                                       |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                 | test_padded_dense_to_jagged_forward_single                           |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                 | test_padded_dense_to_jagged_forward_multi                            |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                 | test_padded_dense_to_jagged_forward_infers_terminal_total_L          |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                 | test_padded_dense_to_jagged_forward_empty_output                     |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                 | test_padded_dense_to_jagged_forward_noncontiguous_dense              |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                 | test_padded_dense_to_jagged_forward_float16_preserves_bits           |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                 | test_padded_dense_to_jagged_forward_validation                       |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                 | test_padded_dense_to_jagged_forward_revalidates_mutated_offsets      |      1 |      0 |       0 |        1 |
| tests/test_pixel_unshuffle.py                                | test_pixel_unshuffle                                                 |      1 |      0 |       0 |        1 |
| tests/test_pixel_unshuffle.py                                | test_pixel_unshuffle_out                                             |      1 |      0 |       0 |        1 |
| tests/test_polygamma.py                                      | test_polygamma                                                       |      1 |      0 |       0 |        1 |
| tests/test_polygamma.py                                      | test_polygamma_wide_domain                                           |      1 |      0 |       0 |        1 |
| tests/test_polygamma.py                                      | test_polygamma_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_polygamma.py                                      | test_polygamma_                                                      |      1 |      0 |       0 |        1 |
| tests/test_rand.py                                           | test_rand                                                            |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                          | test_ravel                                                           |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                          | test_ravel_contiguous_view_path                                      |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                          | test_ravel_copy_path                                                 |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                          | test_ravel_copy_path_ranks                                           |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                          | test_ravel_neg_materialized_value                                    |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                          | test_ravel_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                          | test_ravel_rejects_non_tensor                                        |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                          | test_ravel_rejects_sparse_layout                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                               | test_reflection_pad3d                                                |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                               | test_reflection_pad3d_list_padding                                   |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                               | test_reflection_pad3d_empty_padding                                  |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                               | test_reflection_pad3d_4d_input                                       |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                               | test_reflection_pad3d_out                                            |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                               | test_reflection_pad3d_ascend_layout_and_crop                         |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                               | test_reflection_pad3d_ascend_writes_out                              |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                               | test_reflection_pad3d_ascend_interleaved                             |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                               | test_reflection_pad3d_ascend_out_alias                               |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                               | test_reflection_pad3d_ascend_wide                                    |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                               | test_reflection_pad3d_ascend_large_strided                           |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_self_int                                      |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_self_int_non_contiguous                       |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_empty_overloads                               |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_scalar_explicit_dim                           |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_host_size_checks                              |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_empty_backward                                |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_mismatched_numel                                      |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_error_numel_spec                                      |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_valid_numel_spec                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_overlap_guard_precedes_launch                           |      1 |      0 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_nonempty_index_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_rejects_mismatched_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py                 | test_ascend_registry_loads_native_only_exports_on_the_native_runtime |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_tensor                                        |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_self_tensor                                   |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_output_size_and_strides                       |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_zero_counts_public                            |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_scalar_flatten                                |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_negative_view                                 |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_strided_negative_counts                       |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_multi_tile_counts                             |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_short_spans                                   |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_registered_backward                           |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_complex_vjp                                   |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_ascend_checked_counts                         |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_ascend_full_slab                              |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                              | test_repeat_interleave_wide_slices                                   |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as                                                       |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_                                                      |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_non_broadcastable                                     |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as__non_broadcastable                                    |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_empty                                                 |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_non_contiguous                                        |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_non_contiguous_template                               |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_spec_shapes                                           |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as__spec_shapes                                          |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_non_broadcast_spec_dtype                              |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_empty_spec_dtype                                      |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_non_contiguous_spec_dtype                             |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as_spec_model_shapes                                     |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as__spec_model_shapes                                    |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                      | test_resize_as__valid_numel_spec                                     |      0 |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                  | test_rowwise_prune                                                   |      0 |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                  | test_rowwise_prune_all_kept                                          |      0 |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                  | test_rowwise_prune_none_kept                                         |      0 |      1 |       0 |        1 |
| tests/test_rsub.py                                           | test_rsub_tensor                                                     |      0 |      1 |       0 |        1 |
| tests/test_rsub.py                                           | test_rsub_scalar                                                     |      0 |      1 |       0 |        1 |
| tests/test_rsub.py                                           | test_rsub_backward_registered_dispatch                               |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py      | test_scaled_dot_product_attention_math_for_mps                       |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py      | test_scaled_dot_product_attention_math_for_mps_all_negative_logits   |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py      | test_scaled_dot_product_attention_math_for_mps_weights_match_output  |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_src                                                     |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_add_                                                    |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_add_2d_noncontiguous                                    |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_add                                                     |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_add_2d                                                  |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_src_                                                    |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_strided_source_last_index                               |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_ascend_checked_fallback_tail                            |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_cloned_stride_is_independent                            |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_add_updates_original_nonlast_dimension                  |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_add_nd_owner_layout                                     |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_add_nd_owner_zero_sign                                  |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_reduce_add_fp16_rounds_once                             |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_empty_is_identity                                       |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_empty_int32_public                                      |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_mixed_scalar_layouts                                    |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_lazy_negative                                           |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_lazy_negative_gradient                                  |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_integer_negative_view                                   |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_negative_index_backward                                 |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_add_dense_last_axis_updates_original                    |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_offset_tail                                             |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_add_unit_extents                                        |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_add_repeated_rows                                       |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_backward_saved_index_tail                               |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_registered_logical_sign                                 |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_registered_gradient_sign                                |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                        | test_scatter_overwrite_padded_gradient                               |      0 |      1 |       0 |        1 |
| tests/test_select_backward.py                                | test_select_backward                                                 |      0 |      1 |       0 |        1 |
| tests/test_select_backward.py                                | test_select_backward_non_contiguous                                  |      0 |      1 |       0 |        1 |
| tests/test_select_backward.py                                | test_select_backward_small_and_edge                                  |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign                                                            |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out                                                        |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_                                                           |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__noncontiguous                                             |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__preserves_view_storage                                    |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__all_16bit_values                                          |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__fp32_wave_storage                                         |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__sparse_matrix_window                                      |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__small_bf16_encodings                                      |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__leaf_rejected_before_write                                |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__protected_view                                            |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__nonleaf_view_gradient                                     |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__direct_autograd                                           |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__direct_boundaries                                         |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__inference_guard                                           |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__persistent_offset                                         |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign__aligned_pipeline_tail                                     |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_special_values                                             |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_noncontiguous                                              |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_noncontiguous                                          |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_resizes_empty_tensor                                   |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_empty                                                      |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_rejects_complex                                            |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_special_values                                         |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_int64_extremes                                  |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_dynamic_shapes                                  |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_strides_and_alias                               |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_dense_alias                                     |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_rejects_partial_overlap                         |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_narrow_strides                                  |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_2d_tiles                                        |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_negative_view_signed_zero                       |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_sliced_storage                                  |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_rejects_expanded_output                         |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_rejects_overlap_before_resize                   |      0 |      1 |       0 |        1 |
| tests/test_sign.py                                           | test_sign_out_ascend_resize_shared_storage                           |      0 |      1 |       0 |        1 |
| tests/test_sinh.py                                           | test_sinh                                                            |      0 |      1 |       0 |        1 |
| tests/test_sinh.py                                           | test_sinh_large_values                                               |      0 |      1 |       0 |        1 |
| tests/test_sinh.py                                           | test_sinh_                                                           |      0 |      1 |       0 |        1 |
| tests/test_sinh.py                                           | test_sinh_spec_float                                                 |      0 |      1 |       0 |        1 |
| tests/test_sinh.py                                           | test_sinh_spec_int_promote                                           |      0 |      1 |       0 |        1 |
| tests/test_sinh.py                                           | test_sinh__spec                                                      |      0 |      1 |       0 |        1 |
| tests/test_sinh.py                                           | test_sinh_special_values                                             |      0 |      1 |       0 |        1 |
| tests/test_sinh.py                                           | test_sinh_scalar_params                                              |      0 |      1 |       0 |        1 |
| tests/test_sinh.py                                           | test_sinh_int_extreme_values                                         |      0 |      1 |       0 |        1 |
| TOTAL                                                        |                                                                      |    512 |    115 |     122 |      749 |
|                       filepath                       |                            function                            | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | -------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_slow_conv_dilated3d_backward.py           | test_slow_conv_dilated3d_backward                              |      1 |       0 |        1 |
| tests/test_softplus.py                               | test_softplus                                                  |      1 |       0 |        1 |
| tests/test_softplus.py                               | test_softplus_backward                                         |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py               | test_sparse_bsr_tensor_unsafe                                  |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py               | test_sparse_bsr_tensor_unsafe_dtype                            |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py               | test_sparse_bsr_tensor_unsafe_skips_index_validation           |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl                                     |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_selector                            |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_dense_noncontiguous                 |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_strided_self                |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_shape_mismatch              |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_unknown_reduce              |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_prod                        |      1 |       0 |        1 |
| tests/test_special_erfinv.py                         | test_special_erfinv                                            |      1 |       0 |        1 |
| tests/test_special_erfinv.py                         | test_special_erfinv_out                                        |      1 |       0 |        1 |
| tests/test_special_erfinv.py                         | test_special_erfinv_                                           |      1 |       0 |        1 |
| tests/test_special_i1.py                             | test_special_i1                                                |      1 |       0 |        1 |
| tests/test_special_i1.py                             | test_special_i1_out                                            |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit                                             |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out                                         |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_eps_none                                    |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_extreme_values                              |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_nan_input                                   |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_inf_input                                   |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_of_range                                |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_eps_none                                |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_out_of_range                            |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_extreme_values                          |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_nan_input                               |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_inf_input                               |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t                    |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t_scalar_n           |      1 |       0 |        1 |
| tests/test_special_zeta_backward.py                  | test_special_zeta_backward                                     |      1 |       0 |        1 |
| tests/test_special_zeta_backward.py                  | test_special_zeta_backward_non_contiguous                      |      1 |       0 |        1 |
| tests/test_special_zeta_backward.py                  | test_special_zeta_backward_torch_dispatch_q_only               |      1 |       0 |        1 |
| tests/test_special_zeta_backward.py                  | test_special_zeta_backward_s_not_implemented                   |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward                                              |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_alpha                                        |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_needs_input_grad                             |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_real_scalar                                  |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_complex_conjugate_semantics                  |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_registered_dispatch                          |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_cpu_isolation_while_enabled                  |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy                                           |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy_out                                       |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy_edge_shapes                               |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy_rejects_3d_and_above                      |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy_out_edge_shapes                           |      1 |       0 |        1 |
| tests/test_tensor_wrapper.py                         | test_typed_pointer_as_is                                       |      1 |       0 |        1 |
| tests/test_tensor_wrapper.py                         | test_strided_buffer_slice                                      |      1 |       0 |        1 |
| tests/test_tile.py                                   | test_tile                                                      |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_1d                                            |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_same_shape                                    |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_dim                                           |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_non_contiguous                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_broadcasting                                  |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_mismatched_length                             |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_invalid_dim                                   |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_empty_dim_skips_length_check                  |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_zero_size                                     |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_mixed_dtype                                   |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_y_broadcasting                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_pair_broadcasting                             |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward_empty                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_registered                                    |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide                                               |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_broadcast_singleton_axis                      |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_inplace_router_normalization                  |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_                                              |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_out                                           |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_scalar                                 |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_scalar_                                |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_scalar_tensor                                 |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_dispatch                               |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_inplace_dispatch                       |      1 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform_                                                  |      1 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform                                                   |      1 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform_rejects_inverted_interval                         |      1 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform_upper_bound_zero                                  |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_vjp                                                       |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_registered_forward_backward                               |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_broadcast_integer_indices                                 |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_index_autograd                                            |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_backward_bounds_atomic_writes                             |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_cpu_index_and_input_version                               |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_registered_unsafe_index_gradient                          |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py                  | test_upsample_bicubic2d_aa_backward                            |      1 |       0 |        1 |
| tests/test_upsample_nearest1d.py                     | test_upsample_nearest1d                                        |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py     | test_value_selecting_reduction_backward                        |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py     | test_value_selecting_reduction_backward_max_dim                |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py     | test_value_selecting_reduction_backward_min_dim                |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward                                             |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_stride2                                     |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_noncontiguous                               |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_odd_sizes                                   |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_empty                                       |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_rejects_shape_mismatch                      |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_rejects_non_scalar_grad                     |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_forward_backward_reaches_gems                        |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_keeps_cpu_autograd                          |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self                                                |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_scalar                                         |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_scalar_other                                   |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_out                                            |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_out_cross_device                               |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_strided_storage                   |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_boundaries                        |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_scalar                            |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_overlapping_output_rejected       |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_graph_reloads_inputs              |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_invalid_broadcast_raises_runtime_error              |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_uncoalesced_coo                     |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_duplicate_columns                   |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_unsorted_columns                    |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_nonfinite_other                     |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_block_layouts               |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py                      | test_special_bessel_y1                                         |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py                      | test_special_bessel_y1_small_int                               |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py                      | test_special_bessel_y1_rejects_fp8                             |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py      | test_stage_deepseek_v4_mega_moe_inputs_accuracy                |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py      | test_stage_deepseek_v4_mega_moe_inputs_rejects_bad_hidden_size |      0 |       1 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_complex_scalar                               |      0 |       1 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy_edge_shapes_fp8                           |      0 |       1 |        1 |
| tests/test_tensor_wrapper.py                         | test_typed_pointer                                             |      0 |       1 |        1 |
| tests/test_tensor_wrapper.py                         | test_typed_pointer_reinterpret_with_offset                     |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_fp64                                          |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_complex                                       |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_complex_mixed                                 |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward                                      |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward_single_point                         |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_registered_complex                            |      0 |       1 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_complex                                     |      0 |       1 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_forward_backward_complex_reaches_gems                |      0 |       1 |        1 |
| TOTAL                                                |                                                                |    111 |      22 |      133 |
