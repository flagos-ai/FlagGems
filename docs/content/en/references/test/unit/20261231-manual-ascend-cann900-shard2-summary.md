|                           filepath                            |                                  function                                   | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------------------- | --------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_runtime.py                                | tests/ppu/test_gemm_runtime.py                                              |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_linalg_svd_backward_kunlunxin.py         | test_accuracy_linalg_svd_backward_kunlunxin_tile_limit                      |      0 |      0 |       1 |        1 |
| tests/test_attention_mask_broadcast.py                        | test_attention_mask_broadcast                                               |      0 |      0 |       1 |        1 |
| tests/test_attention_mask_broadcast.py                        | test_attention_mask_broadcast_graph                                         |      0 |      0 |       1 |        1 |
| tests/test_bernoulli_backward.py                              | test_backward_uses_gems_compute                                             |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                             | test_bmm_w8a8_fp8                                                           |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                             | test_bmm_w8a8_fp8_channel_panel_cancellation                                |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                             | test_bmm_w8a8_fp8_channel_graph                                             |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                             | test_bmm_w8a8_fp8_channel_layouts                                           |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                             | test_bmm_w8a8_fp8_large_stride                                              |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                             | test_bmm_w8a8_fp8_dispatch_graph                                            |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                             | test_bmm_w8a8_fp8_empty_channel                                             |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                             | test_mthreads_bmm_large_batch_routes_to_flattened_fma                       |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                             | test_hopper_attention_product                                               |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                             | test_hopper_shared_projection                                               |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                             | test_bmm_large_batch_stride                                                 |      0 |      0 |       1 |        1 |
| tests/test_cast_Half.py                                       | test_cast_Half_complex_layout                                               |      0 |      0 |       1 |        1 |
| tests/test_cast_Half.py                                       | test_cast_Half_complex_noncontiguous_grad                                   |      0 |      0 |       1 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip_fp8                                                      |      0 |      0 |       1 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip__fp8                                                     |      0 |      0 |       1 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_fp64_precision                                    |      0 |      0 |       1 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_64bit_address                                     |      0 |      0 |       1 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_repeated_input_alias                              |      0 |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py                       | test_cudnn_batch_norm_backward                                              |      0 |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py                       | test_cudnn_batch_norm_backward_fp64_split                                   |      0 |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                        | test_flash_attention_backward_native_dropout                                |      0 |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                        | test_scaled_dot_product_cudnn_attention_backward_dense_empty_cumseq         |      0 |      0 |       1 |        1 |
| tests/test_full.py                                            | test_full_float64_preserves_scalar_bits                                     |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                             | test_hardshrink_backward                                                    |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                             | test_hardshrink_backward_special_values                                     |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                       | test_index_put__large_n_grid                                                |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                       | test_index_put__large_strided_offset                                        |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                       | test_index_put__bf16_strided_boundary                                       |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                       | test_kunlun_index_put_ordered_duplicate_strided_slices                      |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                       | test_kunlun_index_put_empty_slice_no_fast_launch                            |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                       | test_kunlun_integer_bounds_preserve_legal_edges                             |      0 |      0 |       1 |        1 |
| tests/test_isposinf.py                                        | test_isposinf_fp8                                                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_metax_native_layer_norm_dispatch                                       |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_metax_native_layer_norm_neg_view                                       |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_native_layer_norm_mthreads_outlier_mean                                |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_backward_mthreads_vendor_dispatch                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_statistics_dtype_matches_aten                               |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layernorm_contract                                                     |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layernorm_strides                                                      |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layernorm_special_values                                               |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layernorm_real_shape                                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layernorm_errors                                                       |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layernorm_exact_segments                                               |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layernorm_core_shapes                                                  |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layernorm_large_normalized_extents                                     |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_saved_statistics_backward                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_native_layer_norm_fp32_statistics                                      |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_nvidia_paths                                                |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_fp32_affine_noncontiguous                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_empty_rows                                                  |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_operator_contract_layer_norm_fp64                                      |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                      | test_operator_contract_layer_norm_fp64_backward                             |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_residual_f64                                                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_no_tle_fallback                                                        |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_dtype_and_endpoints                           |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_cpu_allocation_options                        |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_default_and_meta_device                       |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_invalid_zero_endpoints                        |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_existing_step_rejection                       |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_no_fill_launch_and_fresh_output               |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_endpoints                                |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_endpoint_rank_validation                 |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_allocation_options                       |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_sparse_layout_rejected                   |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4                                            |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4_nonfinite                                  |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4_stable_lu                                  |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4_pathological                               |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_rejects_complex                                                 |      0 |      0 |       1 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_complex                                                 |      0 |      0 |       1 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_conjugate_view                                          |      0 |      0 |       1 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_neg_view                                                |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_rejects_mismatched_k_before_launch                       |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_valid_dimensions_match_reference                         |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_matches_fp64_and_keeps_default_configs                   |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_registered_aten_path                                     |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_tuned_linear_capture_and_two_replays                                   |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_parameter_metadata_and_values_preserved                                |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_selection_exclusion_branches                                    |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_selection_metadata_rejections                                          |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_tuned_numerical_boundaries                                             |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_tuned_nonfinite_inputs                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8.py                                         | test_mm_w8a8_mthreads_long_k_tail                                           |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8.py                                         | test_mm_w8a8_mthreads_long_k_fp32                                           |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_nondefault_stream                                                      |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_neg_graph_operator_registration                                        |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_neg_compiled_cuda_graph_replays_new_values                             |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_neg_nan_payloads_and_signaling_bits                                    |      0 |      0 |       1 |        1 |
| tests/test_normal_backward.py                                 | test_nondefault_stream                                                      |      0 |      0 |       1 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_lazy_conj_bit_forwarded                                        |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_int64_index                                           |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multiprocess                                     |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_tensor_tensor                                      |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_tensor_scalar                                      |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_broadcast                                          |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_mixed_real_complex                                 |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_tensor_tensor                                            |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_tensor_scalar                                            |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_broadcast                                                |      0 |      0 |       1 |        1 |
| tests/test_real.py                                            | test_real_autograd_view_relation                                            |      0 |      0 |       1 |        1 |
| tests/test_real.py                                            | test_real_conjugate_nonleaf_inplace_view_replay                             |      0 |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_projection_k_chunks                                           |      0 |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_projection_edges                                              |      0 |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_chunked_multilayer                                            |      0 |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_noncontiguous_input                                           |      0 |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_noncontiguous_bias                                            |      0 |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_kunlunxin_dropout_kernel                                      |      0 |      0 |       1 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_current_stream_and_hooks                                      |      0 |      0 |       1 |        1 |
| tests/core/test_benchmark_recording.py                        | test_supported_timings_survive_partial_skips                                |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                        | test_later_parameter_cannot_hide_failure                                    |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                        | test_teardown_failure_overrides_successful_call                             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                        | test_all_skipped_parameters_remain_skipped                                  |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                        | test_reference_only_reporting_is_unchanged                                  |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                        | test_recording_disabled_leaves_results_untouched                            |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                           | test_comparison_preserves_values_and_metadata                               |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                           | test_comparison_observes_view_values_without_mutation                       |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                           | test_comparison_rejects_changed_values                                      |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                           | test_comparison_rejects_wrong_shape                                         |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                           | test_comparison_rejects_wrong_dtype                                         |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                           | test_comparison_rejects_wrong_device                                        |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                           | test_comparison_allows_host_only_contracts                                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py     | test_official_triton_replay_uses_fixed_retry_count                          |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py     | test_official_triton_vendor_backend_uses_graph_replay                       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py     | test_official_triton_unsupported_replay_falls_back_to_event                 |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                        | test_fused_rms_norm_legal_tile_boundary_forward_backward                    |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                        | test_fused_rms_norm_empty_forward_backward                                  |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                        | test_ascend_fused_rms_norm_wide_bounded                                     |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                        | test_fused_rms_norm_negative_view                                           |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                        | test__saturate_weight_to_fp16                                               |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                        | test__saturate_weight_to_fp16_extreme_values                                |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                        | test__saturate_weight_to_fp16_boundary                                      |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                        | test__saturate_weight_to_fp16_nan                                           |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                                  | test_gems_log_prefix                                                        |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                                  | test_gems_log_logger                                                        |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool3d_backward.py                    | test_adaptive_avg_pool3d_backward_grad_input                                |      1 |      0 |       0 |        1 |
| tests/test_add_relu_.py                                       | test_add_relu__tensor                                                       |      1 |      0 |       0 |        1 |
| tests/test_addmm_.py                                          | test_addmm_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                      | test_alias_copy                                                             |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                      | test_alias_copy_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                      | test_alias_copy_out_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                      | test_alias_copy_out_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                      | test_alias_copy_low_precision                                               |      1 |      0 |       0 |        1 |
| tests/test_and_scalar.py                                      | test_and_scalar_bool                                                        |      1 |      0 |       0 |        1 |
| tests/test_and_scalar.py                                      | test_and_scalar_int                                                         |      1 |      0 |       0 |        1 |
| tests/test_and_scalar.py                                      | test_and_scalar_dtype_boundary_scalars                                      |      1 |      0 |       0 |        1 |
| tests/test_and_scalar.py                                      | test_and_scalar_uniform_input                                               |      1 |      0 |       0 |        1 |
| tests/test_arccosh_.py                                        | test_arccosh_                                                               |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                                        | test_argwhere                                                               |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                                        | test_argwhere_edge_shapes                                                   |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                                        | test_argwhere_special_inputs                                                |      1 |      0 |       0 |        1 |
| tests/test_assert_async.py                                    | test_assert_async                                                           |      1 |      0 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                        | test_attention_mask_broadcast_gqa                                           |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_elemt.py                                | test_batch_norm_elemt                                                       |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward.py                              | test_bernoulli_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward.py                              | test_backward_real_dispatch                                                 |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward.py                              | test_bernoulli_zero_vjp_does_not_read_upstream                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                              | test_bitwise_and_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                              | test_bitwise_and_scalar_                                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                               | test_bitwise_or_tensor                                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                               | test_bitwise_or_tensor_                                                     |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                             | test_bmm                                                                    |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                             | test_bmm_out                                                                |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                             | test_bmm_empty_dimensions                                                   |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                             | test_bmm_out_empty_dimensions                                               |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                             | test_bmm_empty_dimensions_reject_mismatch                                   |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                             | test_bmm_empty_inner_dimension                                              |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                             | test_bmm_out_preserves_selected_storage                                     |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                             | test_bmm_rejects_out_of_incompatible_dtype                                  |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                             | test_bmm_launch_grid_above_z_limit                                          |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                             | test_bmm_preserves_backend_keyword_arguments                                |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                             | test_bmm_empty_expanded_output                                              |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                       | test_cast_Half                                                              |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                       | test_cast_Half_strided                                                      |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                       | test_cast_Half_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                       | test_cast_Half_autograd                                                     |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                   | test_ceil_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                   | test_backward_real_dispatch                                                 |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                   | test_backward_uses_gems_compute                                             |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                   | test_zero_backward_results_are_independent                                  |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                   | test_zero_backward_accumulates_into_existing_leaf_grad                      |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                   | test_zero_backward_cached_launch_uses_forward_stream                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                           | test_cholesky_solve_helper                                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                           | test_cholesky_solve_helper_layouts                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                           | test_cholesky_solve_helper_batch_strides                                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                           | test_cholesky_solve_helper_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip                                                          |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip_                                                         |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip_low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip__low_precision                                           |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip_value_ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip__value_ranges                                            |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip_value_ranges_byte                                        |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip_scalar_conversion                                        |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip_dtype_extremes                                           |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                            | test_accuracy_clip_nan_propagation                                          |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                    | test_combinations                                                           |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                    | test_combinations_int_bool                                                  |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                    | test_combinations_row_order                                                 |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                    | test_combinations_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                    | test_combinations_nan_inf                                                   |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                    | test_combinations_default_arguments                                         |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                    | test_combinations_rejects_negative_r                                        |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                    | test_combinations_rejects_non_1d                                            |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                        | test_constant_pad_nd_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                        | test_constant_pad_nd_backward_reference_grad_values                         |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                        | test_conv_tbc                                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                        | test_conv_tbc_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_layout                                            |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_empty_batch                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_empty_channel                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_invalid                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_deterministic                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_out                                               |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_large_reduction                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_out_strided                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_out_input_alias                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_invalid_tensors                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_spatial_boundaries                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_channel_tiles                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_large_dilation                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_fresh_buffers                                     |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign                                                               |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign_byte                                                          |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign_value_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign_out_value_ranges                                              |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign__value_ranges                                                 |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign_params                                                        |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign_out_params                                                    |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign__params                                                       |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                           | test_cross                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                           | test_cross_default_dim                                                      |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                           | test_cross_noncontiguous_input_and_out                                      |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                           | test_cross_rejects_different_input_ranks                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                       | test_cudnn_batch_norm_backward_multi_tile                                   |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                         | test_cumprod                                                                |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                         | test_cumprod_dtype                                                          |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                         | test_cumprod_low_precision_multitile                                        |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                         | test_cumprod_inplace                                                        |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                         | test_cumprod_inplace_long_row_int16                                         |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                         | test_cumprod_inplace_low_precision_multitile                                |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                         | test_cumprod_inplace_non_contiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                         | test_cumprod_inplace_non_contiguous_tile_boundary                           |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                         | test_cumprod_inplace_dtype_mismatch                                         |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                         | test_cumprod_inplace_bool_unsupported                                       |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                         | test_cumprod_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                     | test_accuracy_detach_copy                                                   |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                     | test_accuracy_detach_copy_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                     | test_accuracy_detach_copy_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                     | test_accuracy_detach_copy_empty_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                     | test_accuracy_detach_copy_zero_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                     | test_accuracy_detach_copy_single_element                                    |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                     | test_accuracy_detach_copy_autograd_contract                                 |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                     | test_accuracy_detach_copy_dispatch_stability                                |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                     | test_accuracy_detach_copy_neg_view                                          |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                         | test_digamma                                                                |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                         | test_digamma_byte                                                           |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                         | test_digamma_int_rejects_inplace                                            |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                         | test_digamma_value_ranges                                                   |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                         | test_digamma_params                                                         |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                         | test_digamma_broadcast                                                      |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                    | test_div_backward                                                           |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                    | test_div_backward_functional                                                |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                    | test_div_backward_negative_denominator                                      |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                    | test_div_backward_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                    | test_div_backward_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                    | test_div_backward_zero_denominator                                          |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                    | test_div_backward_use_gems_entry                                            |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                       | test_dunder_or                                                              |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                       | test_dunder_or_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py       | test_embedding_bag_per_sample_weights_backward                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py       | test_embedding_bag_per_sample_weights_backward_dynamic                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py       | test_embedding_bag_per_sample_weights_backward_sum_only                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py       | test_embedding_bag_per_sample_weights_backward_cached_runtime_shape         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py       | test_embedding_bag_per_sample_weights_backward_negative_views               |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                              | test_eq                                                                     |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                              | test_eq_scalar                                                              |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                              | test_eq_integer_precision                                                   |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                              | test_eq_scalar_integer_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                              | test_eq_scalar_float_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                              | test_eq_range                                                               |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                              | test_eq_special_values                                                      |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                              | test_eq_scalar_range                                                        |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                              | test_eq_scalar_wrapped_number                                               |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                              | test_eq_scalar_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                     | test_expand_copy                                                            |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                     | test_expand_copy_same_shape                                                 |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                     | test_expand_copy_spec_targets                                               |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                     | test_expand_copy_empty_target                                               |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                     | test_expand_copy_rejects_invalid_targets                                    |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                     | test_expand_copy_noncontiguous_input                                        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py                | test_accuracy_fake_quantize_per_channel_affine                              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py                | test_accuracy_fake_quantize_per_channel_affine_multi_dim                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py                | test_accuracy_fake_quantize_per_channel_affine_half_to_even                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py                | test_accuracy_fake_quantize_per_channel_affine_empty                        |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                          | test_feature_alpha_dropout_                                                 |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                          | test_feature_alpha_dropout__identity                                        |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                          | test_feature_alpha_dropout__p_one_special_values                            |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                          | test_feature_alpha_dropout__p_one_strided                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                          | test_feature_alpha_dropout__empty_returns_input                             |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                          | test_feature_alpha_dropout__noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                          | test_feature_alpha_dropout__invalid_probability                             |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                          | test_feature_alpha_dropout__requires_two_dimensions                         |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                        | test_flash_attention_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                        | test_flash_attention_backward_dim_sweep                                     |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                        | test_flash_attention_backward_cpu_oracle                                    |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                        | test_flash_attention_backward_saved_state_arithmetic_range                  |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                        | test_flash_attention_backward_empty_gems_cpu_oracle                         |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                        | test_scaled_dot_product_cudnn_attention_backward                            |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                        | test_efficient_attention_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                        | test_scaled_dot_product_efficient_attention_backward                        |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                        | test_scaled_dot_product_flash_attention_backward                            |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                            | test_fmax                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                            | test_fmax_with_nan                                                          |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                            | test_fmax_out                                                               |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                            | test_fmax_range                                                             |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                            | test_fmax_broadcast                                                         |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                            | test_fmax_nan_injection_grid                                                |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                            | test_fmax_special_values                                                    |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                            | test_fmax_out_range                                                         |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                            | test_fmax_out_broadcast                                                     |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                            | test_fmax_out_strided                                                       |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                            | test_fmax_empty_and_zero_dim                                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_sign_special_values.py                     | test_sign_special_values                                                    |      1 |      0 |       0 |        1 |
| tests/test_full.py                                            | test_full                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py     | test_q_path                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py     | test_kv_path                                                                |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py     | test_combined                                                               |      1 |      0 |       0 |        1 |
| tests/test_gather_block_quantized.py                          | test_gather_block_quantized                                                 |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                         | test_greater                                                                |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                         | test_greater_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                         | test_greater_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                         | test_greater_scalar_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                  | test_grouped_matmul_accuracy                                                |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                  | test_grouped_matmul_large_weight_offset                                     |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                  | test_grouped_matmul_core_api                                                |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                  | test_grouped_matmul_invalid_core_limit                                      |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                  | test_grouped_matmul_core_api_unavailable                                    |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                  | test_grouped_matmul_group_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                  | test_grouped_matmul_rejects_invalid_group_list_type                         |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                  | test_grouped_matmul_rejects_invalid_metadata                                |      1 |      0 |       0 |        1 |
| tests/test_hardshrink_backward.py                             | test_hardshrink_backward_grad_input                                         |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                | test_accuracy_has_compatible_shallow_copy_type                              |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                | test_accuracy_has_compatible_shallow_copy_type_dense_family                 |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                | test_accuracy_has_compatible_shallow_copy_type_sparse_family                |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                | test_accuracy_has_compatible_shallow_copy_type_opaque                       |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                | test_accuracy_has_compatible_shallow_copy_type_cross_family                 |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                     | test_histogramdd_basic                                                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                     | test_histogramdd_with_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                     | test_histogramdd_density                                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                     | test_histogramdd_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                     | test_histogramdd_degenerate_range                                           |      1 |      0 |       0 |        1 |
| tests/test_hypot.py                                           | test_hypot                                                                  |      1 |      0 |       0 |        1 |
| tests/test_hypot.py                                           | test_hypot_out                                                              |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                        | test_special_gammaincc                                                      |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                        | test_igammac_                                                               |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_acc_false                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_acc_true                                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put__acc_false                                                   |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put__acc_true                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_error_all_none                                               |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put__error_all_none                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_mixed_none_and_tensor                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put__logical_grid_is_capped_and_stride_covers_all_tiles          |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_mthreads_index_put__generated_kernel_widens_offsets_and_caps_grid      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put__single_element_index                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_backward_single_grad_operand                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_row_backward_contract                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_boolean_coordinate_views                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_checked_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_short_joint_scalar_accumulate                                |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_scalar_mask_inplace_preserves_storage                           |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_duplicate_accumulate                                         |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_accepts_expanded_input_without_mutation                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_expanded_short_rows                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_expanded_short_row_autograd                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_overlap_guard_precedes_prepare                               |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_expanded_leading_bool_rows                                   |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_boolean_normalized_once_public                               |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_disjoint_values_shared_storage_public                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put__empty_selection_noop                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put__negative_index_wraps                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put__half_accumulate_duplicates                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_mask_overwrite_partial_tile                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_half_accumulate_row_broadcast                                |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_complete_row_tail                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_narrow_owner_accumulate                               |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_narrow_owner_vjp                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_scalar_slices                                         |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_scalar_slice_vjp                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_mask_accumulate                                       |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_mask_accumulate_vjp                                   |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_mixed_nonleading_slice                                |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_mixed_nonleading_slice_vjp                            |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_paired_overwrite                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_shared_coordinates                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_paired_overwrite_vjp                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_point_accumulate                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_point_accumulate_vjp                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_mixed_index_gradients                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_negative_view                                                |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_zero_extent_prefix_mask                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_two_row_updates_preserve_precision_and_layout                |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_scalar_mask_overlap                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_nonleading_mask_gradient                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_index_put_broadcast_accumulation_workspace                             |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_row_grid_limit                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                       | test_ascend_index_put_repeated_mixed_updates                                |      1 |      0 |       0 |        1 |
| tests/test_instance_norm.py                                   | test_instance_norm                                                          |      1 |      0 |       0 |        1 |
| tests/test_instance_norm.py                                   | test_instance_norm_running_var_recovery                                     |      1 |      0 |       0 |        1 |
| tests/test_instance_norm.py                                   | test_instance_norm_running_var_non_negative                                 |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                      | test_is_nonzero                                                             |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                      | test_is_nonzero_exception                                                   |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                        | test_isposinf                                                               |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                        | test_isposinf_int                                                           |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_native_layer_norm                                                      |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm                                                             |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_fp32_affine                                                 |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_native_layer_norm_statistics                                           |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_backward_large_m                                            |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_backward_output_mask                                        |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_backward_from_forward                                       |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_direct_empty_statistics                                     |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_operator_contract_layer_norm_empty_statistics                          |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_operator_contract_layer_norm_fp32_forward_backward                     |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_operator_contract_layer_norm_narrow_fp32_rows                          |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_backward_empty_affine_contract                              |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                      | test_layer_norm_negative_view                                               |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal                                                             |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_byte                                                        |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_byte                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_float_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_int_range                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_same_value_extremes                                         |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_float_range                                          |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_int_range                                            |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_float_params                                         |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_int_params                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                 | test_linalg_cholesky                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                 | test_linalg_cholesky_upper                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                 | test_linalg_cholesky_batch                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_batched                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_partial_grads                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_fewer_reflectors                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_noncontiguous                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_single_reflector                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_empty                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward_matches_native                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward_forward_unchanged                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_common                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_large                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_out_parameter                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_linalg_matrix_power_out                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_out_missing_raises                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_invalid_shape_rejected                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_lower_left                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_upper_left                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_right                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_unitriangular                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_batched                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_batched_multiblock                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_grid_above_core_count                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_linalg_solve_triangular_out                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_empty                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_large_n_f64                                                            |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                        | test_linspace                                                               |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                     | test_log_normal_                                                            |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                     | test_log_normal__empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_positive_definite                                               |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_batch                                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_negative_and_singular                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_tiny_nonzero_pivots                                             |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_noncontiguous_and_exported_api                                  |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_ascend_pivot_signs                                              |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_rejects_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_errors                                                          |      1 |      0 |       0 |        1 |
| tests/test_logspace.py                                        | test_logspace                                                               |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_int                                                     |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_2d                                                              |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_3d                                                              |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_rank_cases                                                      |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_noncontiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_large_k                                                         |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_mismatched_dtype                                                |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_incompatible_shapes                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_scalar_operand                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_integral_input                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_registered_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_grad                                                            |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_resizes_buffer                                              |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_rank_cases                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_wrong_dtype                                                 |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                      | test_max_pool1d                                                             |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                      | test_max_pool1d_default_stride                                              |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                               | test_mse_loss_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                               | test_mse_loss_backward_scalar_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_mvlgamma_.py                                       | test_special_multigammaln                                                   |      1 |      0 |       0 |        1 |
| tests/test_mvlgamma_.py                                       | test_mvlgamma_                                                              |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward_masks.py                | test_batch_norm_backward_stats_and_output_mask                              |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_backward                                                               |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_dispatch_and_compute                                                   |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_saved_hooks_and_fresh_data                                             |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_negative_contiguous_gradients_with_storage_offsets                     |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_forward_and_backward_match_native_zero_sign_and_nan_bits               |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_backward_has_gradient_with_respect_to_incoming_gradient                |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_fake_tensor_never_reads_storage                                    |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_functionalization_preserves_inplace_update                         |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_direct_meta_metadata_and_gradient                                  |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_graph_keeps_higher_order_gradient                                  |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_without_block_pointer_api                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                  | test_nested_tensor_from_tensor_list                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                  | test_dispatch_reaches_gems_impl                                             |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py                | test_new_zeros_with_same_feature_meta                                       |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py                | test_new_zeros_with_same_feature_meta_invalid_batch_dims                    |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_coo_plain                                                          |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_coo_hybrid                                                         |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_matches_values_formula                                             |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_empty                                                              |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_single_entry                                                       |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_uncoalesced                                                        |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_zero_values_still_count                                            |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_layouts                                                 |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_batched                                                 |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_zero_nnz                                                |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_dense_raises                                                       |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_dispatch_stability                                                 |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_backward                                                               |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_dispatch_and_compute                                                   |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_saved_hooks_and_fresh_data                                             |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradient_ownership                                                |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_tensor_parameter_dtype_and_zero_derivative                             |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_mixed_tensor_parameter_output_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_derivatives_are_fresh_and_outputs_do_not_alias                    |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradients_have_dense_writable_storage                             |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_inference_does_not_prepare_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradients_on_active_backend_stream                                |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_normal_input_mutation                                                  |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T                                                                |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_shares_storage                                                 |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_low_rank_distinct_object                                       |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_strided_and_expanded                                           |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_autograd                                                       |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_rejects_non_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_outer.py                                           | test_outer                                                                  |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_registers_operators_to_torch_ops_namespace                             |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_idempotent_multiple_calls                                              |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_callable                                                  |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_with_clamp_callable                                       |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_rms_norm_callable                                                      |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_dtypes                                                    |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_shapes                                                    |      1 |      0 |       0 |        1 |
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
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_without_non_tensor_args                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_non_tensor_args                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multiple_outputs                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_broadcasting                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_broadcasting2                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_predefined_out                                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_some_predefined_out1                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_some_predefined_out2                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_bool_input_and_output                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer                                        |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_expand                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_different_stride_order                           |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_gsl                                                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_0d_task                                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_zero_sized_task_unary                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_zero_sized_task_binary                                |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multithread                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_real_inputs_bypass                                             |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_forward                                       |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_no_grad_with_grad_inputs                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_optional_affine                               |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_large_normalized_shape                        |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_noncontiguous_fallback                        |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_rejects_mismatched_metadata                   |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_rejects_mismatched_device                     |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_validates_normalized_shape                    |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward_optional_affine                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward_residual_only                        |      1 |      0 |       0 |        1 |
| tests/test_randint_like.py                                    | test_randint_like                                                           |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_uses_flag_gems_view_path                                          |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_complex_view_semantics                                            |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_noncontiguous_complex_view                                        |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_non_complex_returns_input                                         |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_float8_returns_input                                              |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_conjugate_view_version_tracking                                   |      1 |      0 |       0 |        1 |
| tests/test_reglu.py                                           | test_reglu                                                                  |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_output_dtype_mismatch                  |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_input_takes_input_options              |      1 |      0 |       0 |        1 |
| tests/test_resize_output.py                                   | test_resize_output                                                          |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_forward_modes                                                 |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_comprehensive_forward_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_large_hidden                                                  |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_dropout_one                                                   |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_data                                                          |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_data_dispatch                                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__custom_bounds                                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__inplace                                                         |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__training                                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_rwkv_ka_fusion.py                                  | test_accuracy_rwkv_kafusion                                                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable.py | test_scaled_dot_product_fused_attention_overrideable                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_vjp                                                                    |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_registered_forward_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_index_autograd                                                         |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_fresh_gradients                                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_saved_tensor_hook_layout                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_vjp                                                     |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_native_unsupported_gradient_shape                       |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_invalid_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_supplied_gradient                                              |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_repeated_destinations_vjp                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_indices                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_transposed_scatter_layout                                              |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_frozen_larger_source                                                   |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_shape                                                  |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter                                                         |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter_with_self_overlapping_input                             |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                        | test_copysign_broadcast                                                     |      0 |      1 |       0 |        1 |
| tests/test_eq.py                                              | test_eq_broadcast                                                           |      0 |      1 |       0 |        1 |
| TOTAL                                                         |                                                                             |    549 |      2 |     113 |      664 |
|                    filepath                     |                          function                           | passed | skipped | SUBTOTAL |
| ----------------------------------------------- | ----------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_signbit.py                           | test_signbit                                                |      1 |       0 |        1 |
| tests/test_signbit.py                           | test_signbit_out                                            |      1 |       0 |        1 |
| tests/test_skip_layer_norm.py                   | test_skip_layernorm                                         |      1 |       0 |        1 |
| tests/test_slow_conv_transpose2d_backward.py    | test_slow_conv_transpose2d_backward                         |      1 |       0 |        1 |
| tests/test_softshrink.py                        | test_softshrink                                             |      1 |       0 |        1 |
| tests/test_softshrink.py                        | test_softshrink_out                                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py   | test_sparse_compressed_tensor_unsafe                        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py   | test_sparse_compressed_tensor_unsafe_requires_layout        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py   | test_sparse_compressed_tensor_unsafe_skips_index_validation |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py              | test_sparse_sampled_addmm                                   |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py              | test_sparse_sampled_addmm_large                             |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py              | test_sparse_sampled_addmm_out                               |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u_guard_scalar            |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u_guard_tensor            |      1 |       0 |        1 |
| tests/test_special_expm1.py                     | test_accuracy_special_expm1                                 |      1 |       0 |        1 |
| tests/test_special_i1e.py                       | test_special_i1e                                            |      1 |       0 |        1 |
| tests/test_special_i1e.py                       | test_special_i1e_out                                        |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit                                          |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_out                                      |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_eps_none                                 |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_extreme_values                           |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_nan_input                                |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_inf_input                                |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_out_of_range                             |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_out_eps_none                             |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_out_out_of_range                         |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_out_extreme_values                       |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_out_nan_input                            |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_out_inf_input                            |      1 |       0 |        1 |
| tests/test_special_logit.py                     | test_special_logit_out_small_int_rejected                   |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py | test_special_scaled_modified_bessel_k1                      |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py | test_special_scaled_modified_bessel_k1_out                  |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py | test_special_scaled_modified_bessel_k1_edge_cases           |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py | test_special_scaled_modified_bessel_k1_small_int            |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_broadcast                                 |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_out                                       |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_tensor_scalar                             |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_tensor_scalar_out                         |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_scalar_tensor                             |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_scalar_tensor_out                         |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_special_values                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_numerical_regimes                         |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_negative_noninteger_q                     |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_integer_promotion                         |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_half_bfloat16_promotion                   |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_rejects_native_low_precision              |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_out_exact_alias                           |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_out_partial_overlap_rejected              |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_out_casts_after_float_compute             |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_q_gradient                                |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_x_gradient_is_not_implemented             |      1 |       0 |        1 |
| tests/test_sspaddmm.py                          | test_sspaddmm                                               |      1 |       0 |        1 |
| tests/test_sspaddmm.py                          | test_sspaddmm_out                                           |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_tensor_tensor                                      |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_alpha_one                                          |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_tensor_scalar                                      |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_tensor_tensor_                                     |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_alpha_one_                                         |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_tensor_scalar_                                     |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_scalar_tensor                                      |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_scalar_scalar                                      |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_cpu_0dim_tensor                                    |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub__cpu_0dim_tensor                                   |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_contract_rejects_integer_alpha_before_writes       |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_contract_uses_result_dtype_for_alpha               |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_contract_allows_only_cpu_scalars_across_devices    |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_contract_rejects_bool_subtraction                  |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_integral_alpha_range_before_writes                 |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_integral_alpha_range_boundary                      |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_integral_alpha_uses_promoted_dtype_for_inplace     |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_integral_alpha_scalar_abi_before_dispatch          |      1 |       0 |        1 |
| tests/test_sub.py                               | test_sub_inplace_cpu_scalar_destination_stays_on_cpu        |      1 |       0 |        1 |
| tests/test_sym_size.py                          | test_sym_size                                               |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                        | test_te_rmsnorm_fwd                                         |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                        | test_te_rmsnorm_fwd_n1                                      |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                        | test_te_rmsnorm_bwd                                         |      1 |       0 |        1 |
| tests/test_threshold_backward_.py               | test_threshold_backward_                                    |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy_complex                        |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy                                |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy_scalar                         |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy_non_contiguous                 |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy_same_dim_does_not_alias        |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_transpose_copy_invalid_dims                            |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy_float8                         |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward                                          |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_noncontiguous                            |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_empty                                    |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_rejects_low_rank                         |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_plan_uses_queried_sm_count               |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_registered_dispatch                      |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_keeps_cpu_autograd                       |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_grid_decomposition                       |      1 |       0 |        1 |
| tests/test_unfold_copy.py                       | test_unfold_copy                                            |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index                                           |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_with_none_and_tensor                      |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_error_bad_index_dtype                     |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_error_non_broadcastable_indices           |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_error_empty_indices                       |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_error_too_many_indices                    |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_non_contiguous_input                      |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_non_contiguous_input_with_none            |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_zero_dim_index_negative                   |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d.py                | test_upsample_bicubic2d                                     |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                 | test_upsample_linear1d_boundaries                           |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                 | test_upsample_linear1d_backward                             |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                 | test_upsample_linear1d_backward_bfloat16_cancellation       |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py     | test_upsample_trilinear3d_backward                          |      1 |       0 |        1 |
| tests/test_vdot.py                              | test_vdot                                                   |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_broadcast                               |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_large_reduction                         |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward                                         |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_closed_form                             |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_all_true_or_false                       |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_stride_zero_grad                        |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_zero_grad                               |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_empty                                   |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_rejects_non_bool_condition              |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_inplace_operand                         |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_forward_backward_reaches_gems                    |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_forward_only_condition_has_no_grad               |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_keeps_cpu_autograd                      |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_same_shape_stride_zero_operand_values   |      1 |       0 |        1 |
| tests/test_where_backward.py                    | test_where_backward_transposed_operand_values               |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py   | test_sparse_compressed_tensor_unsafe_dtype                  |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u                         |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u_small_int               |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u_rejects_fp8             |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u_tensor_n                |      0 |       1 |        1 |
| tests/test_special_logit.py                     | test_special_logit_out_float8                               |      0 |       1 |        1 |
| tests/test_sub.py                               | test_sub_complex_complex                                    |      0 |       1 |        1 |
| tests/test_sub.py                               | test_sub_complex_float_tensor                               |      0 |       1 |        1 |
| tests/test_sub.py                               | test_sub_complex_int_tensor                                 |      0 |       1 |        1 |
| tests/test_sub.py                               | test_sub_complex_int_scalar                                 |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                        | test_te_rmsnorm_fwd_vs_te                                   |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                        | test_te_rmsnorm_bwd_vs_te                                   |      0 |       1 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy_chunked_launch                 |      0 |       1 |        1 |
| tests/test_triu_backward.py                     | test_triu_empty_autograd_backward                           |      0 |       1 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_wired_into_autograd                      |      0 |       1 |        1 |
| tests/test_upsample_linear1d.py                 | test_upsample_linear1d                                      |      0 |       1 |        1 |
| TOTAL                                           |                                                             |    123 |      16 |      139 |
