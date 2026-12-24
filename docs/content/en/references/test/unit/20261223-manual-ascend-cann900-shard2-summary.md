|                             filepath                              |                                  function                                   | passed | failed | skipped | SUBTOTAL |
| ----------------------------------------------------------------- | --------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_row_mask_hint.py                              | tests/ppu/test_gemm_row_mask_hint.py                                        |      0 |      0 |       1 |        1 |
| tests/test_addbmm.py                                              | test_addbmm_backward_fused_kernel_count                                     |      0 |      0 |       1 |        1 |
| tests/test_cauchy_backward_.py                                    | test_zero_backward_cached_launch_uses_forward_stream                        |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                               | test_chalf_real                                                             |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                               | test_chalf_complex                                                          |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                               | test_chalf_real_low_precision                                               |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                               | test_chalf_real_value_ranges                                                |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                               | test_chalf_real_low_precision_value_ranges                                  |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                               | test_chalf_complex_value_ranges                                             |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                               | test_chalf_real_dtype_extremes                                              |      0 |      0 |       1 |        1 |
| tests/test_chalf.py                                               | test_chalf_real_memory_format                                               |      0 |      0 |       1 |        1 |
| tests/test_conj_copy.py                                           | test_conj_copy                                                              |      0 |      0 |       1 |        1 |
| tests/test_conj_copy.py                                           | test_conj_copy_out                                                          |      0 |      0 |       1 |        1 |
| tests/test_conj_copy.py                                           | test_conj_copy_with_conj_bit                                                |      0 |      0 |       1 |        1 |
| tests/test_cosine_similarity.py                                   | test_cosine_similarity_fp64                                                 |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward                                               |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_dropout_pos_rejected                          |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_dropout_neg_degrades_to_zero                  |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_scale                                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_attn_bias_shapes                              |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_dual_dim_bias                                 |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_onesided_cumseq_rejected                      |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_varlen_rejected                               |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_value_head_dim                                |      0 |      0 |       1 |        1 |
| tests/test_dstack.py                                              | test_dstack_mixed_real_complex                                              |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_hygon_alignment                                          |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_large_float64                                            |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_mthreads_launch                                          |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_iluvatar_max                                             |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_iluvatar_masked_indices                                  |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_flat                                            |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_shapes                                          |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_non_contiguous                                  |      0 |      0 |       1 |        1 |
| tests/test_heaviside_.py                                          | test_heaviside__unsupported_dtype                                           |      0 |      0 |       1 |        1 |
| tests/test_index_select.py                                        | test_evas_index_select_long_row_grid                                        |      0 |      0 |       1 |        1 |
| tests/test_kernel_utils.py                                        | test_prepared_launch_reuses_code_on_current_stream                          |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_underdetermined_blocked_fp64                              |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_tall_blocked_fp64                                         |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_fp64                                                      |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_complex_fallback                                          |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_square_wy_fp64                                            |      0 |      0 |       1 |        1 |
| tests/test_linalg_matmul.py                                       | test_linalg_matmul_complex                                                  |      0 |      0 |       1 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_fp64                                              |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                                | test_mean_backward_fp64_large_grad                                          |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight                                           |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_size_inferred                             |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_params                                    |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_out                                       |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_special_values                            |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_rejects_backward                          |      0 |      0 |       1 |        1 |
| tests/test_mv.py                                                  | test_mv_backward_single_kernel                                              |      0 |      0 |       1 |        1 |
| tests/test_mv.py                                                  | test_mv_backward_undefined_gradcheck                                        |      0 |      0 |       1 |        1 |
| tests/test_nll_loss_nd.py                                         | test_nll_loss_nd_forward                                                    |      0 |      0 |       1 |        1 |
| tests/test_nll_loss_nd.py                                         | test_nll_loss_nd_backward                                                   |      0 |      0 |       1 |        1 |
| tests/test_ormqr_backward.py                                      | test_nondefault_stream                                                      |      0 |      0 |       1 |        1 |
| tests/test_pairwise_distance.py                                   | test_pairwise_distance_fp64                                                 |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_int64_index                                           |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_multiprocess                                     |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_complex_elementwise_tensor_tensor                                      |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_complex_elementwise_tensor_scalar                                      |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_complex_elementwise_broadcast                                          |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_complex_elementwise_mixed_real_complex                                 |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_complex_cross_tensor_tensor                                            |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_complex_cross_tensor_scalar                                            |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_complex_cross_broadcast                                                |      0 |      0 |       1 |        1 |
| tests/test_roll.py                                                | test_roll_backward_single_kernel                                            |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                        | test_searchsorted_tensor                                                    |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                        | test_searchsorted_tensor_nan_inf                                            |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                        | test_searchsorted_tensor_sorter                                             |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                        | test_searchsorted_tensor_noncontiguous                                      |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                        | test_searchsorted_scalar                                                    |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                        | test_searchsorted_tensor_out                                                |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                        | test_searchsorted_scalar_out                                                |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                        | test_searchsorted_byte_boundaries                                           |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                        | test_searchsorted_scalar_byte_boundaries                                    |      0 |      0 |       1 |        1 |
| tests/test_sin_backward.py                                        | test_backward_input_device_guard                                            |      0 |      0 |       1 |        1 |
| tests/test_sin_backward.py                                        | test_prepared_current_stream_and_hooks                                      |      0 |      0 |       1 |        1 |
| tests/core/test_benchmark_recording.py                            | test_supported_timings_survive_partial_skips                                |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                            | test_later_parameter_cannot_hide_failure                                    |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                            | test_teardown_failure_overrides_successful_call                             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                            | test_all_skipped_parameters_remain_skipped                                  |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                            | test_reference_only_reporting_is_unchanged                                  |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                            | test_recording_disabled_leaves_results_untouched                            |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_preserves_values_and_metadata                               |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_observes_view_values_without_mutation                       |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_rejects_changed_values                                      |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_rejects_wrong_shape                                         |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_rejects_wrong_dtype                                         |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_rejects_wrong_device                                        |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_allows_host_only_contracts                                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py         | test_official_triton_replay_uses_fixed_retry_count                          |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py         | test_official_triton_vendor_backend_uses_graph_replay                       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py         | test_official_triton_unsupported_replay_falls_back_to_event                 |      1 |      0 |       0 |        1 |
| tests/test__linalg_slogdet.py                                     | test__linalg_slogdet                                                        |      1 |      0 |       0 |        1 |
| tests/test__sobol_engine_scramble_.py                             | test_sobol_engine_scramble_                                                 |      1 |      0 |       0 |        1 |
| tests/test_acos_.py                                               | test_acos_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                                 | test_adaptive_max_pool2d                                                    |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                                 | test_adaptive_max_pool2d_nan_and_tie_indices                                |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                              | test_accuracy_addbmm                                                        |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                              | test_addbmm_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                              | test_addbmm_backward_registered_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                              | test_addbmm_backward_single_input                                           |      1 |      0 |       0 |        1 |
| tests/test_addbmm.py                                              | test_addbmm_backward_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_addmv_.py                                              | test_addmv_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_allclose.py                                            | test_allclose                                                               |      1 |      0 |       0 |        1 |
| tests/test_any.py                                                 | test_any                                                                    |      1 |      0 |       0 |        1 |
| tests/test_any.py                                                 | test_any_dims                                                               |      1 |      0 |       0 |        1 |
| tests/test_any.py                                                 | test_any_dim                                                                |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2                                                                |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_                                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2__integer_rejects                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_special_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_broadcast                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_range                                                          |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_integer                                                        |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_all_integer                                                    |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_boundary_values                                                |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_zero_size                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2__range                                                         |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2__noncontiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py                      | test_ascend_only_uses_the_native_raw_stream_for_native_torch_npu            |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py                      | test_ascend_registry_loads_native_only_exports_on_the_native_runtime        |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                               | test_atanh                                                                  |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                               | test_atanh_range                                                            |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                               | test_atanh_integer                                                          |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                               | test_atanh_all_integer                                                      |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                               | test_atanh_special_values                                                   |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                               | test_atanh_boundary_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                               | test_atanh_noncontiguous                                                    |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                               | test_atanh_zero_size                                                        |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                               | test_atanh__integer_rejects                                                 |      1 |      0 |       0 |        1 |
| tests/test_backend_heuristics.py                                  | test_non_nvidia_heuristic_import_failure_does_not_fallback                  |      1 |      0 |       0 |        1 |
| tests/test_backend_heuristics.py                                  | test_mthreads_softmax_non_inner_uses_mthreads_heuristic                     |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_update_stats.py                             | test_batch_norm_update_stats                                                |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                                | test_binary_cross_entropy                                                   |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                                | test_binary_cross_entropy_weight                                            |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                                | test_binary_cross_entropy_out                                               |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                                | test_binary_cross_entropy_boundary                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                 | test_bitwise_left_shift_                                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                 | test_bitwise_left_shift__shapes                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                 | test_bitwise_left_shift__ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                 | test_bitwise_left_shift__counts                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                 | test_bitwise_left_shift__broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                 | test_bitwise_left_shift__bools                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                           | test_bitwise_xor_scalar_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                           | test_bitwise_xor_scalar_tensor_extremes                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                           | test_bitwise_xor_scalar_tensor_bounds                                       |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod                                                         |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_int_bool                                                |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_sequence_form                                           |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_row_order                                               |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_nan_inf                                                 |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_empty_list                                      |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_multidim_input                                  |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_mixed_device                                    |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_mixed_dtype                                     |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_non_tensor                                      |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_backward_mixed_requires_grad                            |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                    | test_cauchy_backward_                                                       |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                    | test_cauchy_backward__leaf_error_preserves_input                            |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                    | test_cauchy_backward_strided_storage                                        |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                    | test_backward_real_dispatch                                                 |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                    | test_backward_uses_gems_compute                                             |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                    | test_zero_backward_results_are_independent                                  |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                    | test_zero_backward_accumulates_into_existing_leaf_grad                      |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                    | test_zero_backward_active_backend_stream                                    |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                    | test_registered_cauchy__gradient                                            |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                           | test_clamp_min                                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                           | test_clamp_min_                                                             |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im                                                                 |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward_large_rows                                             |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward_expanded_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                           | test_conv_depthwise2d_backward_fp32                                         |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                           | test_conv_depthwise2d_backward_half                                         |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                           | test_conv_depthwise2d_backward_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo                                        |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo_flags                                  |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo_empty                                  |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo_strided_inputs                         |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo_out                                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo_rejects_zero_dim                       |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo_rejects_rank_mismatch                  |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo_rejects_batch_mismatch                 |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo_rejects_unsupported_dtype              |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo_rejects_positional_flags               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo_rejects_invalid_flag_type              |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                     | test_convert_indices_from_csr_to_coo_rejects_out_dtype_mismatch             |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize                                                   |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_int                                               |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out                                               |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_identity_and_metadata                             |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_same_tensor_noop                                  |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_cast                                              |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_strides                                           |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out_alias                                         |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out_options                                       |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                   | test_cosine_similarity_accuracy                                             |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                   | test_cosine_similarity_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                   | test_cosine_similarity_eps_clamp                                            |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                              | test_cummin                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                              | test_cummin_with_nan                                                        |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_strided                                                      |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_sparse_coo                                                   |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_sparse_compressed                                            |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_matches_reference_table                                      |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_disjoint_from_native_neighbors                               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_autograd                                     |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_misaligned_storage_offset                    |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_identical_dims_raise                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_empty_diagonal                               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_use_gems_entry                               |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy_dim_arange                                                    |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy_dim_arange_multi_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy_dim_arange_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy__dim_arange_error_behavior                                    |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack                                                                 |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_int_bool                                                        |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_zero_sized                                                      |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_element_order                                                   |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_nan_inf                                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_mixed_dtype_promotion                                           |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_rejects_mismatched_shapes                                       |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_rejects_empty_list                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_rejects_non_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag                                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_forward_only                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_single_bag                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_single_index                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_strided_weighted                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_mixed_indices_negative_padding                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_native_abi                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_ascend_short_bags                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_nonfinite_and_ties                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_empty_table                                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_invalid_values                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_invalid_after_warmup                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_invalid_metadata                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_default                                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_default_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty_permuted                                                         |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty                                                                  |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty_default_dtype                                                    |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp                                                                    |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_                                                                   |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_out                                                                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py | test_fake_quantize_learnable_per_channel_affine_backward                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py | test_fake_quantize_learnable_per_channel_affine_backward_extreme            |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward                     |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward_mask_semantics      |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward_noncontiguous       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward_empty               |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix                                                                    |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_byte                                                               |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_range                                                              |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_integer_identity                                                   |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_special_values                                                     |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_infinite_values                                                    |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_noncontiguous                                                      |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_empty_and_zero_dim                                                 |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                        | test_float_power_                                                           |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                        | test_float_power_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_frac_.py                                               | test_frac_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range.py                      | test_functional_sym_constrain_range                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_forward_autograd_bridge                         |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_rejects_invalid_inputs                          |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_mask_semantics                                  |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_ge                                                                     |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_ge_native_nondifferentiability                                         |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_ge_scalar                                                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d                                                        |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_oh_ne_iw                                               |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_nearest_half_integer                                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_dim_one_reflection                                     |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt                                                                     |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_native_nondifferentiability                                         |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_scalar_rounding_no_grad                                             |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_wrapped_integer_scalar                                              |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_scalar                                                              |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish_                                                             |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish                                                              |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_heaviside_.py                                          | test_heaviside_                                                             |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                              | test_accuracy_hstack                                                        |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                              | test_exception_hstack                                                       |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                                | test_iand                                                                   |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                                | test_iand_scalar_int                                                        |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                                | test_iand_scalar_bool                                                       |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col                                                                 |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_dynamic                                                  |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_invalid_geometry                                         |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_defaults                                                 |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_payloads                                                 |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_gradient                                                 |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_negative_views                                           |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                        | test_index_select                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                        | test_index_select_non_contiguous_index                                      |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                        | test_index_select_empty_index_and_empty_input                               |      1 |      0 |       0 |        1 |
| tests/test_ior_scalar.py                                          | test_ior_scalar                                                             |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                                | test_accuracy_isin                                                          |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                                | test_accuracy_isin_scalar_tensor                                            |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                                | test_accuracy_isin_tensor_scalar                                            |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_copy_logical_layout                                                    |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_copy_dtype_and_invalid_reshape                                         |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_prepared_launch_uses_public_api_and_fresh_arguments                    |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_shared_index_modes                                                     |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_shared_index_clamps_before_negative_wrap                               |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_saved_tensor_packing_keeps_tensor_identity                             |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_shared_index_accepts_boolean_and_integer_masks                         |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu_backward_.py                                | test_leaky_relu_backward_                                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_generic_and_cached_binding_agree                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_current_tensors_and_unspecialized_values_are_not_frozen                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_defaults_and_explicit_keyword_values_share_correct_plan                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_unspecialized_integer_width_matches_generic                            |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry                   |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cached_binding_preserves_backend_tensor_specialization                 |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_custom_constexpr_uses_generic_fallback                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_hooks_receive_current_arguments                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_replaced_kernel_cache_entry_refreshes_launch_constants                 |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_launch_plan_does_not_retain_input_tensors                              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_offline_benchmark_clear_also_releases_launch_plans                     |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cached_binding_requires_explicit_opt_in                                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_unsupported_triton_uses_generic_binding                                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_disabled_binding_does_not_enter_fast_path                              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cold_launch_uses_generic_path                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cached_binding_preserves_custom_specialization_key                     |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_binding_plans_are_scoped_to_device                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_mode_change_clears_cached_binding_plans                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                          | test_linalg_det_random                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                          | test_linalg_det_random_batch                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                          | test_linalg_det_positive_definite                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                          | test_linalg_det_negative_determinant                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                          | test_linalg_det_diagonal                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                          | test_linalg_det_singular                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                          | test_linalg_det_empty                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                          | test_linalg_det_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                          | test_linalg_det_errors                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                          | test_linalg_det_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                          | test_linalg_det_out_errors                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_gems_path_active                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_vector                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_matrix                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_batched                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_underdetermined                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_underdetermined_blocked                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_underdetermined_matrix                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_tall_monolithic_edge                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_tall_blocked                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_rank_deficient                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_near_singular                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_driver_rejected                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_degenerate                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_square_wy                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                        | test_linalg_lstsq_underdetermined_wy                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                       | test_linalg_matmul_2d                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                       | test_linalg_matmul_3d                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                       | test_linalg_matmul_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                       | test_linalg_matmul_zero_sized                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                       | test_linalg_matmul_mixed_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                       | test_linalg_matmul_grad                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                       | test_linalg_matmul_double_grad                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr_out_invalid                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr_non_contiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr_invalid_mode                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr_input_not_mutated                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr_zero_column                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr_rank_deficient                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr_empty                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr_transposed_input                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr_unsupported_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                           | test_linalg_qr_dim_lt_2                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                         | test_linalg_vector_norm_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                         | test_linalg_vector_norm_backward_extreme_values                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                         | test_linalg_vector_norm_backward_noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                | test_log_                                                                   |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                | test_log_large_inplace                                                      |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                | test_log_special_values                                                     |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                | test_log_noncontiguous                                                      |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                | test_log_empty                                                              |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                | test_log_unsupported_dtype_raises                                           |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax                                                            |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_accuracy_log_softmax_out                                               |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_data                                              |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_data_large_reduction                              |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_accuracy_log_softmax_backward_out                                      |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_autograd                                          |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_non_last_dim                                      |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_expanded_grad                                     |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_invalid_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                        | test_logical_xor_                                                           |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                        | test_logical_xor_bool_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                        | test_logical_xor_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                        | test_logical_xor_noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                        | test_logical_xor__value_ranges                                              |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                        | test_logical_xor__broadcast_1d                                              |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                        | test_logical_xor__broadcast_multi                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                        | test_lu_with_info                                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                        | test_lu_with_info_singular                                                  |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                        | test_lu_with_info_singular_positions                                        |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                        | test_lu_with_info_empty                                                     |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                        | test_lu_with_info_info_shape                                                |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                        | test_lu_info_ignores_nonfinite_pivots                                       |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                        | test_lu_info_reports_nan_only_as_nonzero_when_zero_absent                   |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                        | test_lu_with_info_empty_batch_dimensions                                    |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                        | test_lu_with_info_exact_zero_pivot_position                                 |      1 |      0 |       0 |        1 |
| tests/test_masked_select.py                                       | test_masked_select                                                          |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                          | test_linalg_matrix_exp                                                      |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                          | test_linalg_matrix_exp_batch                                                |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                          | test_linalg_matrix_exp_identity                                             |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                          | test_linalg_matrix_exp_zero                                                 |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean                                                                   |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty                                                             |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty_explicit_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty_rejects_non_floating_input                                  |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty_rejects_non_floating_dtype                                  |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_reduce_all                                                    |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim                                                               |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_empty_explicit_dtype                                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_large_k                                                       |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_large_innerdim                                                |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_keepdim_all_reduce                                       |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_backward_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_explicit_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_use_gems                                                 |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_no_grad_input                                            |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_cpu_keeps_native_path                                    |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_rejects_complex                                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_public_rejects_complex                                   |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_none_keepdim                                                  |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_large_rows_grid_y                                        |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_shape                                 |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_unsupported_dtype                         |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_padding                               |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_stride                                |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_groups                                |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_input_size                            |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_none_operand                              |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_dense_operand                             |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis                                                               |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_int_dtype                                                     |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_intlist_overload                                              |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_identity                                                      |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_result_aliases_input                                          |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_non_contiguous_input                                          |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_empty_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_autograd                                                      |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_out_of_range                                                  |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_destination_out_of_range                                      |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_length_mismatch                                               |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_repeated_axis                                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_0d_out_of_range                                               |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                                  | test_mv                                                                     |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                                  | test_mv_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                                  | test_mv_backward_selective_gradient                                         |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                                  | test_mv_backward_empty_matrix_vector_gradient_is_zero                       |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy                                                            |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy_negative_start                                             |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy_full_slice                                                 |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy_1d                                                         |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                                 | test_neg                                                                    |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                                 | test_neg_                                                                   |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                                 | test_neg_bf16_small_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                                 | test_neg__bf16_small_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                                 | test_neg_bf16_preserves_signed_zero                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py                | test_nested_tensor_from_mask_left_aligned                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py                | test_nested_tensor_from_mask_left_aligned_edge                              |      1 |      0 |       0 |        1 |
| tests/test_new_ones.py                                            | test_new_ones                                                               |      1 |      0 |       0 |        1 |
| tests/test_new_ones.py                                            | test_new_ones_different_size                                                |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_                                                                |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_float_float_                                                    |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_float_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_tensor_float                                                    |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_honors_generator                                                |      1 |      0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_tensor_tensor                                                   |      1 |      0 |       0 |        1 |
| tests/test_nuclear_norm.py                                        | test_nuclear_norm                                                           |      1 |      0 |       0 |        1 |
| tests/test_nuclear_norm.py                                        | test_nuclear_norm_batch                                                     |      1 |      0 |       0 |        1 |
| tests/test_nuclear_norm.py                                        | test_nuclear_norm_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_backward                                                               |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_dispatch_and_compute                                                   |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_saved_hooks_and_fresh_data                                             |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_batched_ormqr_all_parameter_gradients                                  |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_householder_vjp_is_independent_of_tf32                                 |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_ormqr_rejects_unsupported_dtype                                        |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_backward_private_buffer_does_not_mutate_caller                         |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                   | test_pairwise_distance_accuracy                                             |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                   | test_pairwise_distance_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                   | test_pairwise_distance_ndim3plus                                            |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                   | test_pairwise_distance_broadcast_ndim3plus                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_with_non_tensor_input                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_mismatch_input_num1                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_mismatch_input_num2                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_mismatch_input_num3                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_missing_output_dtype_promotion_rules                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_mismatch_output_num                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_missing_input_info                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_no_tensor_inputs1                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_no_tensor_inputs2                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_no_outputs1                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_no_outputs2                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_illegal_dtypes                                         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_function_schema_multiple_outputs                                       |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_without_non_tensor_args                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_non_tensor_args                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_multiple_outputs                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_broadcasting                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_broadcasting2                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_predefined_out                                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_some_predefined_out1                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_some_predefined_out2                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_bool_input_and_output                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_manual_instantiation                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_nd_buffer                                        |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_nd_buffer_expand                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_different_stride_order                           |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_gsl                                                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_0d_task                                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_zero_sized_task_unary                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_zero_sized_task_binary                                |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_dynamic_function_with_multithread                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                   | test_complex_real_inputs_bypass                                             |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_forward                                       |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_no_grad_with_grad_inputs                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_optional_affine                               |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_large_normalized_shape                        |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_noncontiguous_fallback                        |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_rejects_mismatched_metadata                   |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_rejects_mismatched_device                     |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_validates_normalized_shape                    |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_backward_optional_affine                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_backward_large_normalized_shape               |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                            | test_post_layer_norm_residual_backward_residual_only                        |      1 |      0 |       0 |        1 |
| tests/test_randn_like.py                                          | test_randn_like                                                             |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d.py                                    | test_reflection_pad1d                                                       |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d.py                                    | test_reflection_pad1d_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_relu6.py                                               | test_relu6                                                                  |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d.py                                   | test_replication_pad3d                                                      |      1 |      0 |       0 |        1 |
| tests/test_resolve_neg.py                                         | test_accuracy_resolve_neg                                                   |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                | test_roll_single_dim                                                        |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                | test_roll_multi_dims                                                        |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                | test_roll_flatten                                                           |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                | test_roll_with_non_dense_input                                              |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                | test_roll_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                | test_roll_backward_registered_dispatch                                      |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                | test_roll_backward_noncontiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise_backward.py                           | test_rrelu_with_noise_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_safe_softmax.py                                        | test_safe_softmax                                                           |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                   | test_scaled_grouped_mm                                                      |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                   | test_scaled_grouped_mm_fp8_core                                             |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                   | test_scaled_grouped_mm_fp8_encodings                                        |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                   | test_scaled_grouped_mm_scale_before_output_cast                             |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                   | test_scaled_grouped_mm_reduction_addressing                                 |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_c_contiguous_stride_normal                                             |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_c_contiguous_stride_with_zero_size                                     |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_f_contiguous_stride_normal                                             |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_f_contiguous_stride_with_zero_size                                     |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_ordered_stride_normal                                                  |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_ordered_stride_with_zero_size                                          |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_stride_order                                                           |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_all_the_same_shape_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_all_the_same_shape1                                                    |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_all_the_same_shape2                                                    |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_all_the_same_stride_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_all_the_same_stride1                                                   |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_all_the_same_stride2                                                   |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_all_c_contiguous_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_all_c_contiguous1                                                      |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_heuristics_for_tile_size                                               |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_heuristics_for_num_warps                                               |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_compute_stride_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_compute_stride_transposed_is_not_viewable                              |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_compute_stride_keeps_transposed_layout                                 |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_compute_stride_unit_dims_any_stride                                    |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_compute_stride_scalar_and_empty                                        |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                         | test_compute_stride_matches_torch_view                                      |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                        | test_vjp                                                                    |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                        | test_registered_forward_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                        | test_pointwise_autograd                                                     |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                        | test_prepared_fresh_gradients                                               |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                        | test_prepared_saved_tensor_hook_layout                                      |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                        | test_sin_supplied_gradient                                                  |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                        | test_prepared_rejects_incompatible_gradient_metadata                        |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                        | test_native_low_precision_cos_rounding                                      |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                        | test_recursive_higher_derivatives_match_native                              |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                        | test_mixed_layout_rounding                                                  |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d_backward.py                        | test_slow_conv_dilated3d_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_softplus.py                                            | test_softplus                                                               |      1 |      0 |       0 |        1 |
| tests/test_softplus.py                                            | test_softplus_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_float64_precision                                                  |      0 |      1 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_float64_numerical_derivative                                       |      0 |      1 |       0 |        1 |
| TOTAL                                                             |                                                                             |    532 |      2 |      77 |      611 |
|                   filepath                   |                         function                         | passed | skipped | SUBTOTAL |
| -------------------------------------------- | -------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_sparse_bsr_tensor_unsafe.py       | test_sparse_bsr_tensor_unsafe                            |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py       | test_sparse_bsr_tensor_unsafe_dtype                      |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py       | test_sparse_bsr_tensor_unsafe_skips_index_validation     |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl                               |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl_selector                      |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl_dense_noncontiguous           |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl_rejects_strided_self          |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl_rejects_shape_mismatch        |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl_rejects_unknown_reduce        |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl_rejects_prod                  |      1 |       0 |        1 |
| tests/test_special_expm1.py                  | test_accuracy_special_expm1                              |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py  | test_special_legendre_polynomial_p                       |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py  | test_special_legendre_polynomial_p_various_n             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_small_int                |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_out                      |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_out_rejects_integral_out |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_zero_pole                |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_value_ranges             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_int_grid                 |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_positive_grids           |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_scalar_params            |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_out_grid                 |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_out_zero_pole            |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_noncontiguous            |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py                                     |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py_small_int                           |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py_x_zero                              |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py_y_nan                               |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py_value_ranges                        |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py_int_grid                            |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py_y_boundary                          |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py_inf_combos                          |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py_params                              |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py_broadcast                           |      1 |       0 |        1 |
| tests/test_square.py                         | test_square                                              |      1 |       0 |        1 |
| tests/test_square.py                         | test_square_                                             |      1 |       0 |        1 |
| tests/test_square.py                         | test_square_out                                          |      1 |       0 |        1 |
| tests/test_std_backward.py                   | test_std_backward                                        |      1 |       0 |        1 |
| tests/test_std_backward.py                   | test_std_backward_dim                                    |      1 |       0 |        1 |
| tests/test_std_backward.py                   | test_std_backward_dispatch                               |      1 |       0 |        1 |
| tests/test_std_backward.py                   | test_std_backward_complex                                |      1 |       0 |        1 |
| tests/test_std_backward.py                   | test_std_backward_cpu_scope                              |      1 |       0 |        1 |
| tests/test_swapaxes_.py                      | test_swapaxes_                                           |      1 |       0 |        1 |
| tests/test_swapaxes_.py                      | test_swapaxes__negative_dims                             |      1 |       0 |        1 |
| tests/test_swapaxes_.py                      | test_swapaxes__non_contiguous                            |      1 |       0 |        1 |
| tests/test_swapaxes_.py                      | test_swapaxes__scalar_and_empty                          |      1 |       0 |        1 |
| tests/test_swapaxes_.py                      | test_swapaxes__aliasing                                  |      1 |       0 |        1 |
| tests/test_swapaxes_.py                      | test_swapaxes__version_counter                           |      1 |       0 |        1 |
| tests/test_swapaxes_.py                      | test_swapaxes__version_counter_identity                  |      1 |       0 |        1 |
| tests/test_swapaxes_.py                      | test_swapaxes__invalid_dims                              |      1 |       0 |        1 |
| tests/test_swapaxes_.py                      | test_swapaxes__expanded_overlap                          |      1 |       0 |        1 |
| tests/test_swapaxes_.py                      | test_swapaxes__int_dtypes                                |      1 |       0 |        1 |
| tests/test_tan.py                            | test_tan                                                 |      1 |       0 |        1 |
| tests/test_tan.py                            | test_tan_                                                |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py           | test_thnn_fused_lstm_cell                                |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py           | test_thnn_fused_lstm_cell_with_bias                      |      1 |       0 |        1 |
| tests/test_trace.py                          | test_trace                                               |      1 |       0 |        1 |
| tests/test_triton_lang_helper.py             | test_patch_missing_nearbyint_uses_rint                   |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py        | test_unflatten_dense_tensors                             |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py        | test_unflatten_dense_tensors_metadata                    |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py        | test_unflatten_dense_tensors_strided_flat                |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py        | test_unflatten_dense_tensors_exceeds_flat                |      1 |       0 |        1 |
| tests/test_unique_dim.py                     | test_unique_dim_int                                      |      1 |       0 |        1 |
| tests/test_unique_dim.py                     | test_unique_dim_float                                    |      1 |       0 |        1 |
| tests/test_unique_dim.py                     | test_unique_dim_returns_three_tensors                    |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py           | test_view_stride_inference_matches_native                |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py           | test_vjp                                                 |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py           | test_registered_forward_backward                         |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py           | test_rank9_and_scalar_view                               |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py           | test_index_autograd                                      |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py           | test_unsafe_view_inplace_alias_and_gradient              |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py           | test_logical_view_flags                                  |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py           | test_noncontiguous_negative_gradient                     |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py | test_upsample_lanczos2d_aa_backward                      |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py | test_upsample_lanczos2d_aa_backward_dtypes               |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py | test_upsample_lanczos2d_aa_backward_precomputed_path     |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py | test_upsample_lanczos2d_aa_backward_out                  |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py | test_upsample_lanczos2d_aa_backward_noncontiguous_grad   |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d.py           | test_upsample_trilinear3d                                |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_fresh_tensor                                |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_bumps_on_inplace_ops                        |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_inplace_under_no_grad                       |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_views_share_base_counter                    |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_noncontiguous_and_strided_views             |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_dtype_sweep                                 |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_sparse_layouts                              |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_inference_mode_raises                       |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_meta_tensor                                 |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_matches_reference_table                     |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_dispatch_sentinel_composite_key             |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_disjoint_from_native_neighbors              |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_non_tensor_input                            |      1 |       0 |        1 |
| tests/test_version.py                        | test_version_bump_sequence_matches_native                |      1 |       0 |        1 |
| tests/test_xlogy_.py                         | test_xlogy_                                              |      1 |       0 |        1 |
| tests/test_xlogy_.py                         | test_xlogy_special_values_                               |      1 |       0 |        1 |
| tests/test_xlogy_.py                         | test_xlogy_tensor_scalar_                                |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl_uncoalesced_coo               |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl_duplicate_columns             |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl_unsorted_columns              |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl_nonfinite_other               |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py          | test_sparse_mm_reduce_impl_rejects_block_layouts         |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py              | test_special_bessel_y1                                   |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py              | test_special_bessel_y1_small_int                         |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py              | test_special_bessel_y1_rejects_fp8                       |      0 |       1 |        1 |
| tests/test_special_modified_bessel_k1.py     | test_special_modified_bessel_k1_float8                   |      0 |       1 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py_float8                              |      0 |       1 |        1 |
| tests/test_special_xlog1py.py                | test_special_xlog1py_fp8_grid                            |      0 |       1 |        1 |
| TOTAL                                        |                                                          |     97 |      11 |      108 |
