|                             filepath                              |                                function                                | passed | failed | skipped | SUBTOTAL |
| ----------------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_prune_keywords.py                             | tests/ppu/test_gemm_prune_keywords.py                                  |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_addr_backward_kl3.py                         | test_addr_backward_strided_single_launch_kl3                           |      0 |      0 |       1 |        1 |
| tests/test_abs.py                                                 | test_abs_backward_fused_kernel_count                                   |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                 | test_add_complex                                                       |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                 | test_add_backward_create_graph                                         |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                 | test_add_backward_complex                                              |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                 | test_add_backward_fused_kernel_count                                   |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                 | test_add_complex_alpha                                                 |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                 | test_add_rejects_complex_alpha_for_real_tensors                        |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                 | test_add_backward_complex_alpha                                        |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                 | test_add_backward_layout_and_broadcast_precision                       |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                              | test_arccos_range_fp8                                                  |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                              | test_arccos_special_values_fp8                                         |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                              | test_argmin_tail_masks                                                 |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                              | test_argmin_nan_across_tiles                                           |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                              | test_argmin_noncontiguous                                              |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                              | test_argmin_scalar_empty_outer                                         |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                              | test_argmin_invalid                                                    |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                              | test_argmin_int64_nonlast                                              |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                              | test_argmin_flat_nan_precedes_neg_inf                                  |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                              | test_argmin_fp16_nonlast_dimension                                     |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                   | test_beam_search_score                                                 |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                   | test_beam_search_score_                                                |      0 |      0 |       1 |        1 |
| tests/test_bitwise_or_scalar.py                                   | test_bitwise_or_scalar_                                                |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                         | test_cast_Double                                                       |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                         | test_cast_Double_strided                                               |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                         | test_cast_Double_special_values                                        |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                         | test_cast_Double_integer_limits                                        |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                         | test_cast_Double_autograd                                              |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                         | test_cast_Double_complex                                               |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                         | test_cast_Double_negative_view                                         |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                         | test_cast_Double_sparse                                                |      0 |      0 |       1 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_cached_launch_stream_and_fresh_values                    |      0 |      0 |       1 |        1 |
| tests/test_clamp_nan.py                                           | test_hygon_clamp_contiguous_tensor_nan                                 |      0 |      0 |       1 |        1 |
| tests/test_cosine_similarity.py                                   | test_cosine_similarity_fp64                                            |      0 |      0 |       1 |        1 |
| tests/test_cosine_similarity.py                                   | test_cosine_similarity_c588_dispatch                                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward                                          |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_dropout_pos_rejected                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_dropout_neg_degrades_to_zero             |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_scale                                    |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_attn_bias_shapes                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_dual_dim_bias                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_onesided_cumseq_rejected                 |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_varlen_rejected                          |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                            | test_cudnn_attention_backward_value_head_dim                           |      0 |      0 |       1 |        1 |
| tests/test_dstack.py                                              | test_dstack_mixed_real_complex                                         |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_hygon_alignment                                     |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_large_float64                                       |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_mthreads_launch                                     |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_iluvatar_max                                        |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_iluvatar_masked_indices                             |      0 |      0 |       1 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_ords                                        |      0 |      0 |       1 |        1 |
| tests/test_frexp.py                                               | test_frexp_backward_float64_unsupported                                |      0 |      0 |       1 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_native                                                |      0 |      0 |       1 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_alignment_classes                                     |      0 |      0 |       1 |        1 |
| tests/test_hardtanh_.py                                           | test_hardtanh__non_contiguous_view_inplace                             |      0 |      0 |       1 |        1 |
| tests/test_hardtanh_.py                                           | test_hardtanh__unsupported_dtype                                       |      0 |      0 |       1 |        1 |
| tests/test_hygon_flash_dropout.py                                 | test_hygon_native_dropout_backward                                     |      0 |      0 |       1 |        1 |
| tests/test_hygon_flash_dropout.py                                 | test_hygon_dropout_capability_guards                                   |      0 |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_complex                                               |      0 |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_trivial_complex                                       |      0 |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_batch_complex                                         |      0 |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_uplo_upper_complex                                    |      0 |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_complex_global                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_underlying_linalg_eigh_no_vectors_complex_global                  |      0 |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_complex_not_implemented                      |      0 |      0 |       1 |        1 |
| tests/test_linear.py                                              | test_review_linear_mthreads_bias_guard_before_copy                     |      0 |      0 |       1 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_fp64_precision                                 |      0 |      0 |       1 |        1 |
| tests/test_mH.py                                                  | test_mH_complex                                                        |      0 |      0 |       1 |        1 |
| tests/test_mH.py                                                  | test_mH_0d_warns_and_conjugates                                        |      0 |      0 |       1 |        1 |
| tests/test_metax_index_offset.py                                  | test_metax_index_large_state_stride                                    |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_rnn_layer.py                                    | test_mkldnn_rnn_layer                                                  |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_rnn_layer.py                                    | test_mkldnn_rnn_layer_direct_wrapper                                   |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_rnn_layer.py                                    | test_mkldnn_rnn_layer_direct_backward                                  |      0 |      0 |       1 |        1 |
| tests/test_mv.py                                                  | test_hygon_mv_replay                                                   |      0 |      0 |       1 |        1 |
| tests/test_mv.py                                                  | test_mv_backward_single_kernel                                         |      0 |      0 |       1 |        1 |
| tests/test_mv.py                                                  | test_mv_backward_undefined_gradcheck                                   |      0 |      0 |       1 |        1 |
| tests/test_ne_backward_.py                                        | test_nondefault_stream                                                 |      0 |      0 |       1 |        1 |
| tests/test_ne_backward_.py                                        | test_graph_replay                                                      |      0 |      0 |       1 |        1 |
| tests/test_nll_loss_backward.py                                   | test_nondefault_stream                                                 |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_shapes                                                |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_dtypes                                                |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_dst_types                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_scale_alg                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_block_sizes                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_batched_input                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_boundary_blocks                                       |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_scale_shape                                                       |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_should_use_triton_returns_bool                                    |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_pick_rows_valid                                                   |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_reuse                                                        |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_repr                                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_shape_mismatch_raises                                        |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_dst_type_raises                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_scale_alg_raises                                          |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_block_size_raises                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_round_mode_raises                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_axis_raises                                               |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_1d_input_raises                                                   |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_non_contiguous_input                                              |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_dtype_fp8_e4m3                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_dtype_fp8_e5m2                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_shape                                                      |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_device                                                     |      0 |      0 |       1 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_float64_preserves_bits             |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_complex                                                     |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_complex_strided_copy_path                                   |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_lazy_conj_bit_kept_on_view_path                             |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_strided_offset_lazy_bits                                    |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_bfloat16_lazy_neg_copy                                      |      0 |      0 |       1 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_graph_consumes_new_counts                       |      0 |      0 |       1 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_spec_fp8                                                |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu                                                          |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu_direct_wrapper                                           |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu_direct_backward                                          |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu_large_hidden                                             |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_evas_rsub_wide_integer                                            |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_tensor                                              |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_scalar                                              |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_noncontiguous                                       |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_single_kernel                                       |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_mixed_dtype_broadcast                               |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_tensor_complex_alpha                                         |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_scalar_complex_alpha                                         |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_rejects_complex_alpha_for_real_tensors                       |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_rejects_boolean_alpha_for_complex_tensors                    |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_complex_alpha                                       |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps_negative_nonsquare      |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_kunlunxin_flash_negative_tail                                     |      0 |      0 |       1 |        1 |
| tests/test_scatter.py                                             | test_scatter_gcu300_add_slice_owners                                   |      0 |      0 |       1 |        1 |
| tests/test_scatter.py                                             | test_scatter_gcu300_negative_destination_zero_sign                     |      0 |      0 |       1 |        1 |
| tests/test_scatter.py                                             | test_scatter_gcu300_negative_destination_strided_source                |      0 |      0 |       1 |        1 |
| tests/test_scatter.py                                             | test_scatter_gcu300_negative_destination_bf16_rounds_to_nearest_even   |      0 |      0 |       1 |        1 |
| tests/core/test_benchmark_case_contract.py                        | test_case_list_contract_excludes_private_materialization_state         |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py                        | test_shapes_and_parameters_roundtrip                                   |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py                        | test_metadata_does_not_silently_stringify_non_json_objects             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py                        | test_plan_defaults_are_not_shared                                      |      1 |      0 |       0 |        1 |
| tests/core/test_reference_geometry.py                             | test_reference_keeps_view_geometry_and_values                          |      1 |      0 |       0 |        1 |
| tests/core/test_reference_geometry.py                             | test_reference_keeps_lazy_conjugation                                  |      1 |      0 |       0 |        1 |
| tests/core/test_reference_geometry.py                             | test_host_input_reference_is_independent_in_both_modes                 |      1 |      0 |       0 |        1 |
| tests/core/test_reference_geometry.py                             | test_reference_accepts_zero_byte_storage                               |      1 |      0 |       0 |        1 |
| tests/core/test_reference_geometry.py                             | test_reference_preserves_grad_requirement_without_input_history        |      1 |      0 |       0 |        1 |
| tests/core/test_reference_geometry.py                             | test_reference_retains_existing_upcast_value_policy                    |      1 |      0 |       0 |        1 |
| tests/core/test_reference_geometry.py                             | test_reference_none_remains_none                                       |      1 |      0 |       0 |        1 |
| tests/core/test_reference_geometry.py                             | test_reference_preserves_cpu_sparse_fallback                           |      1 |      0 |       0 |        1 |
| tests/flagtune/test_inference_candidate_domain.py                 | test_run_proposer_filters_runtime_configs_outside_model_domain         |      1 |      0 |       0 |        1 |
| tests/test__fft_c2r.py                                            | test__fft_c2r_1d                                                       |      1 |      0 |       0 |        1 |
| tests/test__fft_c2r.py                                            | test__fft_c2r_2d                                                       |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                   | test_accuracy__remove_batch_dim_view                                   |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                   | test_accuracy__remove_batch_dim_axis_not_broadcast                     |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                   | test_accuracy__remove_batch_dim_invalid_expand                         |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                   | test_accuracy__remove_batch_dim_dtypes                                 |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                   | test_accuracy__remove_batch_dim_dispatch_stability                     |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                   | test_accuracy__remove_batch_dim_ignores_level                          |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                   | test_accuracy__remove_batch_dim_alias_write_through                    |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                 | test_abs                                                               |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                 | test_abs_                                                              |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                 | test_abs_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                 | test_abs_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                 | test_abs_backward_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                 | test_accuracy_adaptive_avg_pool2d_forward                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                 | test_accuracy_adaptive_avg_pool2d_boundary_layout                      |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                 | test_accuracy_adaptive_avg_pool2d_out                                  |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                 | test_accuracy_adaptive_avg_pool2d_out_layout                           |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                 | test_accuracy_adaptive_avg_pool2d_out_resizes                          |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add                                                               |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_alpha_one                                                     |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_                                                              |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_alpha_one_                                                    |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_tensor_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_tensor_scalar_                                                |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_scalar_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_scalar_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_alpha_one_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_backward_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_backward_single_input                                         |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_backward_mixed_dtype                                          |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_backward_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_contract_rejects_integer_alpha_before_writes                  |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_contract_uses_result_dtype_for_alpha                          |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_contract_allows_only_cpu_scalars_across_devices               |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_integral_alpha_range_before_writes                            |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_integral_alpha_uses_promoted_dtype_for_inplace                |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_integral_alpha_scalar_abi_before_dispatch                     |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                 | test_add_inplace_cpu_scalar_destination_stays_on_cpu                   |      1 |      0 |       0 |        1 |
| tests/test_addcmul_.py                                            | test_addcmul_                                                          |      1 |      0 |       0 |        1 |
| tests/test_affine_grid_generator.py                               | test_affine_grid_generator                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax_out.py                                         | test_aminmax_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax_out.py                                         | test_aminmax_out_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax_out.py                                         | test_aminmax_out_strided                                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax_out.py                                         | test_aminmax_out_validation                                            |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos                                                            |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos_                                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos_byte_promote                                               |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos__integer_rejects                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos_range                                                      |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos_int_promote                                                |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos_noncontig                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos_zero_size                                                  |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                              | test_argmin                                                            |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                               | test_asinh                                                             |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                               | test_asinh_various_sizes                                               |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                               | test_asinh_edge_cases                                                  |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                               | test_asinh_empty_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                               | test_accuracy_asinh_out                                                |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                               | test_asinh_                                                            |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                               | test_asinh__empty_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_complex                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_zero_dim                                      |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_one_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_two_dim_identity                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_high_rank_identity                            |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_alias_semantics                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_dtype_neutrality                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_zero_sized                                    |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_dispatch_stability                            |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py                           | test_batch_norm_backward_elemt                                         |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                    | test_binary_cross_entropy_with_logits                                  |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                    | test_binary_cross_entropy_with_logits_mean                             |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                    | test_binary_cross_entropy_with_logits_sum                              |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                    | test_binary_cross_entropy_with_logits_weight                           |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                    | test_binary_cross_entropy_with_logits_pos_weight                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                                   | test_bitwise_or_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                                     | test_blackman_window                                                   |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                                     | test_blackman_window_periodic                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                         | test_cast_Double_cpu                                                   |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                                               | test_cdist                                                             |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                                               | test_cdist_batched_mm                                                  |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_channel_shuffle_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_real_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_uses_gems_compute                                        |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_keeps_first_order_contract                               |      1 |      0 |       0 |        1 |
| tests/test_clamp_nan.py                                           | test_clamp_scalar_nonfinite_contract                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_nan.py                                           | test_clamp_tensor_bound_nonfinite_contract                             |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_index_layouts                                    |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_out_index_layouts                                |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy                                                  |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_out                                              |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_spec_shapes                                      |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_out_spec_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_value_ranges                                     |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_out_value_ranges                                 |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_empty_bsr                                        |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_out_empty_bsr                                    |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_unchecked_uncoalesced                            |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_out_unchecked_uncoalesced                        |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_nan_inf_values                                   |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_negative_dense                                   |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_negative_csc                                     |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_negative_coo                                     |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_negative_non_tensor                              |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_out_negative_dense                               |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_out_negative_coo                                 |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_out_negative_wrong_dtype                         |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_noncontiguous_source                             |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                    | test_col_indices_copy_out_noncontiguous_out                            |      1 |      0 |       0 |        1 |
| tests/test_conj_physical_.py                                      | test_conj_physical_                                                    |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d.py                                    | test_conv_depthwise3d                                                  |      1 |      0 |       0 |        1 |
| tests/test_convert_weight_to_int4pack.py                          | test_convert_weight_to_int4pack                                        |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize                                              |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_int                                          |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out                                          |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_identity_and_metadata                        |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_same_tensor_noop                             |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_cast                                         |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_strides                                      |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out_alias                                    |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out_options                                  |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                   | test_cosine_similarity_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                   | test_cosine_similarity_broadcast                                       |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                   | test_cosine_similarity_eps_clamp                                       |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                   | test_cosine_similarity_query                                           |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                   | test_cosine_similarity_small_query                                     |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                              | test_cummin                                                            |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                              | test_cummin_with_nan                                                   |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_sparse_coo                                              |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_sparse_compressed                                       |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_matches_reference_table                                 |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_disjoint_from_native_neighbors                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_autograd                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_misaligned_storage_offset               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_identical_dims_raise                    |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_empty_diagonal                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_use_gems_entry                          |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy_dim_arange                                               |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy_dim_arange_multi_dim                                     |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy_dim_arange_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy__dim_arange_error_behavior                               |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack                                                            |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_int_bool                                                   |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_zero_sized                                                 |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_element_order                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_nan_inf                                                    |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_mixed_dtype_promotion                                      |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_rejects_mismatched_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_rejects_empty_list                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_rejects_non_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag                                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_forward_only                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_single_bag                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_single_index                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_strided_weighted                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_mixed_indices_negative_padding                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_native_abi                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_ascend_short_bags                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_nonfinite_and_ties                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_empty_table                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_invalid_values                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_invalid_after_warmup                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_invalid_metadata                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_default                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_default_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty_permuted                                                    |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty                                                             |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty_default_dtype                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp                                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_                                                              |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py | test_fake_quantize_learnable_per_channel_affine_backward               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py | test_fake_quantize_learnable_per_channel_affine_backward_extreme       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward_mask_semantics |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward_noncontiguous  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward_empty          |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix                                                               |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_byte                                                          |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_range                                                         |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_integer_identity                                              |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_infinite_values                                               |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_noncontiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_empty_and_zero_dim                                            |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                        | test_float_power_                                                      |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                        | test_float_power_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_list                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_zero_tensor                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_inf_tie                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_inf_tie_large                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_nan                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_mixed_dtypes                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_ord0_raises                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_length_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                               | test_foreach_norm_backward_int_rejected                                |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                               | test_frexp                                                             |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                               | test_frexp_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                               | test_frexp_backward_special_values                                     |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                               | test_frexp_backward_expanded_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                               | test_frexp_backward_dispatch_registration                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw__tensor_lr                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_amp                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_mixed_state                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_channels_last                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_many_tensors                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_invalid                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_invalid_hyperparameter                                |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_optimizer                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_graph                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_launch_boundaries                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_bias_correction                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_invalid_lr_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_bulk_validation                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                        | test_fused_adamw_storage_offsets                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                      | test_fused_rms_norm                                                    |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                      | test_fused_rms_norm_no_weight                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                      | test_fused_rms_norm_aten_dispatch                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                      | test_fused_rms_norm_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                      | test_fused_rms_norm_backward_multidim                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                      | test_fused_rms_norm_multidim_autograd                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                      | test_fused_rms_norm_backward_no_weight                                 |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                                 | test_glu                                                               |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                                 | test_glu_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                                 | test_glu_large_last_dim                                                |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                          | test_native_group_norm                                                 |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                          | test_group_norm                                                        |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                          | test_group_norm_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                      | test_hamming_window                                                    |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                      | test_hamming_window_periodic                                           |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                      | test_hamming_window_periodic_alpha                                     |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                      | test_hamming_window_periodic_alpha_beta                                |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                           | test_hardtanh_                                                         |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                           | test_hardtanh__explicit                                                |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                           | test_hardtanh__special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_histc_backward.py                                      | test_histc_nondifferentiable                                           |      1 |      0 |       0 |        1 |
| tests/test_igamma_backward.py                                     | test_igamma_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_index_copy.py                                          | test_index_copy_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py             | test_infinitely_differentiable_gelu_backward                           |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py             | test_infinitely_differentiable_gelu_backward_int16                     |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py             | test_infinitely_differentiable_gelu_backward_broadcast                 |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py             | test_infinitely_differentiable_gelu_backward_large_grad                |      1 |      0 |       0 |        1 |
| tests/test_irshift.py                                             | test_irshift                                                           |      1 |      0 |       0 |        1 |
| tests/test_irshift.py                                             | test_irshift_edge_cases                                                |      1 |      0 |       0 |        1 |
| tests/test_isnan.py                                               | test_isnan                                                             |      1 |      0 |       0 |        1 |
| tests/test_isnan.py                                               | test_isnan_backward_non_differentiable                                 |      1 |      0 |       0 |        1 |
| tests/test_kron.py                                                | test_kron                                                              |      1 |      0 |       0 |        1 |
| tests/test_less.py                                                | test_less                                                              |      1 |      0 |       0 |        1 |
| tests/test_less.py                                                | test_less_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_lift_fresh_copy.py                                     | test_accuracy_lift_fresh_copy                                          |      1 |      0 |       0 |        1 |
| tests/test_lift_fresh_copy.py                                     | test_accuracy_lift_fresh_copy_low_precision                            |      1 |      0 |       0 |        1 |
| tests/test_lift_fresh_copy.py                                     | test_accuracy_lift_fresh_copy_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_2x2_kernel                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_jacobi                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_batch_2x2_kernel                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_batch_jacobi                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_trivial                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_batch_trivial                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_2x2_low_precision                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_uplo_upper                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_jacobi_global                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_ascending_order                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_nonsquare_raises                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_underlying_linalg_eigh                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_underlying_linalg_eigh_no_vectors                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_underlying_linalg_eigh_no_vectors_2x2                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_underlying_linalg_eigh_no_vectors_global                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_gradients                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_matches_closed_form_exactly                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_tiled_path_matches_fused                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_closed_form                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_eigenvalue_only                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_batched                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_uplo                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_uses_autograd_function                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_requires_grad_mode                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_compute_v_false                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_trivial                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_non_contiguous_grad                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_expanded_grad                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_repeated_eigenvalues_non_finite              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward_single_input                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward_noncontiguous                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward_large                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward_conditioning                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward_residuals                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_random                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_random_batch                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_large_norm                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_tiny_norm                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_multitile_a6                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_nan                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_batch_consistency                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_diagonal                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_zero                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_one_by_one                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_errors                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_out                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_out_errors                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_slogdet.py                                      | test_linalg_slogdet                                                    |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_2d_with_bias                                               |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_2d_without_bias                                            |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_3d_with_bias                                               |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_decode_sizes                                               |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_1d_with_bias                                               |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_bias_cancellation                                          |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_nonvector_bias                                             |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_nonvector_bias_graph                                       |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_nonvector_bias_cancellation                                |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_operator_contract_linear_noncontiguous_batches                    |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_operator_contract_linear_bias_stride                              |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_operator_contract_linear_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_operator_contract_linear_single_split_epilogue                    |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_review_linear_broadcast_bias                                      |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_review_linear_nd_bias_version_contract                            |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_review_linear_bias_shape_guard                                    |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_review_linear_ascend_legal_bias_dispatch                          |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_vendor_host_validation                                     |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_direct                                               |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_permuted_3d                                          |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_reused_graph_unaligned_gradient                      |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp                                                         |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_broadcast                                      |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_single_input                                   |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_special_values                                 |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_entry_contract                                 |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_mixed_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_autograd_broadcast                             |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_rejects_complex                                |      1 |      0 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_empty_broadcast                                |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                               | test_logit                                                             |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                               | test_logit_                                                            |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                               | test_logit_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                               | test_logit_out_non_contiguous_out                                      |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                                  | test_mH                                                                |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                                  | test_mH_non_contiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                                  | test_mH_write_through_view                                             |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                                  | test_mH_1d_raises                                                      |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax.py                                      | test_masked_softmax_mask_type_2                                        |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax.py                                      | test_masked_softmax_mask_type_1                                        |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax.py                                      | test_masked_softmax_mask_type_0                                        |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax.py                                      | test_masked_softmax_dispatch                                           |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp_backward.py                                 | test_matrix_exp_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim                                                           |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_int_dtype                                                 |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_intlist_overload                                          |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_identity                                                  |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_result_aliases_input                                      |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_non_contiguous_input                                      |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_empty_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_out_of_range                                              |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_destination_out_of_range                                  |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_length_mismatch                                           |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_repeated_axis                                             |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_0d_out_of_range                                           |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                                  | test_mv                                                                |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                                  | test_mv_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                                  | test_mv_backward_selective_gradient                                    |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                                  | test_mv_backward_empty_matrix_vector_gradient_is_zero                  |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy                                                       |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy_negative_start                                        |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy_full_slice                                            |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy_1d                                                    |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_dispatch_and_compute                                              |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_leaf_not_modified                                                 |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_saved_hooks_and_fresh_data                                        |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_zero_gradient_ownership                                           |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_inplace_ne_respects_each_gradient_requirement                     |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_dense_self_and_other_gradients                                    |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_inplace_broadcast_cannot_expand_destination                       |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_inference_skips_backward_plan_and_updates_version                 |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_no_grad_leaf_and_leaf_view_error_are_native_compatible            |      1 |      0 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_zero_backward_active_backend_stream                               |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                                 | test_nested_sum_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                                 | test_nested_sum_backward_edge                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                                 | test_nested_sum_backward_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test_new_full.py                                            | test_new_full                                                          |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                                   | test_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                                   | test_dispatch_and_compute                                              |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                                   | test_saved_hooks_and_fresh_data                                        |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                                     | test_norm_except_dim                                                   |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                                     | test_norm_except_dim_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                                     | test_norm_except_dim_pow                                               |      1 |      0 |       0 |        1 |
| tests/test_or_tensor.py                                           | test_or_tensor                                                         |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_single                             |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_multi                              |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_infers_terminal_total_L            |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_empty_output                       |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_noncontiguous_dense                |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_float16_preserves_bits             |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_validation                         |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_revalidates_mutated_offsets        |      1 |      0 |       0 |        1 |
| tests/test_pixel_unshuffle.py                                     | test_pixel_unshuffle                                                   |      1 |      0 |       0 |        1 |
| tests/test_pixel_unshuffle.py                                     | test_pixel_unshuffle_out                                               |      1 |      0 |       0 |        1 |
| tests/test_polygamma.py                                           | test_polygamma                                                         |      1 |      0 |       0 |        1 |
| tests/test_polygamma.py                                           | test_polygamma_wide_domain                                             |      1 |      0 |       0 |        1 |
| tests/test_polygamma.py                                           | test_polygamma_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_polygamma.py                                           | test_polygamma_                                                        |      1 |      0 |       0 |        1 |
| tests/test_rand.py                                                | test_rand                                                              |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel                                                             |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_contiguous_view_path                                        |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_copy_path                                                   |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_copy_path_ranks                                             |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_neg_materialized_value                                      |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_autograd                                                    |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_rejects_non_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_rejects_sparse_layout                                       |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d                                                  |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_list_padding                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_empty_padding                                    |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_4d_input                                         |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_out                                              |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_layout_and_crop                           |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_writes_out                                |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_interleaved                               |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_out_alias                                 |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_wide                                      |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_large_strided                             |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_self_int                                        |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_self_int_non_contiguous                         |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_self_tensor                                     |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_output_size_and_strides                         |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_empty_overloads                                 |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_zero_counts_public                              |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_scalar_explicit_dim                             |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_scalar_flatten                                  |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_negative_view                                   |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_host_size_checks                                |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_empty_backward                                  |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_mismatched_numel                                        |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_error_numel_spec                                        |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_valid_numel_spec                                        |      1 |      0 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_overlap_guard_precedes_launch                             |      1 |      0 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_nonempty_index_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_strided_negative_counts                         |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_multi_tile_counts                               |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_short_spans                                     |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_registered_backward                             |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_complex_vjp                                     |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_ascend_checked_counts                           |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_ascend_full_slab                                |      0 |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_wide_slices                                     |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_                                                        |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_broadcastable                                       |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__non_broadcastable                                      |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_empty                                                   |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_contiguous                                          |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_contiguous_template                                 |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_spec_shapes                                             |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__spec_shapes                                            |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_broadcast_spec_dtype                                |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_empty_spec_dtype                                        |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_contiguous_spec_dtype                               |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_spec_model_shapes                                       |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__spec_model_shapes                                      |      0 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__valid_numel_spec                                       |      0 |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                       | test_rowwise_prune                                                     |      0 |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                       | test_rowwise_prune_all_kept                                            |      0 |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                       | test_rowwise_prune_none_kept                                           |      0 |      1 |       0 |        1 |
| tests/test_rsub.py                                                | test_rsub_tensor                                                       |      0 |      1 |       0 |        1 |
| tests/test_rsub.py                                                | test_rsub_scalar                                                       |      0 |      1 |       0 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_registered_dispatch                                 |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps                         |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps_all_negative_logits     |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps_weights_match_output    |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_src                                                       |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_                                                      |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_2d_noncontiguous                                      |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add                                                       |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_2d                                                    |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_src_                                                      |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_strided_source_last_index                                 |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_ascend_checked_fallback_tail                              |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_cloned_stride_is_independent                              |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_updates_original_nonlast_dimension                    |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_nd_owner_layout                                       |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_nd_owner_zero_sign                                    |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_reduce_add_fp16_rounds_once                               |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_empty_is_identity                                         |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_empty_int32_public                                        |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_mixed_scalar_layouts                                      |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_lazy_negative                                             |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_lazy_negative_gradient                                    |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_integer_negative_view                                     |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_negative_index_backward                                   |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_dense_last_axis_updates_original                      |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_offset_tail                                               |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_unit_extents                                          |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_repeated_rows                                         |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_backward_saved_index_tail                                 |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_registered_logical_sign                                   |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_registered_gradient_sign                                  |      0 |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_overwrite_padded_gradient                                 |      0 |      1 |       0 |        1 |
| tests/test_select_backward.py                                     | test_select_backward                                                   |      0 |      1 |       0 |        1 |
| tests/test_select_backward.py                                     | test_select_backward_non_contiguous                                    |      0 |      1 |       0 |        1 |
| tests/test_select_backward.py                                     | test_select_backward_small_and_edge                                    |      0 |      1 |       0 |        1 |
| TOTAL                                                             |                                                                        |    476 |     62 |     133 |      671 |
|                     filepath                     |                                function                                | passed | skipped | SUBTOTAL |
| ------------------------------------------------ | ---------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_sign.py                               | test_sign                                                              |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out                                                          |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_                                                             |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__noncontiguous                                               |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__preserves_view_storage                                      |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__all_16bit_values                                            |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__fp32_wave_storage                                           |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__sparse_matrix_window                                        |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__small_bf16_encodings                                        |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__leaf_rejected_before_write                                  |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__protected_view                                              |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__nonleaf_view_gradient                                       |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__direct_autograd                                             |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__direct_boundaries                                           |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__inference_guard                                             |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__persistent_offset                                           |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign__aligned_pipeline_tail                                       |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_special_values                                               |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_noncontiguous                                                |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_noncontiguous                                            |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_resizes_empty_tensor                                     |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_rejects_mismatched_dtype                                 |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_empty                                                        |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_rejects_complex                                              |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_special_values                                           |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_int64_extremes                                    |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_dynamic_shapes                                    |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_strides_and_alias                                 |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_dense_alias                                       |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_rejects_partial_overlap                           |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_narrow_strides                                    |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_2d_tiles                                          |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_negative_view_signed_zero                         |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_sliced_storage                                    |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_rejects_expanded_output                           |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_rejects_overlap_before_resize                     |      1 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_ascend_resize_shared_storage                             |      1 |       0 |        1 |
| tests/test_sinh.py                               | test_sinh                                                              |      1 |       0 |        1 |
| tests/test_sinh.py                               | test_sinh_large_values                                                 |      1 |       0 |        1 |
| tests/test_sinh.py                               | test_sinh_                                                             |      1 |       0 |        1 |
| tests/test_sinh.py                               | test_sinh_spec_float                                                   |      1 |       0 |        1 |
| tests/test_sinh.py                               | test_sinh_spec_int_promote                                             |      1 |       0 |        1 |
| tests/test_sinh.py                               | test_sinh__spec                                                        |      1 |       0 |        1 |
| tests/test_sinh.py                               | test_sinh_special_values                                               |      1 |       0 |        1 |
| tests/test_sinh.py                               | test_sinh_scalar_params                                                |      1 |       0 |        1 |
| tests/test_sinh.py                               | test_sinh_int_extreme_values                                           |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d_backward.py       | test_slow_conv_dilated3d_backward                                      |      1 |       0 |        1 |
| tests/test_softplus.py                           | test_softplus                                                          |      1 |       0 |        1 |
| tests/test_softplus.py                           | test_softplus_backward                                                 |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py           | test_sparse_bsr_tensor_unsafe                                          |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py           | test_sparse_bsr_tensor_unsafe_dtype                                    |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py           | test_sparse_bsr_tensor_unsafe_skips_index_validation                   |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl                                             |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl_selector                                    |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl_dense_noncontiguous                         |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl_rejects_strided_self                        |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl_rejects_shape_mismatch                      |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl_rejects_unknown_reduce                      |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl_rejects_prod                                |      1 |       0 |        1 |
| tests/test_special_erfinv.py                     | test_special_erfinv                                                    |      1 |       0 |        1 |
| tests/test_special_erfinv.py                     | test_special_erfinv_out                                                |      1 |       0 |        1 |
| tests/test_special_erfinv.py                     | test_special_erfinv_                                                   |      1 |       0 |        1 |
| tests/test_special_erfinv.py                     | test_special_erfinv_small_int                                          |      1 |       0 |        1 |
| tests/test_special_erfinv.py                     | test_special_erfinv_out_small_int                                      |      1 |       0 |        1 |
| tests/test_special_erfinv.py                     | test_special_erfinv__small_int                                         |      1 |       0 |        1 |
| tests/test_special_i1.py                         | test_special_i1                                                        |      1 |       0 |        1 |
| tests/test_special_i1.py                         | test_special_i1_out                                                    |      1 |       0 |        1 |
| tests/test_special_log_ndtr_backward.py          | test_special_log_ndtr_backward                                         |      1 |       0 |        1 |
| tests/test_special_log_ndtr_backward.py          | test_special_log_ndtr_backward_strides                                 |      1 |       0 |        1 |
| tests/test_special_log_ndtr_backward.py          | test_special_log_ndtr_backward_edges                                   |      1 |       0 |        1 |
| tests/test_special_log_ndtr_backward.py          | test_special_log_ndtr_backward_negative_views                          |      1 |       0 |        1 |
| tests/test_special_log_ndtr_backward.py          | test_special_log_ndtr_double_backward                                  |      1 |       0 |        1 |
| tests/test_special_log_ndtr_backward.py          | test_special_log_ndtr_forward_only_override                            |      1 |       0 |        1 |
| tests/test_special_ndtri.py                      | test_special_ndtri                                                     |      1 |       0 |        1 |
| tests/test_special_ndtri.py                      | test_special_ndtri_edge_values                                         |      1 |       0 |        1 |
| tests/test_special_ndtri.py                      | test_special_ndtri_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_special_ndtri.py                      | test_special_ndtri_unsupported_dtype                                   |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py           | test_special_xlog1py_backward                                          |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py           | test_special_xlog1py_backward_edge                                     |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py           | test_special_xlog1py_backward_non_contiguous                           |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py           | test_special_xlog1py_backward_scalar                                   |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py           | test_special_xlog1py_backward_needs_input_grad                         |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_all_size_one_dims                                         |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_dim                                                       |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_dims                                                      |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_noncontiguous_layout                                      |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_result_writes_through_to_input                            |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_backward                                                  |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_out_of_range_dim_raises                                   |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_out_of_range_dims_raises                                  |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_duplicate_dims_raises                                     |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_rejects_non_tensor                                        |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward                                                 |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward_dim                                             |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward_dispatch                                        |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward_mean_only_nonfinite_std                         |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward_complex                                         |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward_cpu_scope                                       |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims                                                          |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_negative_dims                                            |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_non_contiguous                                           |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_scalar_and_empty                                         |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_storage_offset_preserved                                 |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_shares_storage                                           |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_autograd                                                 |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_invalid_dims                                             |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_tan_backward                                                      |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_tan_backward_zero                                                 |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_torch_tan_dispatches_to_gems                                      |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_torch_tan_cpu_autograd_isolated                                   |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_tan_backward_strided                                              |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_tan_backward_first_order_only                                     |      1 |       0 |        1 |
| tests/test_threshold.py                          | test_threshold                                                         |      1 |       0 |        1 |
| tests/test_threshold.py                          | test_threshold_backward                                                |      1 |       0 |        1 |
| tests/test_trace.py                              | test_trace                                                             |      1 |       0 |        1 |
| tests/test_triton_lang_helper.py                 | test_patch_missing_nearbyint_uses_rint                                 |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors                                           |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors_metadata                                  |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors_strided_flat                              |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors_exceeds_flat                              |      1 |       0 |        1 |
| tests/test_unique_dim.py                         | test_unique_dim_int                                                    |      1 |       0 |        1 |
| tests/test_unique_dim.py                         | test_unique_dim_float                                                  |      1 |       0 |        1 |
| tests/test_unique_dim.py                         | test_unique_dim_returns_three_tensors                                  |      1 |       0 |        1 |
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
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_nonfinite_cpu_reference              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_extreme_positive_scales              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py  | test_upsample_nearest_exact3d_backward                                 |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py  | test_upsample_nearest_exact3d_backward_noncontiguous                   |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py  | test_upsample_nearest_exact3d_backward_grad_input                      |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean                                                          |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_operator_contract_var_mean_partial_precision                      |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_large_partial_precision_and_gradient                     |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_backward_centered_partial_coordinates                    |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_backward_short_center_zero_offset                        |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_welford_empty_partial_identity                           |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_operator_contract_var_mean_empty_and_scalar                       |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_normalizes_dims                                          |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_host_rejects_invalid_dims                                |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_host_rejects_unsupported_dtype                           |      1 |       0 |        1 |
| tests/test_vstack.py                             | test_accuracy_vstack                                                   |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zeros                                                             |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_inplace_boundaries_exact                                     |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_overwrites_special_values_exact                              |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_noncontiguous_storage_exact                                  |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_repeated_calls_exact                                         |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zeros_factory_poisoned_allocation_exact                           |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_launch_core_dim_limit                                        |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_real_large_input_exact                                       |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_capped_grid_covers_all_tiles_exact                           |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zeros_factory_capped_grid_exact                                   |      1 |       0 |        1 |
| tests/test_sinh.py                               | test_sinh_spec_fp8                                                     |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl_uncoalesced_coo                             |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl_duplicate_columns                           |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl_unsorted_columns                            |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl_nonfinite_other                             |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py              | test_sparse_mm_reduce_impl_rejects_block_layouts                       |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py                  | test_special_bessel_y1                                                 |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py                  | test_special_bessel_y1_small_int                                       |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py                  | test_special_bessel_y1_rejects_fp8                                     |      0 |       1 |        1 |
| tests/test_special_erfinv.py                     | test_special_erfinv_float8                                             |      0 |       1 |        1 |
| tests/test_squeeze.py                            | test_squeeze_keeps_conjugate_bit                                       |      0 |       1 |        1 |
| tests/test_tan_backward.py                       | test_tan_float64_precision                                             |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_fp64_opmath                          |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_unsupported_fp64                     |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_klx_explicit_scale_edges                                          |      0 |       1 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py  | test_upsample_nearest_exact3d_backward_uint8                           |      0 |       1 |        1 |
| tests/test_var_mean.py                           | test_operator_contract_var_mean_strided_fp64                           |      0 |       1 |        1 |
| tests/test_zeros.py                              | test_zero_launch_grid_capped_at_program_limit                          |      0 |       1 |        1 |
| tests/test_zeros.py                              | test_zero_capped_grid_covers_all_tiles                                 |      0 |       1 |        1 |
| TOTAL                                            |                                                                        |    162 |      19 |      181 |
