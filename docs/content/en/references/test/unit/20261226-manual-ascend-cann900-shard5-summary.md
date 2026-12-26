|                             filepath                              |                                 function                                 | passed | skipped | SUBTOTAL |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/ppu/test_gemm_prune_keywords.py                             | tests/ppu/test_gemm_prune_keywords.py                                    |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                             | test_cuda_runtime_owns_visibility_and_tensor_operations                  |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                             | test_hip_runtime_uses_rocm_visibility_names_without_changing_torch_api   |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                             | test_maca_runtime_uses_metax_visibility_without_changing_torch_api       |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                             | test_musa_runtime_uses_mthreads_visibility_and_torch_api                 |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                             | test_runtime_rejects_missing_or_empty_device_api                         |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                             | test_runtime_metadata_keeps_architecture_separate_from_platform          |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                             | test_runtime_resolves_benchmark_only_through_triton_boundary             |      0 |       1 |        1 |
| tests/flagtune/test_published_regression.py                       | test_published_regression                                                |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                       | test_scaled_mm_v2                                                        |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                       | test_scaled_mm_v2_bias                                                   |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                       | test_scaled_mm_v2_vs_torch                                               |      0 |       1 |        1 |
| tests/test_acos.py                                                | test_acos_backward_fused_kernel_count                                    |      0 |       1 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_fused_kernel_count                                   |      0 |       1 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_fp64_cancellation                                    |      0 |       1 |        1 |
| tests/test_all.py                                                 | test_all_dim_keeps_nvidia_dense_provider                                 |      0 |       1 |        1 |
| tests/test_angle.py                                               | test_angle_backward_complex                                              |      0 |       1 |        1 |
| tests/test_angle.py                                               | test_angle_backward_zero_and_axes                                        |      0 |       1 |        1 |
| tests/test_angle.py                                               | test_angle_backward_single_kernel                                        |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_float8_byte_path                           |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_float8_byte_path                       |      0 |       1 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_large_contiguous                                     |      0 |       1 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_broadcast_reduction                                  |      0 |       1 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_fp64                                  |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                                    | test_bf16_stable_rows                                                    |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                                    | test_torch_sort_stable_dispatches_bf16_rows                              |      0 |       1 |        1 |
| tests/test_bitwise_and_tensor.py                                  | test_bitwise_and_tensor_                                                 |      0 |       1 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short_strided                                                  |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_registered_reduction                                        |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_cast_before_reduce                                |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex128_reduction_low_precision_rounding                         |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_mean_integer_dtype_guard                                    |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_scalar_and_empty                                  |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_multiple_dims                                     |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_sum_public_out_flags_and_stride                             |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_sum_strided_view_input_and_out                              |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_sum_out_resize_and_input_alias                              |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_sum_empty_zero_stride_out                                   |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_real_input_complex_sum_out_infers_dtype                             |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_multiple_partial_stages                           |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_nonfinite_device_contract                         |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_metax_complex64_global_product                                      |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_legal_graph_replay                                |      0 |       1 |        1 |
| tests/test_convolution_double_backward_fast.py                    | test_convolution_double_backward_fast_path                               |      0 |       1 |        1 |
| tests/test_convolution_double_backward_fast.py                    | test_convolution_double_backward_fast_path_presence                      |      0 |       1 |        1 |
| tests/test_convolution_double_backward_fast.py                    | test_convolution_double_backward_negative_padding                        |      0 |       1 |        1 |
| tests/test_cumsum_.py                                             | test_enflame_cumsum_integer_promotion                                    |      0 |       1 |        1 |
| tests/test_cumsum_.py                                             | test_enflame_cumsum_word_carry_and_modular_overflow                      |      0 |       1 |        1 |
| tests/test_cumsum_.py                                             | test_enflame_cumsum_out_strided_copy_contract                            |      0 |       1 |        1 |
| tests/test_cumsum_.py                                             | test_gcu300_cumsum_int64_strided_output_layouts                          |      0 |       1 |        1 |
| tests/test_ge_.py                                                 | test_ge__unsupported_dtype                                               |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_complex                                                 |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_trivial_complex                                         |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_batch_complex                                           |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_uplo_upper_complex                                      |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_complex_global                                          |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_underlying_linalg_eigh_no_vectors_complex_global                    |      0 |       1 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_complex_not_implemented                        |      0 |       1 |        1 |
| tests/test_linear.py                                              | test_review_linear_mthreads_bias_guard_before_copy                       |      0 |       1 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_fp64_precision                                   |      0 |       1 |        1 |
| tests/test_mH.py                                                  | test_mH_complex                                                          |      0 |       1 |        1 |
| tests/test_mH.py                                                  | test_mH_0d_warns_and_conjugates                                          |      0 |       1 |        1 |
| tests/test_metax_index_offset.py                                  | test_metax_index_large_state_stride                                      |      0 |       1 |        1 |
| tests/test_mkldnn_rnn_layer.py                                    | test_mkldnn_rnn_layer                                                    |      0 |       1 |        1 |
| tests/test_mkldnn_rnn_layer.py                                    | test_mkldnn_rnn_layer_direct_wrapper                                     |      0 |       1 |        1 |
| tests/test_mkldnn_rnn_layer.py                                    | test_mkldnn_rnn_layer_direct_backward                                    |      0 |       1 |        1 |
| tests/test_narrow_copy_backward_kunlunxin.py                      | test_large_backward                                                      |      0 |       1 |        1 |
| tests/test_narrow_copy_backward_kunlunxin.py                      | test_large_backward_layouts                                              |      0 |       1 |        1 |
| tests/test_narrow_copy_backward_kunlunxin.py                      | test_backward_scatter_cache_alignment                                    |      0 |       1 |        1 |
| tests/test_ne_backward_.py                                        | test_nondefault_stream                                                   |      0 |       1 |        1 |
| tests/test_ne_backward_.py                                        | test_graph_replay                                                        |      0 |       1 |        1 |
| tests/test_nll_loss_backward.py                                   | test_nondefault_stream                                                   |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_shapes                                                  |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_dtypes                                                  |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_dst_types                                               |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_scale_alg                                               |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_block_sizes                                             |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_batched_input                                           |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_boundary_blocks                                         |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_scale_shape                                                         |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_should_use_triton_returns_bool                                      |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_pick_rows_valid                                                     |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_reuse                                                          |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_repr                                                           |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_shape_mismatch_raises                                          |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_dst_type_raises                                             |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_scale_alg_raises                                            |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_block_size_raises                                           |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_round_mode_raises                                           |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_axis_raises                                                 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_1d_input_raises                                                     |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_non_contiguous_input                                                |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_dtype_fp8_e4m3                                               |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_dtype_fp8_e5m2                                               |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_shape                                                        |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_device                                                       |      0 |       1 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_float64_preserves_bits               |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_complex                                                       |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_complex_strided_copy_path                                     |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_lazy_conj_bit_kept_on_view_path                               |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_strided_offset_lazy_bits                                      |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_bfloat16_lazy_neg_copy                                        |      0 |       1 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_spec_fp8                                                  |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu                                                            |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu_direct_wrapper                                             |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu_direct_backward                                            |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu_large_hidden                                               |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_evas_rsub_wide_integer                                              |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_tensor                                                |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_scalar                                                |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_noncontiguous                                         |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_single_kernel                                         |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_mixed_dtype_broadcast                                 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps_negative_nonsquare        |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_kunlunxin_flash_negative_tail                                       |      0 |       1 |        1 |
| tests/test_sinh.py                                                | test_sinh_spec_fp8                                                       |      0 |       1 |        1 |
| tests/core/test_override_name_mismatch.py                         | test_unused_overrides_lists_injected_but_never_called                    |      1 |       0 |        1 |
| tests/core/test_override_name_mismatch.py                         | test_unused_overrides_empty_once_the_candidate_runs                      |      1 |       0 |        1 |
| tests/core/test_override_name_mismatch.py                         | test_unused_overrides_ignores_programmatic_overrides                     |      1 |       0 |        1 |
| tests/core/test_override_name_mismatch.py                         | test_report_is_withheld_when_an_override_name_did_not_match              |      1 |       0 |        1 |
| tests/core/test_override_name_mismatch.py                         | test_report_writer_is_untouched_when_every_override_matched              |      1 |       0 |        1 |
| tests/core/test_override_name_mismatch.py                         | test_non_timing_modes_do_not_treat_overrides_as_mistakes                 |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_contiguous                                      |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_non_contiguous                                  |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_transposed_and_expanded                         |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_levels                                          |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_mutation_through_view                           |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_dispatch_stability                              |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_inference_tensor                                |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_scalar_and_empty                                |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_dtype_dispatch                                  |      1 |       0 |        1 |
| tests/test_acos.py                                                | test_acos                                                                |      1 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward                                                       |      1 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_registered_dispatch                                   |      1 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_special_values                                        |      1 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_noncontiguous                                         |      1 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_empty                                                 |      1 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_accuracy                                        |      1 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_list_output_size                                |      1 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_edge_cases                                      |      1 |       0 |        1 |
| tests/test_add_rms_norm.py                                        | test_add_rms_norm                                                        |      1 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv                                                               |      1 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_out                                                           |      1 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward                                                      |      1 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_broadcast_bias                                       |      1 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_single_input                                         |      1 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_empty_dimensions                                     |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all                                                                 |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim                                                             |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dims                                                            |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_reduction_limits                                                |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_scalar_and_tail_accuracy                                        |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_grid_stride_accuracy                                            |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_stage_one_every_tile_accuracy                                   |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_stage_two_multitile_accuracy                                    |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_real_core_dim_and_ub_limits                                     |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_noncontiguous_accuracy                                          |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_empty_identity_without_launch                                   |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_floating_truth_accuracy                                         |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim_and_dims_exact_accuracy                                     |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim_nested_loops_accuracy                                       |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim_tail_masks_review                                           |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_operator_contract_all_transposed                                    |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_operator_contract_all_empty_axes                                    |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_operator_contract_all_uint8_global                                  |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_operator_contract_all_empty_axes_no_reduce_launch                   |      1 |       0 |        1 |
| tests/test_all.py                                                 | test_all_global_layout_includes_only_logical_values                      |      1 |       0 |        1 |
| tests/test_angle.py                                               | test_angle                                                               |      1 |       0 |        1 |
| tests/test_angle.py                                               | test_angle_backward_real                                                 |      1 |       0 |        1 |
| tests/test_angle.py                                               | test_angle_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_angle.py                                               | test_angle_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_arcsinh.py                                             | test_arcsinh                                                             |      1 |       0 |        1 |
| tests/test_arcsinh.py                                             | test_arcsinh_out                                                         |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy                                            |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_default_storage_offset                     |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_noncontiguous                          |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_resizes                                |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_aliases_input                          |      1 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                  |      1 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward                                                      |      1 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_singular                                             |      1 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_backward_real_dispatch                                              |      1 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_backward_uses_gems_compute                                          |      1 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_bf16_broadcast_rounding                              |      1 |       0 |        1 |
| tests/test_avg_pool2d.py                                          | test_avg_pool2d                                                          |      1 |       0 |        1 |
| tests/test_avg_pool2d.py                                          | test_avg_pool2d_backward                                                 |      1 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward                                       |      1 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_output_mask                           |      1 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_noncontiguous                         |      1 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_requires_running_stats                |      1 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_via_autograd                          |      1 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_mixed_dtype                           |      1 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_chunked_mask                          |      1 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_empty_dimension                       |      1 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_empty_partial_mask                    |      1 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                                  | test_bitwise_and_tensor                                                  |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift_                                                |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__shapes                                         |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__ranges                                         |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__counts                                         |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__broadcast                                      |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__bools                                          |      1 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize                                                           |      1 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_right                                                     |      1 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_int32                                                     |      1 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_boundary_cases                                            |      1 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_noncontiguous_input                                       |      1 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_matching_dtypes                                           |      1 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short                                                          |      1 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short_complex_real_component                                   |      1 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward                                                       |      1 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward_saturation                                            |      1 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward_                                                      |      1 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward__leaf_error_preserves_input                           |      1 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu__backward_saturation                                           |      1 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_backward_real_dispatch                                              |      1 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_backward_uses_gems_compute                                          |      1 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_inplace_saved_version_is_checked                                    |      1 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_cached_numeric_backward_uses_new_gradients                          |      1 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_numeric_backward_cached_launch_uses_forward_stream                  |      1 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_inplace_saved_result_layout                                    |      1 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp                                                               |      1 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp_                                                              |      1 |       0 |        1 |
| tests/test_clamp.py                                               | test_ascend_fp64_scalar_clamp_and_grad                                   |      1 |       0 |        1 |
| tests/test_clamp.py                                               | test_ascend_fp64_scalar_clamp_inplace_alias                              |      1 |       0 |        1 |
| tests/test_clamp.py                                               | test_ascend_fp64_clamp_lone_nan_bound                                    |      1 |       0 |        1 |
| tests/test_clamp.py                                               | test_ascend_fp64_tensor_clamp                                            |      1 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp_preserves_wide_values                                         |      1 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp_scalar_checks_finite_overflow                                 |      1 |       0 |        1 |
| tests/test_clamp.py                                               | test_ascend_clamp_max_inplace_checks_finite_overflow                     |      1 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward                                                      |      1 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_noncontiguous_grad                                   |      1 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_noncontiguous_input                                  |      1 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_memory_format                                        |      1 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_dtype_mismatched_grad                                |      1 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_backward_accumulates_into_grad                       |      1 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_empty                                                |      1 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_is_an_identity_pass_through                          |      1 |       0 |        1 |
| tests/test_conv1d.py                                              | test_conv1d                                                              |      1 |       0 |        1 |
| tests/test_conv1d.py                                              | test_conv1d_padding                                                      |      1 |       0 |        1 |
| tests/test_conv1d.py                                              | test_conv1d_dilation                                                     |      1 |       0 |        1 |
| tests/test_conv_transpose1d.py                                    | test_conv_transpose1d                                                    |      1 |       0 |        1 |
| tests/test_conv_transpose1d.py                                    | test_conv_transpose1d_bias                                               |      1 |       0 |        1 |
| tests/test_conv_transpose1d.py                                    | test_conv_transpose1d_groups                                             |      1 |       0 |        1 |
| tests/test_corrcoef.py                                            | test_corrcoef                                                            |      1 |       0 |        1 |
| tests/test_corrcoef.py                                            | test_corrcoef_1d                                                         |      1 |       0 |        1 |
| tests/test_corrcoef.py                                            | test_corrcoef_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_cross_entropy_loss.py                                  | test_cross_entropy_loss_indices                                          |      1 |       0 |        1 |
| tests/test_cross_entropy_loss.py                                  | test_cross_entropy_loss_probabilities                                    |      1 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward                                |      1 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward_empty_batch                    |      1 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward_reaches_autograd               |      1 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward_through_dispatcher             |      1 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward_wide_channels                  |      1 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward_honours_allow_tf32             |      1 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_cumsum_                                                             |      1 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_operator_contract_cumsum_inplace_dtype_and_strided_alias            |      1 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_operator_contract_cumsum_boolean_shortcuts                          |      1 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_ascend_cumsum_narrow_strided_offset                                 |      1 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_cumsum_inplace_strided_double_preserves_low_bits                    |      1 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_ascend_cumsum_double_registered_variants                            |      1 |       0 |        1 |
| tests/test_dgeglu.py                                              | test_dgeglu                                                              |      1 |       0 |        1 |
| tests/test_digmma.py                                              | test_digamma_                                                            |      1 |       0 |        1 |
| tests/test_dot.py                                                 | test_dot                                                                 |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_portable_abi                             |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_preserves_nibble_bytes_and_segment_order |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_noncontiguous_inputs                     |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_zero_out_features                        |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_rejects_invalid_contract                 |      1 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_rejects_device_mismatch                  |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward                                           |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward_use_gems_entry                            |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward_general_p_and_duplicates                  |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward_renorm_bridge                             |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward_fused_threshold_and_noncontiguous         |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward_autograd_bridge_threshold                 |      1 |       0 |        1 |
| tests/test_equal.py                                               | test_equal                                                               |      1 |       0 |        1 |
| tests/test_equal.py                                               | test_equal_integer_precision                                             |      1 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential                                                         |      1 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential_moments                                                 |      1 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential_far_left_tail                                           |      1 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward                 |      1 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_mask_semantics  |      1 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_noncontiguous   |      1 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_empty           |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift                                                       |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift_int_dim                                               |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift_empty                                                 |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift_scalar                                                |      1 |       0 |        1 |
| tests/test_flip.py                                                | test_flip_backward                                                       |      1 |       0 |        1 |
| tests/test_flip.py                                                | test_flip_backward_empty_or_singleton                                    |      1 |       0 |        1 |
| tests/test_flip.py                                                | test_flip                                                                |      1 |       0 |        1 |
| tests/test_flip.py                                                | test_flip_with_non_dense_input                                           |      1 |       0 |        1 |
| tests/test_fmod_scalar_.py                                        | test_fmod_scalar_inplace_int16                                           |      1 |       0 |        1 |
| tests/test_fmod_scalar_.py                                        | test_fmod_scalar_inplace_ascend                                          |      1 |       0 |        1 |
| tests/test_fmod_scalar_.py                                        | test_fmod_scalar_inplace_byte_ascend                                     |      1 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                               | test_fractional_max_pool2d                                               |      1 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                               | test_fractional_max_pool2d_backward                                      |      1 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py             | test_functional_sym_constrain_range_for_size                             |      1 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fake_quant.py                     | test_accuracy_fused_moving_avg_obs_fake_quant                            |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__tensor                                                          |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__scalar                                                          |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__backward                                                        |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__backward_other                                                  |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__backward_view                                                   |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__scalar_backward                                                 |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__backward_rejects_leaf                                           |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__scalar_backward_rejects_leaf                                    |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__special_values                                                  |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__aliased_operand                                                 |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__view_receiver                                                   |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge__invalid_operand                                                 |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge_empty_rejects_invalid_broadcast                                  |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge_illegal_view_does_not_overwrite_storage                          |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge_backward_public_api                                              |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge_plan_distinguishes_equal_shapes_with_different_strides           |      1 |       0 |        1 |
| tests/test_ge_.py                                                 | test_ge_broadcast_only_other_requires_grad                               |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward                                            |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_accuracy_grid_sampler_2d_backward_grad_input_only                   |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_accuracy_grid_sampler_2d_backward_grad_grid_only                    |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward_out_of_range_grid                          |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward_bicubic_raises                             |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward_reflection_boundaries                      |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                          | test_gt_scalar_                                                          |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                          | test_gt_scalar__byte                                                     |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                          | test_gt_scalar__float_range                                              |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                          | test_gt_scalar__int_range                                                |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                          | test_gt_scalar__float_scalar_params                                      |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                          | test_gt_scalar__int_scalar_params                                        |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                          | test_gt_scalar__same_value_extremes                                      |      1 |       0 |        1 |
| tests/test_hardswish_backward.py                                  | test_hardswish_backward                                                  |      1 |       0 |        1 |
| tests/test_hinge_embedding_loss.py                                | test_hinge_embedding_loss                                                |      1 |       0 |        1 |
| tests/test_huber_loss.py                                          | test_huber_loss                                                          |      1 |       0 |        1 |
| tests/test_huber_loss.py                                          | test_huber_loss_out                                                      |      1 |       0 |        1 |
| tests/test_igamma.py                                              | test_igamma                                                              |      1 |       0 |        1 |
| tests/test_im2col_backward.py                                     | test_im2col_backward                                                     |      1 |       0 |        1 |
| tests/test_index_select_backward.py                               | test_index_select_backward                                               |      1 |       0 |        1 |
| tests/test_index_select_backward.py                               | test_index_select_backward_1d                                            |      1 |       0 |        1 |
| tests/test_ior_tensor.py                                          | test_ior_tensor                                                          |      1 |       0 |        1 |
| tests/test_isinf.py                                               | test_isinf                                                               |      1 |       0 |        1 |
| tests/test_kl_div.py                                              | test_kl_div                                                              |      1 |       0 |        1 |
| tests/test_kl_div.py                                              | test_kl_div_zero_target                                                  |      1 |       0 |        1 |
| tests/test_kl_div.py                                              | test_kl_div_broadcast                                                    |      1 |       0 |        1 |
| tests/test_kl_div.py                                              | test_kl_div_functional                                                   |      1 |       0 |        1 |
| tests/test_less.py                                                | test_less                                                                |      1 |       0 |        1 |
| tests/test_less.py                                                | test_less_scalar                                                         |      1 |       0 |        1 |
| tests/test_lift_fresh_copy.py                                     | test_accuracy_lift_fresh_copy                                            |      1 |       0 |        1 |
| tests/test_lift_fresh_copy.py                                     | test_accuracy_lift_fresh_copy_low_precision                              |      1 |       0 |        1 |
| tests/test_lift_fresh_copy.py                                     | test_accuracy_lift_fresh_copy_empty                                      |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_2x2_kernel                                              |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_jacobi                                                  |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_batch_2x2_kernel                                        |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_batch_jacobi                                            |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_trivial                                                 |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_batch_trivial                                           |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_2x2_low_precision                                       |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_uplo_upper                                              |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_jacobi_global                                           |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_ascending_order                                         |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_nonsquare_raises                                        |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_underlying_linalg_eigh                                              |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_underlying_linalg_eigh_no_vectors                                   |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_underlying_linalg_eigh_no_vectors_2x2                               |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_underlying_linalg_eigh_no_vectors_global                            |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_gradients                                      |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_matches_closed_form_exactly                    |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_tiled_path_matches_fused                       |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_closed_form                                    |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_eigenvalue_only                                |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_batched                                        |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_uplo                                           |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_uses_autograd_function                         |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_requires_grad_mode                             |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_compute_v_false                                |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_trivial                                        |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_non_contiguous_grad                            |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_expanded_grad                                  |      1 |       0 |        1 |
| tests/test_linalg_eigh.py                                         | test_linalg_eigh_backward_repeated_eigenvalues_non_finite                |      1 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward                                               |      1 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward_single_input                                  |      1 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward_noncontiguous                                 |      1 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward_large                                         |      1 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward_conditioning                                  |      1 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                               | test_linalg_lstsq_backward_residuals                                     |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_random                                            |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_random_batch                                      |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_large_norm                                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_tiny_norm                                         |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_multitile_a6                                      |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_nan                                               |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_batch_consistency                                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_diagonal                                          |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_zero                                              |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_one_by_one                                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_empty                                             |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_non_contiguous                                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_errors                                            |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_out                                               |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                   | test_linalg_matrix_exp_out_errors                                        |      1 |       0 |        1 |
| tests/test_linalg_slogdet.py                                      | test_linalg_slogdet                                                      |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_2d_with_bias                                                 |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_2d_without_bias                                              |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_3d_with_bias                                                 |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_1d_with_bias                                                 |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_bias_cancellation                                            |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_nonvector_bias                                               |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_nonvector_bias_graph                                         |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_nonvector_bias_cancellation                                  |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_operator_contract_linear_noncontiguous_batches                      |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_operator_contract_linear_bias_stride                                |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_operator_contract_linear_empty                                      |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_operator_contract_linear_single_split_epilogue                      |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_review_linear_broadcast_bias                                        |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_review_linear_nd_bias_version_contract                              |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_review_linear_bias_shape_guard                                      |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_review_linear_ascend_legal_bias_dispatch                            |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_vendor_host_validation                                       |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward                                                        |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_direct                                                 |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_special_values                                         |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_permuted_3d                                            |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_empty                                                  |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_reused_graph_unaligned_gradient                        |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp                                                           |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_out                                                       |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward                                                  |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_broadcast                                        |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_single_input                                     |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_special_values                                   |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_entry_contract                                   |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_mixed_dtype                                      |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_autograd_broadcast                               |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_rejects_complex                                  |      1 |       0 |        1 |
| tests/test_logaddexp.py                                           | test_logaddexp_backward_empty_broadcast                                  |      1 |       0 |        1 |
| tests/test_logit.py                                               | test_logit                                                               |      1 |       0 |        1 |
| tests/test_logit.py                                               | test_logit_                                                              |      1 |       0 |        1 |
| tests/test_logit.py                                               | test_logit_out                                                           |      1 |       0 |        1 |
| tests/test_logit.py                                               | test_logit_out_non_contiguous_out                                        |      1 |       0 |        1 |
| tests/test_mH.py                                                  | test_mH                                                                  |      1 |       0 |        1 |
| tests/test_mH.py                                                  | test_mH_non_contiguous                                                   |      1 |       0 |        1 |
| tests/test_mH.py                                                  | test_mH_write_through_view                                               |      1 |       0 |        1 |
| tests/test_mH.py                                                  | test_mH_1d_raises                                                        |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                      | test_masked_softmax_mask_type_2                                          |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                      | test_masked_softmax_mask_type_1                                          |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                      | test_masked_softmax_mask_type_0                                          |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                      | test_masked_softmax_dispatch                                             |      1 |       0 |        1 |
| tests/test_matrix_exp_backward.py                                 | test_matrix_exp_backward                                                 |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim                                                             |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_int_dtype                                                   |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_intlist_overload                                            |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_identity                                                    |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_result_aliases_input                                        |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_non_contiguous_input                                        |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_empty_tensor                                                |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_autograd                                                    |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_out_of_range                                                |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_destination_out_of_range                                    |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_length_mismatch                                             |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_repeated_axis                                               |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_0d_out_of_range                                             |      1 |       0 |        1 |
| tests/test_mvlgamma.py                                            | test_mvlgamma                                                            |      1 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_backward                                                            |      1 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_leaf_not_modified                                                   |      1 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_zero_gradient_ownership                                             |      1 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_inplace_ne_respects_each_gradient_requirement                       |      1 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_dense_self_and_other_gradients                                      |      1 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_inplace_broadcast_cannot_expand_destination                         |      1 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_inference_skips_backward_plan_and_updates_version                   |      1 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_no_grad_leaf_and_leaf_view_error_are_native_compatible              |      1 |       0 |        1 |
| tests/test_ne_backward_.py                                        | test_zero_backward_active_backend_stream                                 |      1 |       0 |        1 |
| tests/test_nested_sum_backward.py                                 | test_nested_sum_backward                                                 |      1 |       0 |        1 |
| tests/test_nested_sum_backward.py                                 | test_nested_sum_backward_edge                                            |      1 |       0 |        1 |
| tests/test_nested_sum_backward.py                                 | test_nested_sum_backward_non_contiguous                                  |      1 |       0 |        1 |
| tests/test_new_full.py                                            | test_new_full                                                            |      1 |       0 |        1 |
| tests/test_nll_loss_backward.py                                   | test_backward                                                            |      1 |       0 |        1 |
| tests/test_nll_loss_backward.py                                   | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_nll_loss_backward.py                                   | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                                     | test_norm_except_dim                                                     |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                                     | test_norm_except_dim_dim                                                 |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                                     | test_norm_except_dim_pow                                                 |      1 |       0 |        1 |
| tests/test_or_tensor.py                                           | test_or_tensor                                                           |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_single                               |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_multi                                |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_infers_terminal_total_L              |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_empty_output                         |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_noncontiguous_dense                  |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_float16_preserves_bits               |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_validation                           |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                      | test_padded_dense_to_jagged_forward_revalidates_mutated_offsets          |      1 |       0 |        1 |
| tests/test_pixel_unshuffle.py                                     | test_pixel_unshuffle                                                     |      1 |       0 |        1 |
| tests/test_pixel_unshuffle.py                                     | test_pixel_unshuffle_out                                                 |      1 |       0 |        1 |
| tests/test_polygamma.py                                           | test_polygamma                                                           |      1 |       0 |        1 |
| tests/test_polygamma.py                                           | test_polygamma_wide_domain                                               |      1 |       0 |        1 |
| tests/test_polygamma.py                                           | test_polygamma_out                                                       |      1 |       0 |        1 |
| tests/test_polygamma.py                                           | test_polygamma_                                                          |      1 |       0 |        1 |
| tests/test_rand.py                                                | test_rand                                                                |      1 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel                                                               |      1 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_contiguous_view_path                                          |      1 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_copy_path                                                     |      1 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_copy_path_ranks                                               |      1 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_neg_materialized_value                                        |      1 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_autograd                                                      |      1 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_rejects_non_tensor                                            |      1 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_rejects_sparse_layout                                         |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d                                                    |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_list_padding                                       |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_empty_padding                                      |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_4d_input                                           |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_out                                                |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_layout_and_crop                             |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_writes_out                                  |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_interleaved                                 |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_out_alias                                   |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_wide                                        |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_large_strided                               |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_self_int                                          |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_self_int_non_contiguous                           |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_tensor                                            |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_self_tensor                                       |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as                                                           |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_                                                          |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_mismatched_numel                                          |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_broadcastable                                         |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__non_broadcastable                                        |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_empty                                                     |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_contiguous                                            |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_contiguous_template                                   |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_spec_shapes                                               |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__spec_shapes                                              |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_broadcast_spec_dtype                                  |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_error_numel_spec                                          |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_valid_numel_spec                                          |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_empty_spec_dtype                                          |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_contiguous_spec_dtype                                 |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_spec_model_shapes                                         |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__spec_model_shapes                                        |      1 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__valid_numel_spec                                         |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                       | test_rowwise_prune                                                       |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                       | test_rowwise_prune_all_kept                                              |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                       | test_rowwise_prune_none_kept                                             |      1 |       0 |        1 |
| tests/test_rsub.py                                                | test_rsub_tensor                                                         |      1 |       0 |        1 |
| tests/test_rsub.py                                                | test_rsub_scalar                                                         |      1 |       0 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_registered_dispatch                                   |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps                           |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps_all_negative_logits       |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps_weights_match_output      |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_src                                                         |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_                                                        |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_2d_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add                                                         |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_2d                                                      |      1 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_src_                                                        |      1 |       0 |        1 |
| tests/test_select_backward.py                                     | test_select_backward                                                     |      1 |       0 |        1 |
| tests/test_select_backward.py                                     | test_select_backward_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_select_backward.py                                     | test_select_backward_small_and_edge                                      |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign                                                                |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out                                                            |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_                                                               |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__noncontiguous                                                 |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__preserves_view_storage                                        |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__all_16bit_values                                              |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__fp32_wave_storage                                             |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__sparse_matrix_window                                          |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__small_bf16_encodings                                          |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__leaf_rejected_before_write                                    |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__protected_view                                                |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__nonleaf_view_gradient                                         |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__direct_autograd                                               |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__direct_boundaries                                             |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__inference_guard                                               |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__persistent_offset                                             |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign__aligned_pipeline_tail                                         |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_special_values                                                 |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_noncontiguous                                                  |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_noncontiguous                                              |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_resizes_empty_tensor                                       |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_rejects_mismatched_dtype                                   |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_empty                                                          |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_rejects_complex                                                |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_special_values                                             |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_int64_extremes                                      |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_dynamic_shapes                                      |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_strides_and_alias                                   |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_dense_alias                                         |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_rejects_partial_overlap                             |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_narrow_strides                                      |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_2d_tiles                                            |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_negative_view_signed_zero                           |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_sliced_storage                                      |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_rejects_expanded_output                             |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_rejects_overlap_before_resize                       |      1 |       0 |        1 |
| tests/test_sign.py                                                | test_sign_out_ascend_resize_shared_storage                               |      1 |       0 |        1 |
| tests/test_sinh.py                                                | test_sinh                                                                |      1 |       0 |        1 |
| tests/test_sinh.py                                                | test_sinh_large_values                                                   |      1 |       0 |        1 |
| tests/test_sinh.py                                                | test_sinh_                                                               |      1 |       0 |        1 |
| tests/test_sinh.py                                                | test_sinh_spec_float                                                     |      1 |       0 |        1 |
| tests/test_sinh.py                                                | test_sinh_spec_int_promote                                               |      1 |       0 |        1 |
| tests/test_sinh.py                                                | test_sinh__spec                                                          |      1 |       0 |        1 |
| tests/test_sinh.py                                                | test_sinh_special_values                                                 |      1 |       0 |        1 |
| tests/test_sinh.py                                                | test_sinh_scalar_params                                                  |      1 |       0 |        1 |
| tests/test_sinh.py                                                | test_sinh_int_extreme_values                                             |      1 |       0 |        1 |
| TOTAL                                                             |                                                                          |    492 |     116 |      608 |
|                   filepath                    |                         function                         | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------- | -------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/test_slow_conv_dilated3d_backward.py    | test_slow_conv_dilated3d_backward                        |      1 |      0 |       0 |        1 |
| tests/test_softplus.py                        | test_softplus                                            |      1 |      0 |       0 |        1 |
| tests/test_softplus.py                        | test_softplus_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py        | test_sparse_bsr_tensor_unsafe                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py        | test_sparse_bsr_tensor_unsafe_dtype                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py        | test_sparse_bsr_tensor_unsafe_skips_index_validation     |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl_selector                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl_dense_noncontiguous           |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl_rejects_strided_self          |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl_rejects_shape_mismatch        |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl_rejects_unknown_reduce        |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl_rejects_prod                  |      1 |      0 |       0 |        1 |
| tests/test_special_expm1.py                   | test_accuracy_special_expm1                              |      1 |      0 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py   | test_special_legendre_polynomial_p                       |      1 |      0 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py   | test_special_legendre_polynomial_p_various_n             |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_small_int                |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1                          |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_out                      |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_out_rejects_integral_out |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_zero_pole                |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_value_ranges             |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_int_grid                 |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_positive_grids           |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_scalar_params            |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_out_grid                 |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_out_zero_pole            |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_noncontiguous            |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py                                     |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_small_int                           |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_x_zero                              |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_y_nan                               |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_value_ranges                        |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_int_grid                            |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_y_boundary                          |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_inf_combos                          |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_params                              |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_broadcast                           |      1 |      0 |       0 |        1 |
| tests/test_square.py                          | test_square                                              |      1 |      0 |       0 |        1 |
| tests/test_square.py                          | test_square_                                             |      1 |      0 |       0 |        1 |
| tests/test_square.py                          | test_square_out                                          |      1 |      0 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward_dim                                    |      1 |      0 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward_dispatch                               |      1 |      0 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward_cpu_scope                              |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes_                                           |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__negative_dims                             |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__non_contiguous                            |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__scalar_and_empty                          |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__aliasing                                  |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__version_counter                           |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__version_counter_identity                  |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__invalid_dims                              |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__expanded_overlap                          |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__int_dtypes                                |      1 |      0 |       0 |        1 |
| tests/test_tan.py                             | test_tan                                                 |      1 |      0 |       0 |        1 |
| tests/test_tan.py                             | test_tan_                                                |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py            | test_thnn_fused_lstm_cell                                |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py            | test_thnn_fused_lstm_cell_with_bias                      |      1 |      0 |       0 |        1 |
| tests/test_topk_backward.py                   | test_topk_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss                                 |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_p1_eps                          |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_extremal_p                      |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_empty_feature_dim               |      1 |      0 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw               |      1 |      0 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw_with_offset   |      1 |      0 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw_edge_cases    |      1 |      0 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw_large         |      1 |      0 |       0 |        1 |
| tests/test_unique_consecutive.py              | test_accuracy_unique_consecutive                         |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_vjp                                                 |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_registered_forward_backward                         |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_masked_broadcast                                    |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_index_autograd                                      |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_negative_indices_forward_parity                     |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_masked_index_does_not_save_input_values             |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa_backward.py | test_upsample_bilinear2d_aa_backward                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact1d.py        | test_accuracy__upsample_nearest_exact1d                  |      1 |      0 |       0 |        1 |
| tests/test_view_copy.py                       | test_view_copy                                           |      1 |      0 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_end_to_end                            |      1 |      0 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_direct                                |      1 |      0 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_expanded_grad                         |      1 |      0 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_empty                                 |      1 |      0 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_forward_only_override                 |      1 |      0 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_rejected_call_preserves_data          |      1 |      0 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_version_increments_exactly_once       |      1 |      0 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_grid_capped_at_program_limit          |      1 |      0 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_keeps_cpu_autograd                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl_uncoalesced_coo               |      0 |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl_duplicate_columns             |      0 |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl_unsorted_columns              |      0 |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl_nonfinite_other               |      0 |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py           | test_sparse_mm_reduce_impl_rejects_block_layouts         |      0 |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py               | test_special_bessel_y1                                   |      0 |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py               | test_special_bessel_y1_small_int                         |      0 |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py               | test_special_bessel_y1_rejects_fp8                       |      0 |      0 |       1 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_float8                   |      0 |      0 |       1 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_float8                              |      0 |      0 |       1 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_fp8_grid                            |      0 |      0 |       1 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_broadcast_and_promotion         |      0 |      0 |       1 |        1 |
| tests/test_vander_kunlunxin.py                | test_vander_large_flat_offset                            |      0 |      0 |       1 |        1 |
| tests/test_std_backward.py                    | test_std_backward_complex                                |      0 |      1 |       0 |        1 |
| TOTAL                                         |                                                          |     88 |      1 |      13 |      102 |
