|                             filepath                             |                                  function                                   | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------- | --------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_prune_keywords.py                            | tests/ppu/test_gemm_prune_keywords.py                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_training_cli_requires_config_and_variant                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_training_cli_rejects_unsafe_variant                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_training_cli_rejects_negative_progress_interval                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_status_and_disabled_progress_have_explicit_output_contract             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_training_rejects_same_platform_with_different_architectures            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_training_exports_platform_identity_and_retained_architecture           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_routed_training_separates_model_dtype_groups                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_routed_training_excludes_unsupported_rows                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_routed_training_does_not_export_empty_or_failed_collection             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_collection_rows_are_flattened_to_streaming_training_jsonl              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_mul_collection_rows_reuse_derived_variant_inputs                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_collection_failure_uses_workload_not_model_input_dimensions            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_collection_failure_reports_missing_workload_dimensions                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_generic_config_timing_serialization_uses_triton_quantile_order         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_generic_config_progress_interval_handles_environment_values            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_worker_log_forwarding_buffers_partial_lines                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                            | test_worker_environment_contains_device_and_database_overrides              |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                      | test_scaled_mm_v2                                                           |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                      | test_scaled_mm_v2_bias                                                      |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                      | test_scaled_mm_v2_vs_torch                                                  |      0 |      0 |       1 |        1 |
| tests/test_acos.py                                               | test_acos_backward_fused_kernel_count                                       |      0 |      0 |       1 |        1 |
| tests/test_addmv.py                                              | test_addmv_backward_fused_kernel_count                                      |      0 |      0 |       1 |        1 |
| tests/test_addmv.py                                              | test_addmv_backward_fp64_cancellation                                       |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                              | test_angle_backward_complex                                                 |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                              | test_angle_backward_zero_and_axes                                           |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                              | test_angle_backward_single_kernel                                           |      0 |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                                    | test_accuracy_as_strided_copy_float8_byte_path                              |      0 |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                                    | test_accuracy_as_strided_copy_out_float8_byte_path                          |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                  | test_beam_search_score                                                      |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                  | test_beam_search_score_                                                     |      0 |      0 |       1 |        1 |
| tests/test_block_diag_backward.py                                | test_backward_uses_gems_compute                                             |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                         | test_cast_Float_complex                                                     |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                         | test_cast_Float_negative_view                                               |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                         | test_cast_Float_sparse                                                      |      0 |      0 |       1 |        1 |
| tests/test_clone.py                                              | test_clone_preserve_format_layout                                           |      0 |      0 |       1 |        1 |
| tests/test_clone.py                                              | test_clone_under_torch_compile                                              |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_broadcast                                             |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward                                                       |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_matches_parts                                         |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_reduces_parts                                         |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_noncontiguous_grad                                    |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_permuted_3d                                           |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_empty                                                 |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_no_shared_storage                                     |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_conjugated_grad                                       |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_rejects_invalid_broadcast                             |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_accuracy_conv_transpose2d_supported                                    |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_accuracy_conv_transpose2d_extended_parameters                          |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_invalid_groups_raise                                  |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_invalid_arguments_raise                               |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_unsupported_dtype_raise                               |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_unbatched_3d_matches_pytorch                          |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_noncontiguous_tensors_match_pytorch                   |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_singleton_nonunit_stride                                          |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_float8_e8m0fnu                                            |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_float8_e8m0fnu_to_float32                                 |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_functional_float8                                                 |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator                                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_identity                                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out                                        |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_non_contiguous                             |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_fp64_precision                             |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out_resizes                                |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out_non_contiguous                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out_rejects                                |      0 |      0 |       1 |        1 |
| tests/test_dstack.py                                             | test_dstack_mixed_real_complex                                              |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_hygon_alignment                                          |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_large_float64                                            |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_mthreads_launch                                          |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_iluvatar_max                                             |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_iluvatar_masked_indices                                  |      0 |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_native_dropout                                |      0 |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_cudnn_attention_backward_dense_empty_cumseq         |      0 |      0 |       1 |        1 |
| tests/test_hygon_remainder_signed_divisors.py                    | test_hygon_remainder_signed_divisors                                        |      0 |      0 |       1 |        1 |
| tests/test_isposinf.py                                           | test_isposinf_fp8                                                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm_mthreads_outlier_mean                                |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_mthreads_vendor_dispatch                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_statistics_dtype_matches_aten                               |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_contract                                                     |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_strides                                                      |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_special_values                                               |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_real_shape                                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_errors                                                       |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_exact_segments                                               |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_core_shapes                                                  |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_large_normalized_extents                                     |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_saved_statistics_backward                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm_fp32_statistics                                      |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_nvidia_paths                                                |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_fp32_affine_noncontiguous                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_empty_rows                                                  |      0 |      0 |       1 |        1 |
| tests/test_mH.py                                                 | test_mH_complex                                                             |      0 |      0 |       1 |        1 |
| tests/test_mH.py                                                 | test_mH_0d_warns_and_conjugates                                             |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_rejects_mismatched_k_before_launch                       |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_valid_dimensions_match_reference                         |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_matches_fp64_and_keeps_default_configs                   |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_registered_aten_path                                     |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_tuned_linear_capture_and_two_replays                                   |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_parameter_metadata_and_values_preserved                                |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_public_selection_exclusion_branches                                    |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_selection_metadata_rejections                                          |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_tuned_numerical_boundaries                                             |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_tuned_nonfinite_inputs                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8                                                            |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_repeated_outputs                                  |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_prequantized                                      |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_large_k_scales                                    |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_skinny_epilogue                                   |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_dense_reuse                                       |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_graph_updates                                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_scalar_graph_updates                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_empty                                                      |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_output_dtype                                               |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_independent_and_invalid_out                                |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_broadcast                                         |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_invalid_inputs_and_scales                                  |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_scalar_shapes                                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_scaled_mm_interface                               |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_default_dtype                                     |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_invalid_epilogue                                  |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_strided_epilogue                                  |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_hopper_external_scales                                     |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_hopper_torch_interface                                     |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_hopper_torch_rowwise                                       |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_fp8                                                                |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_mthreads_fp8_overflow                                              |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_fp8_                                                               |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_contiguous_alias_expanded                                          |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_complex_complex                                                    |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_complex_float_tensor                                               |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_complex_int_tensor                                                 |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_complex_int_scalar                                                 |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_hopper_broadcast_survives_monkeypatched_next_power_of_2            |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_metax_fp8_broadcast_signed_zero                                    |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_metax_fp8_scalar_signed_zero                                       |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_metax_e5m2_overflow_rounding                                       |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_outer_broadcast_survives_int_only_next_power_of_2                  |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_basic                                                     |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_broadcast                                                 |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_noncontiguous_and_selective                               |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_mixed_dtype                                               |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_complex                                                   |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_registered_dispatch                                       |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_fused_kernel_count                                        |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_small_numel_wide_storage_span                                      |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_wide_nd_stride_after_narrow_layout                                 |      0 |      0 |       1 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                     | test_padded_dense_to_jagged_forward_float64_preserves_bits                  |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_int64_index                                           |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_multiprocess                                     |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_complex_elementwise_tensor_tensor                                      |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_complex_elementwise_tensor_scalar                                      |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_complex_elementwise_broadcast                                          |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_complex_elementwise_mixed_real_complex                                 |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_complex_cross_tensor_tensor                                            |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_complex_cross_tensor_scalar                                            |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_complex_cross_broadcast                                                |      0 |      0 |       1 |        1 |
| tests/test_repeat.py                                             | test_repeat_backward_single_kernel                                          |      0 |      0 |       1 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt_backward_single_kernel                                           |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_flaggems_sdpa_math_dispatch_gqa                                        |      0 |      0 |       1 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_complex                                                        |      0 |      0 |       1 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_large                                                          |      0 |      0 |       1 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_large_1025                                                     |      0 |      0 |       1 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_single_kernel_attribution                        |      0 |      0 |       1 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                    | test_reference_is_timed_on_both_sides                                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                    | test_missing_reference_is_an_error                                          |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                    | test_custom_execution_must_explicitly_support_contract                      |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                    | test_candidate_timer_cannot_be_omitted                                      |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                    | test_timer_must_actually_invoke_reference                                   |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                         | test_accuracy__fw_primal_contiguous                                         |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                         | test_accuracy__fw_primal_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                         | test_accuracy__fw_primal_transposed_and_expanded                            |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                         | test_accuracy__fw_primal_levels                                             |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                         | test_accuracy__fw_primal_mutation_through_view                              |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                         | test_accuracy__fw_primal_dispatch_stability                                 |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                         | test_accuracy__fw_primal_inference_tensor                                   |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                         | test_accuracy__fw_primal_scalar_and_empty                                   |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                         | test_accuracy__fw_primal_dtype_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos                                                                   |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos_backward_registered_dispatch                                      |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos_backward_special_values                                           |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos_backward_noncontiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos_backward_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                | test_adaptive_max_pool1d_accuracy                                           |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                | test_adaptive_max_pool1d_list_output_size                                   |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                | test_adaptive_max_pool1d_edge_cases                                         |      1 |      0 |       0 |        1 |
| tests/test_add_rms_norm.py                                       | test_add_rms_norm                                                           |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                              | test_addmv                                                                  |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                              | test_addmv_out                                                              |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                              | test_addmv_backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                              | test_addmv_backward_registered_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                              | test_addmv_backward_broadcast_bias                                          |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                              | test_addmv_backward_single_input                                            |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                              | test_addmv_backward_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                              | test_addmv_backward_empty_dimensions                                        |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all                                                                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_dim                                                                |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_dims                                                               |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_reduction_limits                                                   |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_scalar_and_tail_accuracy                                           |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_grid_stride_accuracy                                               |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_stage_one_every_tile_accuracy                                      |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_stage_two_multitile_accuracy                                       |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_real_core_dim_and_ub_limits                                        |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_noncontiguous_accuracy                                             |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_empty_identity_without_launch                                      |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_floating_truth_accuracy                                            |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_dim_and_dims_exact_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_dim_nested_loops_accuracy                                          |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                | test_all_dim_tail_masks_review                                              |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                              | test_angle                                                                  |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                              | test_angle_backward_real                                                    |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                              | test_angle_backward_registered_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                              | test_angle_backward_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                            | test_arcsinh                                                                |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                            | test_arcsinh_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                    | test_accuracy_as_strided_copy                                               |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                    | test_accuracy_as_strided_copy_default_storage_offset                        |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                    | test_accuracy_as_strided_copy_out_noncontiguous                             |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                    | test_accuracy_as_strided_copy_out_resizes                                   |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                    | test_accuracy_as_strided_copy_out_aliases_input                             |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                    | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                     |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                                         | test_atleast_1d                                                             |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                                         | test_atleast_1d_nan_inf                                                     |      1 |      0 |       0 |        1 |
| tests/test_bartlett_window.py                                    | test_bartlett_window                                                        |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                           | test_binomial                                                               |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                           | test_binomial_large_count                                                   |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                           | test_binomial_varying_prob                                                  |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                           | test_binomial_edge_probs                                                    |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                           | test_binomial_zero_count                                                    |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                           | test_binomial_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar_tensor.py                           | test_bitwise_or_scalar_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_block_diag_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_backward_real_dispatch                                                 |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_block_diag_backward_views_higher_order                                 |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_block_diag_backward_views_one_input                                    |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_general_backward_first_order_only_contract                             |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                         | test_cast_Float                                                             |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                         | test_cast_Float_strided                                                     |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                         | test_cast_Float_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                         | test_cast_Float_integer_limits                                              |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                         | test_cast_Float_autograd                                                    |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                         | test_cast_Float_cpu                                                         |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                      | test_ceil_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                      | test_backward_real_dispatch                                                 |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                      | test_backward_uses_gems_compute                                             |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                      | test_zero_backward_results_are_independent                                  |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                      | test_zero_backward_accumulates_into_existing_leaf_grad                      |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                                      | test_zero_backward_cached_launch_uses_forward_stream                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                              | test_cholesky_solve_helper                                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                              | test_cholesky_solve_helper_layouts                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                              | test_cholesky_solve_helper_batch_strides                                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                              | test_cholesky_solve_helper_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                              | test_clone                                                                  |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_non_contiguous_values                                            |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_autograd                                                         |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_autograd_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_ascend_large_shapes                                              |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_rejects_real_grad                                     |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                             | test_conv1d                                                                 |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                             | test_conv1d_padding                                                         |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                             | test_conv1d_dilation                                                        |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_rejects_triplet_hyperparameters                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_same_dtype                                                |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_dtype_fallback                                            |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_mixed_dtype_triton                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_same_dtype                                             |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_contiguous_boundaries_exact                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_empty_exact                                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_noncontiguous_source_exact                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_noncontiguous_destination_exact                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_dtype_conversion_matches_cpu                                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_broadcast_sources_exact                                           |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_unaligned_storage_offset_exact                                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_preserves_special_values_exact                                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_across_devices_exact                                              |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_across_devices_is_refused_when_re_entered                         |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_identical_alias_is_a_no_op                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_shapes_exact                                           |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_strided_template_exact                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_cross_dtype_exact                                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_splits_when_wider_than_pointwise_can_index                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_flat_grid_never_exceeds_core_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_capped_grid_covers_every_tile                                     |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_flat_kernel_offset_widths_agree                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_real_large_input_exact                                            |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_lazy_bits                                           |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_overlap                                             |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_lazy_same_storage                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_component_capped_offsets                            |      1 |      0 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                              | test_cosine_embedding_loss                                                  |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                             | test_cummin                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                             | test_cummin_with_nan                                                        |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_strided                                                      |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_sparse_coo                                                   |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_sparse_compressed                                            |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_matches_reference_table                                      |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_disjoint_from_native_neighbors                               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_autograd                                     |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_misaligned_storage_offset                    |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_identical_dims_raise                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_empty_diagonal                               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_use_gems_entry                               |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy_dim_arange                                                    |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy_dim_arange_multi_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy_dim_arange_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy__dim_arange_error_behavior                                    |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack                                                                 |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_int_bool                                                        |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_zero_sized                                                      |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_element_order                                                   |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_nan_inf                                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_mixed_dtype_promotion                                           |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_mismatched_shapes                                       |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_empty_list                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_non_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag                                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_forward_only                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_single_bag                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_single_index                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_strided_weighted                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_mixed_indices_negative_padding                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_native_abi                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_ascend_short_bags                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_nonfinite_and_ties                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_empty_table                                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_values                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_after_warmup                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_metadata                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_default                                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_default_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                         | test_enable                                                                 |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                         | test_enable_with_exclude                                                    |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                         | test_only_enable                                                            |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                         | test_only_enable_with_yaml                                                  |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                         | test_only_enable_default                                                    |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_special_exp2                                                           |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_exp2                                                                   |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_exp2_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py | test_fake_quantize_learnable_per_tensor_affine_backward                     |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py | test_fake_quantize_learnable_per_tensor_affine_backward_clamped             |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout_                                                 |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__identity                                        |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__p_one_special_values                            |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__empty_returns_input                             |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__invalid_probability                             |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__requires_two_dimensions                         |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_dim_sweep                                     |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_cpu_oracle                                    |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_saved_state_arithmetic_range                  |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_empty_gems_cpu_oracle                         |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_cudnn_attention_backward                            |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_efficient_attention_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_efficient_attention_backward                        |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_flash_attention_backward                            |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_out                                                               |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_backward_nan_tie_and_strided                                      |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_backward_single_input_and_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_nan_forward                                                       |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool3d.py                              | test_accuracy_fractional_max_pool3d                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__basic                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__options                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__grad_scale                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__found_inf                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__mixed_empty_and_nonempty                                |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__mismatched_list_lengths                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__mismatched_tensor_properties                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__later_entry_bad_dtype_or_device                         |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__later_entry_bad_state_step                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__multi_tensor                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__transposed_parity                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__internal_overlap_rejected                               |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper.py                     | test_fused_moving_avg_obs_fq_helper                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper.py                     | test_fused_moving_avg_obs_fq_helper_rejects_non_fp32                        |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu                                                                   |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_ascend_config                                                     |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_tile_boundaries                                                   |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_finite_edge_accuracy                                              |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_layout_and_storage                                                |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_public_api_accuracy                                               |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_forward_backward_against_autograd                                 |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_more_than_65535_tiles                                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                           | test_grid_sampler_3d_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor_                                                             |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__byte                                                        |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__float_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__int_range                                                   |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__small_shapes_float                                          |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__same_value_extremes                                         |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh                                                               |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_explicit                                                      |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out_explicit                                                  |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                              | test_accuracy_histc                                                         |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                              | test_accuracy_histc_with_range                                              |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac                                                                |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_boundary_x_zero                                                |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_boundary_a_one                                                 |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_boundary_large_x                                               |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_extreme_asym                                                   |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_extreme_asym_large                                             |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_inf_nan                                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_extreme_ratios                                                 |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_large_a_small_x                                                |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_series_cf_boundary                                             |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_asym_threshold                                                 |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_large_a_moderate_x                                             |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_log_uniform                                                    |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_composed_baseline_matches_torch                                |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                        | test_index_copy                                                             |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                        | test_index_copy_                                                            |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                        | test_index_copy_int32_dim0_views                                            |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner                                                                  |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_1d_dot                                                           |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_scalar                                                           |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_matvec                                                           |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_empty_contraction                                                |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_2d                                                               |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_noncontiguous                                                    |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_dtype_mismatch                                                   |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_contraction_mismatch                                             |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                         | test_is_nonzero                                                             |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                         | test_is_nonzero_exception                                                   |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                           | test_isposinf                                                               |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                           | test_isposinf_int                                                           |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm                                                      |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm                                                             |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_fp32_affine                                                 |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm_statistics                                           |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_large_m                                            |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_output_mask                                        |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_from_forward                                       |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal_                                                            |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal_scalar_                                                     |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal__byte                                                       |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal_scalar__byte                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_single_element                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_uses_autograd_function                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_requires_grad_mode                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_empty                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                | test_linalg_householder_product_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                | test_linalg_householder_product_backward_batched                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                | test_linalg_householder_product_backward_partial_grads                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                | test_linalg_householder_product_backward_fewer_reflectors                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                | test_linalg_householder_product_backward_noncontiguous                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                | test_linalg_householder_product_backward_single_reflector                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                | test_linalg_householder_product_backward_empty                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                 | test_linalg_lu_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                 | test_linalg_lu_backward_matches_native                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                | test_out_missing_raises                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                | test_invalid_shape_rejected                                                 |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH_1d_raises                                                           |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_scalar_float                                                |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_grid_meta_review                                           |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_with_non_tensor_input                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_mismatch_input_num1                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_mismatch_input_num2                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_mismatch_input_num3                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_missing_output_dtype_promotion_rules                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_mismatch_output_num                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_missing_input_info                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_no_tensor_inputs1                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_no_tensor_inputs2                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_no_outputs1                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_no_outputs2                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_illegal_dtypes                                         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_function_schema_multiple_outputs                                       |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_nd_buffer_expand                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_empty_heads                          |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_empty_heads_invalid_broadcast        |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_empty_grid                           |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_invalid_gqa                          |      1 |      0 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_empty_batch                                                    |      1 |      0 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_invalid_inputs                                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_matches_native_autograd                          |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                                  | test_backend_overrides_existing_export                                      |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                                  | test_backend_adds_declared_name                                             |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                                  | test_backend_internal_function_is_not_exported                              |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                                  | test_declared_exports_ignores_wildcard                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                 | test_linalg_lu_backward_single_factor                                       |      0 |      1 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                 | test_linalg_lu_backward_noncontiguous                                       |      0 |      1 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                 | test_linalg_lu_backward_forward_unchanged                                   |      0 |      1 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                | test_common                                                                 |      0 |      1 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                | test_large                                                                  |      0 |      1 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                | test_out_parameter                                                          |      0 |      1 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                | test_linalg_matrix_power_out                                                |      0 |      1 |       0 |        1 |
| tests/test_linalg_solve.py                                       | test_linalg_solve                                                           |      0 |      1 |       0 |        1 |
| tests/test_linalg_solve.py                                       | test_linalg_solve_batched                                                   |      0 |      1 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward                                                        |      0 |      1 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward_grad_input_only                                        |      0 |      1 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward_grad_weight_only                                       |      0 |      1 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward_grad_bias_only                                         |      0 |      1 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal                                                             |      0 |      1 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_params                                                      |      0 |      1 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_moments                                                     |      0 |      1 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_moments_large_std                                           |      0 |      1 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_large_shapes                                                |      0 |      1 |       0 |        1 |
| tests/test_logaddexp.py                                          | test_logaddexp                                                              |      0 |      1 |       0 |        1 |
| tests/test_logaddexp.py                                          | test_logaddexp_out                                                          |      0 |      1 |       0 |        1 |
| tests/test_logit.py                                              | test_logit                                                                  |      0 |      1 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_                                                                 |      0 |      1 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_out                                                              |      0 |      1 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_out_non_contiguous_out                                           |      0 |      1 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH                                                                     |      0 |      1 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH_non_contiguous                                                      |      0 |      1 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH_write_through_view                                                  |      0 |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_mask_type_2                                             |      0 |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_mask_type_1                                             |      0 |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_mask_type_0                                             |      0 |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_dispatch                                                |      0 |      1 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power                                                           |      0 |      1 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power_negative                                                  |      0 |      1 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power_out                                                       |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_tensor                                                      |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar                                                      |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_tensor                                                      |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_int                                                  |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_int_float_scalar                                     |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_bool                                                 |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_tensor_                                                     |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_                                                     |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_inplace_tuning                                       |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_broadcast_shape                                                    |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar                                                |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar_dtypes                                         |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar_inplace                                        |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_grid_stride_review                                         |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_noncontiguous_scalar_allocates_one_output                          |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_runtime_layouts_and_strided_output                                 |      0 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_inplace_strided_broadcast_once                                     |      0 |      1 |       0 |        1 |
| tests/test_nan_to_num_.py                                        | test_nan_to_num_                                                            |      0 |      1 |       0 |        1 |
| tests/test_nan_to_num_.py                                        | test_nan_to_num__low_precision                                              |      0 |      1 |       0 |        1 |
| tests/test_ne.py                                                 | test_ne                                                                     |      0 |      1 |       0 |        1 |
| tests/test_ne.py                                                 | test_ne_scalar                                                              |      0 |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                          | test_nested_from_padded_tensor_3d                                           |      0 |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                          | test_nested_from_padded_tensor_2d                                           |      0 |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                          | test_nested_from_padded_tensor_sum_s                                        |      0 |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                          | test_nested_from_padded_tensor_cache_invalidation                           |      0 |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                          | test_nested_from_padded_tensor_ragged_idx                                   |      0 |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                          | test_nested_from_padded_tensor_backward_3d                                  |      0 |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                          | test_nested_from_padded_tensor_backward_zero_length                         |      0 |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                          | test_nested_from_padded_tensor_backward_ragged_idx                          |      0 |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                          | test_nested_from_padded_tensor_backward_needs_input_grad                    |      0 |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                            | test_nested_view_from_jagged_basic                                          |      0 |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                            | test_nested_view_from_jagged_batch_sizes                                    |      0 |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                            | test_nested_view_from_jagged_with_lengths                                   |      0 |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                            | test_nested_view_from_jagged_minmax_seqlen                                  |      0 |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                            | test_nested_view_from_jagged_ragged_idx                                     |      0 |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                            | test_nested_view_from_jagged_int32_offsets                                  |      0 |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward.py                                 | test_nll_loss2d_forward                                                     |      0 |      1 |       0 |        1 |
| tests/test_norm.py                                               | test_norm                                                                   |      0 |      1 |       0 |        1 |
| tests/test_norm.py                                               | test_norm_scalar                                                            |      0 |      1 |       0 |        1 |
| tests/test_norm.py                                               | test_norm_scalaropt_dim                                                     |      0 |      1 |       0 |        1 |
| tests/test_not_equal_.py                                         | test_accuracy_not_equal_                                                    |      0 |      1 |       0 |        1 |
| tests/test_not_equal_.py                                         | test_accuracy_not_equal__low_precision                                      |      0 |      1 |       0 |        1 |
| tests/test_not_equal_.py                                         | test_accuracy_not_equal_scalar_                                             |      0 |      1 |       0 |        1 |
| tests/test_not_equal_.py                                         | test_accuracy_not_equal_scalar__low_precision                               |      0 |      1 |       0 |        1 |
| tests/test_or_tensor.py                                          | test_or_tensor                                                              |      0 |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                     | test_padded_dense_to_jagged_forward_single                                  |      0 |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                     | test_padded_dense_to_jagged_forward_multi                                   |      0 |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                     | test_padded_dense_to_jagged_forward_infers_terminal_total_L                 |      0 |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                     | test_padded_dense_to_jagged_forward_empty_output                            |      0 |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                     | test_padded_dense_to_jagged_forward_noncontiguous_dense                     |      0 |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                     | test_padded_dense_to_jagged_forward_float16_preserves_bits                  |      0 |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                     | test_padded_dense_to_jagged_forward_validation                              |      0 |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                     | test_padded_dense_to_jagged_forward_revalidates_mutated_offsets             |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_without_non_tensor_args                               |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_non_tensor_args                                  |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_multiple_outputs                                 |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_broadcasting                                     |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_broadcasting2                                    |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_predefined_out                                   |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_some_predefined_out1                             |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_some_predefined_out2                             |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_bool_input_and_output                            |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_manual_instantiation                                  |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_nd_buffer                                        |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_different_stride_order                           |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_gsl                                                   |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_0d_task                                               |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_zero_sized_task_unary                                 |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_zero_sized_task_binary                                |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_dynamic_function_with_multithread                                      |      0 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                  | test_complex_real_inputs_bypass                                             |      0 |      1 |       0 |        1 |
| tests/test_pow.py                                                | test_pow_tensor_tensor                                                      |      0 |      1 |       0 |        1 |
| tests/test_pow.py                                                | test_pow_tensor_tensor_                                                     |      0 |      1 |       0 |        1 |
| tests/test_pow.py                                                | test_pow_tensor_scalar                                                      |      0 |      1 |       0 |        1 |
| tests/test_pow.py                                                | test_pow_tensor_scalar_                                                     |      0 |      1 |       0 |        1 |
| tests/test_pow.py                                                | test_pow_scalar                                                             |      0 |      1 |       0 |        1 |
| tests/test_range.py                                              | test_range                                                                  |      0 |      1 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                          | test_reflection_pad2d_backward                                              |      0 |      1 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                          | test_reflection_pad2d_backward_3d                                           |      0 |      1 |       0 |        1 |
| tests/test_repeat.py                                             | test_repeat                                                                 |      0 |      1 |       0 |        1 |
| tests/test_repeat.py                                             | test_repeat_backward                                                        |      0 |      1 |       0 |        1 |
| tests/test_repeat.py                                             | test_repeat_backward_zero_repeat                                            |      0 |      1 |       0 |        1 |
| tests/test_repeat.py                                             | test_repeat_backward_registered_dispatch                                    |      0 |      1 |       0 |        1 |
| tests/test_repeat.py                                             | test_repeat_backward_noncontiguous                                          |      0 |      1 |       0 |        1 |
| tests/test_resize.py                                             | test_resize                                                                 |      0 |      1 |       0 |        1 |
| tests/test_resize.py                                             | test_resize_                                                                |      0 |      1 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                | test_rms_norm_w8a16_int8                                                    |      0 |      1 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                | test_rms_norm_w8a16_int8_ragged_shapes                                      |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_csc                                                   |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_bsc                                                   |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_batched                                               |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_wrong_layout                                          |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_out                                                   |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_out_non_contiguous                                    |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_out_resize                                            |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_out_dtype_mismatch_raises                             |      0 |      1 |       0 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt                                                                  |      0 |      1 |       0 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt_                                                                 |      0 |      1 |       0 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt_backward                                                         |      0 |      1 |       0 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt_backward_registered_dispatch                                     |      0 |      1 |       0 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt_backward_noncontiguous                                           |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math                                      |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_gqa                                  |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_positional_dropout_mask_gqa          |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_broadcast_heads                      |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_legacy_positional_scale              |      0 |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                                     | test_scaled_softmax_forward                                                 |      0 |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                                     | test_scaled_softmax_backward                                                |      0 |      1 |       0 |        1 |
| tests/test_select_scatter.py                                     | test_select_scatter                                                         |      0 |      1 |       0 |        1 |
| tests/test_select_scatter.py                                     | test_select_scatter_with_self_overlapping_input                             |      0 |      1 |       0 |        1 |
| tests/test_signbit.py                                            | test_signbit                                                                |      0 |      1 |       0 |        1 |
| tests/test_signbit.py                                            | test_signbit_out                                                            |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet                                                                |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_near_singular_scaled                                           |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_scaled_identity                                                |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_singular                                                       |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_1x1                                                            |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_empty_matrix                                                   |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_multi_dim_batch                                                |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_non_contiguous                                                 |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_nan_inf                                                        |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_backward                                                       |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_batched_backward                                               |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_identity                                                       |      0 |      1 |       0 |        1 |
| tests/test_soft_margin_loss.py                                   | test_soft_margin_loss                                                       |      0 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward                                                  |      0 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_broadcast                                        |      0 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_needs_input_grad                                 |      0 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_zero_scalars                                     |      0 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_dispatch                                         |      0 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_empty_pattern                                    |      0 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_inference_unchanged                              |      0 |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                  | test_sparse_csc_tensor_explicit_size                                        |      0 |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                  | test_sparse_csc_tensor_infer_size                                           |      0 |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                  | test_sparse_csc_tensor_infer_size_trailing_empty_rows                       |      0 |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                  | test_sparse_csc_tensor_aliases_values                                       |      0 |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                  | test_sparse_csc_tensor_rejects_dtype_mismatch                               |      0 |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                  | test_sparse_csc_tensor_roundtrip_to_csr                                     |      0 |      1 |       0 |        1 |
| tests/test_special_digamma.py                                    | test_special_digamma_large                                                  |      0 |      1 |       0 |        1 |
| tests/test_special_digamma.py                                    | test_special_digamma_small_positive                                         |      0 |      1 |       0 |        1 |
| tests/test_special_digamma.py                                    | test_special_digamma_negative                                               |      0 |      1 |       0 |        1 |
| tests/test_special_digamma.py                                    | test_special_digamma_mid                                                    |      0 |      1 |       0 |        1 |
| TOTAL                                                            |                                                                             |    342 |    176 |     164 |      682 |
|                       filepath                       |                            function                            | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | -------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_special_i0e.py                            | test_special_i0e                                               |      1 |       0 |        1 |
| tests/test_special_i0e.py                            | test_special_i0e_out                                           |      1 |       0 |        1 |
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
| tests/test_sum.py                                    | test_sum                                                       |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_full_reduction_fp16_partial_overflow              |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_large_ascend_reduction_tile                           |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_ascend_grid_stride                                    |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim                                                   |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_out                                               |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_out                                                   |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_launch_grid_limit                                     |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_empty_output_does_not_launch                      |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_real_core_dim_limit                               |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_forced_grid_stride                                |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_grid_stride_noncontiguous_dtype                   |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_broadcast_gradient_core_dim                       |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_full_reduction_forced_grid_stride                     |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_empty_review                                      |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_empty_review                                          |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_out_noncontiguous_review                              |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_partial_precision_review                              |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_bool_counts_true                                  |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_narrow_int_accumulates_in_int64                   |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_out_preserves_strided_buffer                      |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take                                                      |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out                                                  |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_negative_index                                       |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_of_bounds                                        |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_resizes_empty_tensor                             |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_rejects_mismatched_dtype                         |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_empty                                                |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_multidim_index                                       |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d                                               |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d_kernel_padding_stride                         |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d_without_bias                                  |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d_default_bias                                  |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d_int_kernel_and_defaults                       |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d_empty                                         |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d_noncontiguous_input                           |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d_does_not_mutate_operands                      |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d_rejects_unsupported_dtype                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d_rejects_non_tensor_weight                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d_rejects_rank3_weight                          |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                            | test_thnn_conv2d_rejects_cin_mismatch                          |      1 |       0 |        1 |
| tests/test_topk.py                                   | test_topk_radix_tle_config_uses_large_fp32_shape_heuristic     |      1 |       0 |        1 |
| tests/test_topk.py                                   | test_topk_ascend_dsa                                           |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss                                       |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_p1_eps                                |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_extremal_p                            |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_empty_feature_dim                     |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                | test_unflatten_dense_tensors                                   |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                | test_unflatten_dense_tensors_metadata                          |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                | test_unflatten_dense_tensors_strided_flat                      |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                | test_unflatten_dense_tensors_exceeds_flat                      |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_int                                |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_float                              |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_edge                               |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_wide_rows                          |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward                               |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_grad_input                    |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_layout                        |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_impulse                       |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_resize                        |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_invalid                       |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_out_error                     |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_deterministic                 |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_nonfinite_cpu_reference       |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_extreme_positive_scale        |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_bfloat16_scalar_rounding      |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward                               |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input                    |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_contiguous         |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_channels_last_tiles           |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_strided_tiles                 |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_cpu_legacy_reference          |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_native_device_scales          |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_scale_contract                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_scale_contract     |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_resize             |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_mismatch           |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_invalid                       |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_requires_positive_scales      |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_deterministic                 |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_accumulates_fp32              |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_int64_address                 |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy                                               |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_out                                           |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_values_view                                   |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_out_into_offset_buffer                        |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_out_into_strided_view                         |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_special_values                                |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_out_special_values                            |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_backward                                      |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_rejects_dense_input                           |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_rejects_non_tensor_input                      |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_out_rejects_mismatched_dtype                  |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test__values_copy                                              |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test__values_copy_empty                                        |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test__values_copy_out                                          |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_noncontiguous_stored_values                   |      1 |       0 |        1 |
| tests/test_values_copy.py                            | test_values_copy_out_noncontiguous_stored_values               |      1 |       0 |        1 |
| tests/test_vstack.py                                 | test_accuracy_vstack                                           |      1 |       0 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py      | test_stage_deepseek_v4_mega_moe_inputs_accuracy                |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py      | test_stage_deepseek_v4_mega_moe_inputs_rejects_bad_hidden_size |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk                                                      |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_3d_lastdim                                           |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_non_contiguous_input                                 |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_radix_tle_large_fp32_k256_correctness                |      0 |       1 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_broadcast_and_promotion               |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_fp64_opmath                   |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_iluvatar_fp64_rejected        |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_preserves_fp64                |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_uint8                         |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_iluvatar_rejects_fp64         |      0 |       1 |        1 |
| tests/test_values_copy.py                            | test_values_copy_rejects_vendor_unsupported_layout             |      0 |       1 |        1 |
| TOTAL                                                |                                                                |    121 |      13 |      134 |
