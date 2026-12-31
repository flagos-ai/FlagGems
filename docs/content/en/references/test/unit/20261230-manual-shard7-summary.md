|                         filepath                         |                                function                                | passed | failed | skipped | SUBTOTAL |
| -------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_prune_keywords.py                    | tests/ppu/test_gemm_prune_keywords.py                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_training_cli_requires_config_and_variant                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_training_cli_rejects_unsafe_variant                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_training_cli_rejects_negative_progress_interval                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_status_and_disabled_progress_have_explicit_output_contract        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_training_rejects_same_platform_with_different_architectures       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_training_exports_platform_identity_and_retained_architecture      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_routed_training_separates_model_dtype_groups                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_routed_training_excludes_unsupported_rows                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_routed_training_does_not_export_empty_or_failed_collection        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_collection_rows_are_flattened_to_streaming_training_jsonl         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_mul_collection_rows_reuse_derived_variant_inputs                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_collection_failure_uses_workload_not_model_input_dimensions       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_collection_failure_reports_missing_workload_dimensions            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_generic_config_timing_serialization_uses_triton_quantile_order    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_generic_config_progress_interval_handles_environment_values       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_worker_log_forwarding_buffers_partial_lines                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_worker_environment_contains_device_and_database_overrides         |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_addmv_kl3.py                        | test_addmv_empty_backward_nonfinite                                    |      0 |      0 |       1 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_fp8_in_default_form                       |      0 |      0 |       1 |        1 |
| tests/test_amax.py                                       | test_amax_forward_nan                                                  |      0 |      0 |       1 |        1 |
| tests/test_amax.py                                       | test_amax_backward_contiguous_permutation                              |      0 |      0 |       1 |        1 |
| tests/test_argsort.py                                    | test_argsort_ascend_launcher_abi                                       |      0 |      0 |       1 |        1 |
| tests/test_clamp_nan.py                                  | test_hygon_clamp_contiguous_tensor_nan                                 |      0 |      0 |       1 |        1 |
| tests/test_copy_.py                                      | test_hopper_plane_copy                                                 |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_registration                                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_repeated_labels                                |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_empty_rows                                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_target_views                                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_transposed                                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_buffer_limits                                  |      0 |      0 |       1 |        1 |
| tests/test_div.py                                        | test_ascend_fp16_floor_tensor_contract                                 |      0 |      0 |       1 |        1 |
| tests/test_div.py                                        | test_ascend_fp16_floor_tensor_strided_broadcast                        |      0 |      0 |       1 |        1 |
| tests/test_div.py                                        | test_div_scalar__low_precision                                         |      0 |      0 |       1 |        1 |
| tests/test_div.py                                        | test_ascend_fp64_fmod_scalar_exact                                     |      0 |      0 |       1 |        1 |
| tests/test_div.py                                        | test_ascend_fp64_div_mode_scalar_contract                              |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine_transposed             |      0 |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_strided_storage                                        |      0 |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_version                                                |      0 |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_inplace_autograd                                       |      0 |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_forward_ad                                             |      0 |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_rejects_before_write                                   |      0 |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_inference_rejects_before_write                         |      0 |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_fp8_encodings                                          |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_alternating_views                       |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_dynamic_layout                          |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_special_values                          |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_double_input                            |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_unaligned_tail                          |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_complex                                 |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_negative_view                           |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_dynamic_layout                          |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_real_special_values                     |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_wide_exponent                           |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_negative_view                           |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_double_endpoints                        |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_tensor_scalar_backward                                            |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_scalar_tensor_backward                                            |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_out_storage_and_errors                                |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_out_inference_mode                                    |      0 |      0 |       1 |        1 |
| tests/test_fmod.py                                       | test_mthreads_fmod_scalar_precision                                    |      0 |      0 |       1 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_range_fp8                                             |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                  | test_geometric_backend_distribution                                    |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                  | test_geometric__backend_distribution                                   |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                  | test_geometric_backend_layout_and_generator                            |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                  | test_geometric__backend_layout_and_generator                           |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                  | test_geometric_backend_invalid_p                                       |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                  | test_geometric__backend_invalid_p                                      |      0 |      0 |       1 |        1 |
| tests/test_igammac.py                                    | test_igammac_composed_baseline_matches_torch                           |      0 |      0 |       1 |        1 |
| tests/test_isposinf.py                                   | test_isposinf_fp8                                                      |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_edge                                                              |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_out                                                               |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_no_tle_fallback                                                   |      0 |      0 |       1 |        1 |
| tests/test_linear.py                                     | test_linear_nonvector_bias                                             |      0 |      0 |       1 |        1 |
| tests/test_linear.py                                     | test_linear_nonvector_bias_graph                                       |      0 |      0 |       1 |        1 |
| tests/test_linear.py                                     | test_linear_nonvector_bias_cancellation                                |      0 |      0 |       1 |        1 |
| tests/test_linear.py                                     | test_review_linear_mthreads_bias_guard_before_copy                     |      0 |      0 |       1 |        1 |
| tests/test_linear.py                                     | test_review_linear_ascend_legal_bias_dispatch                          |      0 |      0 |       1 |        1 |
| tests/test_linear.py                                     | test_linear_vendor_host_validation                                     |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter_backward.py                    | test_accuracy_masked_scatter_backward_persistent                       |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_strided_other                                           |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_strided_input                                           |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_dynamic_shape                                           |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_bias_before_rounding                                    |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_transposed_product_exact_bias                           |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_panel_rounding                                          |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_bias_after_cross_panel_cancellation                     |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_empty_k_bias_zero_sign                                  |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_shared_storage                                          |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_large_grid_stride                                       |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_invalid_shapes                                          |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_negative_views                                          |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                       | test_mean_dim_reduce_all                                               |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                       | test_mean_dim_none_keepdim                                             |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                       | test_reduction_mean_fp64_cancellation                                  |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                       | test_reduction_mean_fp64_across_tiles                                  |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                       | test_reduction_mean_fp64_partial_row_groups                            |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                       | test_reduction_mean_fp64_scalar                                        |      0 |      0 |       1 |        1 |
| tests/test_mhc_ops.py                                    | test_hc_head_fused_kernel_vs_vllm                                      |      0 |      0 |       1 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py            | test_reference_is_timed_on_both_sides                                  |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py            | test_missing_reference_is_an_error                                     |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py            | test_custom_execution_must_explicitly_support_contract                 |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py            | test_candidate_timer_cannot_be_omitted                                 |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py            | test_timer_must_actually_invoke_reference                              |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss.py                                  | test__ctc_loss_accuracy                                                |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss.py                                  | test__ctc_loss_blank_and_zero_infinity                                 |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss.py                                  | test__ctc_loss_tensor_overload                                         |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss.py                                  | test__ctc_loss_out                                                     |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss.py                                  | test__ctc_loss_out_resize                                              |      1 |      0 |       0 |        1 |
| tests/test__list_to_tensor.py                            | test_accuracy__list_to_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16                                          |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_extreme_values                           |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_boundary                                 |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_nan                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_default_form                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_dtype_conversion                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_dtype_conversion_float64                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_int_overload_keeps_input_dtype                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_hybrid                                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_out                                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_backward                                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_backward_hybrid                                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_backward_all_single                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_special_values                                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_special_values_dtype_conversion                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_dtype_in_default_form                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_half_to_float                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_out_of_range_dim                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_zero_dim_input                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_dense_input                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test_sparse_softmax_dispatch                                           |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute                                                          |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute_                                                         |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute__non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute_byte                                                     |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute__byte                                                    |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute__value_ranges                                            |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute__value_ranges_in_place_contract                          |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute__non_contiguous_value_ranges                             |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute__expanded_input                                          |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute__zero_numel                                              |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute__zero_dim                                                |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d_backward.py               | test_adaptive_avg_pool2d_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_add_relu.py                                   | test_add_relu                                                          |      1 |      0 |       0 |        1 |
| tests/test_add_relu.py                                   | test_add_relu_alpha                                                    |      1 |      0 |       0 |        1 |
| tests/test_addcmul_.py                                   | test_addcmul_                                                          |      1 |      0 |       0 |        1 |
| tests/test_affine_grid_generator.py                      | test_affine_grid_generator                                             |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax                                                              |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax_backward_ties                                                |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax_backward_noncontiguous_and_nan                               |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax_backward_single_kernel                                       |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                      | test_angle                                                             |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_complex                                            |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_real                                               |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_zero_and_axes                                      |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_registered_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_noncontiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_single_kernel                                      |      1 |      0 |       0 |        1 |
| tests/test_archsinh.py                                   | test_arcsinh_                                                          |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_many_short_rows                                           |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_many_tiny_rows_extrema                                    |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                    | test_accuracy_argsort                                                  |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_byte_boundaries                                           |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_stable_extrema                                            |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_nan_payload_matches_torch                                 |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_scalar_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_invalid_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_strided_3d                                                |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_large_tiled_launch_boundary                               |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_merge_buffer_parity                                       |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin                                                              |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_                                                             |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_range                                                        |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_integer                                                      |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_boundary_values                                              |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_all_integer                                                  |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_noncontiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_zero_size                                                    |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin__range                                                       |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin__inplace_identity                                            |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin__noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin__zero_size                                                   |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward_special_values                                      |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward_strided_and_expanded                                |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward_matches_aten_rounding                               |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward_single_kernel                                       |      1 |      0 |       0 |        1 |
| tests/test_atan_backward.py                              | test_atan_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_atan_backward.py                              | test_backward_real_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_atan_backward.py                              | test_backward_uses_gems_compute                                        |      1 |      0 |       0 |        1 |
| tests/test_atan_backward.py                              | test_backward_cached_launch_stream_and_fresh_values                    |      1 |      0 |       0 |        1 |
| tests/test_atan_backward.py                              | test_backward_keeps_first_order_contract                               |      1 |      0 |       0 |        1 |
| tests/test_avg_pool1d.py                                 | test_avg_pool1d                                                        |      1 |      0 |       0 |        1 |
| tests/test_avg_pool1d.py                                 | test_avg_pool1d_default_stride                                         |      1 |      0 |       0 |        1 |
| tests/test_batch_norm.py                                 | test_native_batch_norm                                                 |      1 |      0 |       0 |        1 |
| tests/test_batch_norm.py                                 | test_batch_norm                                                        |      1 |      0 |       0 |        1 |
| tests/test_batch_norm.py                                 | test_batch_norm_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_batch_norm.py                                 | test_native_batch_norm_no_running_stats                                |      1 |      0 |       0 |        1 |
| tests/test_batch_norm.py                                 | test_native_batch_norm_mismatched_running_stats                        |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_no_update.py                       | test_batch_norm_no_update                                              |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_backward_real_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_backward_uses_gems_compute                                        |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_backward_                                               |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_backward__leaf_error_preserves_input                    |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_backward_tensor_probability                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_backward_strided_storage                                |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_zero_backward_results_are_independent                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_zero_backward_accumulates_into_existing_leaf_grad                 |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_zero_backward_cached_launch_uses_forward_stream                   |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_backward_                                        |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_backward_independent_outputs                     |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_backward_cached_stream                           |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_forward_probability_statistics                   |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_zero_backward_active_backend_stream                               |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_tensor_zero_backward_active_backend_stream                        |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_tensor_probability_double                                         |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_registered_bernoulli__gradient                                    |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount                                                 |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_with_weights                                    |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_with_minlength                                  |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_single                                          |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_all_zeros                                       |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_weights_edge_cases                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                          | test_bitwise_or_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                          | test_bitwise_or_scalar_                                                |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                            | test_blackman_window                                                   |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                            | test_blackman_window_periodic                                          |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod                                                    |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_int_bool                                           |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_sequence_form                                      |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_row_order                                          |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_nan_inf                                            |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_rejects_empty_list                                 |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_rejects_multidim_input                             |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_rejects_mixed_device                               |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_rejects_mixed_dtype                                |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_rejects_non_tensor                                 |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_backward_mixed_requires_grad                       |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                 | test_cast_Short                                                        |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                 | test_cast_Short_strided                                                |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                 | test_cast_Short_complex_real_component                                 |      1 |      0 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_zero_distance                                      |      1 |      0 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_padded_lanes_no_nan                                |      1 |      0 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_p_zero                                             |      1 |      0 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_partial_zero_diff                                  |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle.py                            | test_channel_shuffle                                                   |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_expanded_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_strided_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_unused_chunk                                       |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_empty_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_more_chunks_than_elems                             |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_accumulates                                        |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_forward_is_a_view                                           |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_through_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_clamp_nan.py                                  | test_clamp_scalar_nonfinite_contract                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_nan.py                                  | test_clamp_tensor_bound_nonfinite_contract                             |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_csr                                          |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_bsr                                          |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_mutation_through_view                        |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_unsupported_layouts                          |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_dispatch_stability                           |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_dispatch_sentinel                            |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_int32_indices                                |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_batched                                      |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_empty_csr                                    |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                | test_concatenate                                                       |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                | test_concatenate_empty_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                     | test_conv1d                                                            |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                     | test_conv1d_padding                                                    |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                     | test_conv1d_dilation                                                   |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                     | test_conv1d_unbatched                                                  |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                     | test_conv1d_unbatched_neg_view_or_strided_bias                         |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc_backward.py                          | test_conv_tbc_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_layout                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_empty_batch                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_empty_channel                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_invalid                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_deterministic                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_out                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_large_reduction                              |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_fp64_precision                               |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_64bit_address                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_out_strided                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_out_input_alias                              |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_invalid_tensors                              |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_spatial_boundaries                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_repeated_input_alias                         |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_channel_tiles                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_large_dilation                               |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_fresh_buffers                                |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh                                                              |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_                                                             |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_empty                                                        |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_even_property                                                |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_noncontiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices                                                      |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_bsr                                                  |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_batched                                              |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_int32_buffer                                         |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_alias_and_mutation                                   |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_dispatch_stability                                   |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_dispatch_sentinel                                    |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_unsupported_layout_raises                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_layout                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_fp64_inference_variance                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_constant_running_var                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_adversarial                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_invalid                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_autograd_after_registration                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_singleton                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_parameter_shape                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_fused_boundary                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_invalid                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_registered                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_singleton_stride                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_inference_placeholders                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_fast_path_boundaries                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_fast_path                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_forward                                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_varying_lengths                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_padded_steps                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_empty_target                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_autograd                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_weighted_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_tensor_lengths                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_validation_on_both_paths                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_invalid_target_layout                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_invalid_blank                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_dispatch_overloads                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_out_reuses_registered_default                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_native_autograd_scales_by_batch                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_zero_infinity                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_infeasible_alignment                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_empty_input                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_empty_axis_rejected                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_invalid_targets                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_deterministic                                      |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                              | test_cummin_helper                                                     |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                              | test_cummin_helper_with_nan                                            |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                              | test_cummin_helper_dim                                                 |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                  | test_dense_dim_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                  | test_dense_dim_sparse_coo                                              |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                  | test_dense_dim_sparse_compressed                                       |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                  | test_dense_dim_matches_reference_table                                 |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                  | test_dense_dim_disjoint_from_native_neighbors                          |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                        | test_diag_embed_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                        | test_diag_embed_backward_bridge                                        |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                        | test_diag_embed_backward_use_gems_entry                                |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_functional                                       |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_negative_input                                   |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_igamma_precision                                 |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_use_gems_entry                                   |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_true_divide_inplace_strided_storage                               |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_true_divide_preserves_subnormals                                  |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_tensor_                                                |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_mode_float                                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_mode_int                                               |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_mode_float_                                            |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_mode_int_                                              |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_mode_float                                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_mode_int                                               |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_mode_float_                                            |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_mode_int_                                              |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_mode_floor_boundary                                    |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_mode_overload                                                 |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_scalar_                                                |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_                                                       |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_complex_complex                                               |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_complex_float_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_int                                                    |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_complex_int_scalar                                            |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_out_tensor_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_out_tensor_scalar                                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_out_scalar_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_mode_tensor                                                   |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_mode_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_mode_tensor_                                                  |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_mode_scalar_                                                  |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_low_precision                                          |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_low_precision                                          |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_value_ranges                                           |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_low_precision_value_ranges                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_trunc_division_mixed_tensor_schema                                |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_fp64_python_scalar_survives_runtime_abi                           |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_inplace_pointwise_rejects_floating_result_for_integer_destination |      1 |      0 |       0 |        1 |
| tests/test_div.py                                        | test_mixed_scalar_default_float64_keeps_allocation_dtype               |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack                                                            |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_int_bool                                                   |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_zero_sized                                                 |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_element_order                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_nan_inf                                                    |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_mixed_dtype_promotion                                      |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_mixed_real_complex                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_rejects_mismatched_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_rejects_empty_list                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_rejects_non_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_elu_backward_out.py                           | test_elu_backward_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_elu_backward_out.py                           | test_elu_backward_out_noncontiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward_use_gems_entry                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward_general_p_and_duplicates                |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward_renorm_bridge                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward_fused_threshold_and_noncontiguous       |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward_autograd_bridge_threshold               |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                         | test_eq                                                                |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_integer_precision                                              |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar_integer_precision                                       |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar_float_scalar                                            |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_range                                                          |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_broadcast                                                      |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_special_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar_range                                                   |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar_wrapped_number                                          |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar_special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward_broadcast                                 |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward_empty                                     |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward_non_contiguous                            |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward_zero_distance                             |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward_batched                                   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine                        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine_grad_factor            |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_accuracy_fake_quantize_per_tensor_affine                          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_accuracy_fake_quantize_per_tensor_affine_tensor_qparams           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_accuracy_fake_quantize_per_tensor_affine_half_to_even             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_accuracy_fake_quantize_per_tensor_affine_noncontiguous            |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_accuracy_fake_quantize_per_tensor_affine_empty                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_fake_quantize_per_tensor_affine_invalid_qparams                   |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_dtype_sweep                                      |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_matches_irfft_autograd                           |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_tensor_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_odd_n                                            |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_rejects_complex_input                            |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_rejects_bad_norm                                 |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_rejects_bad_dim                                  |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_large_n_int64                                    |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_quick                                            |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix_                                                              |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__byte                                                         |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__range                                                        |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__integer_identity                                             |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__infinite_values                                              |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__noncontiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__empty_and_zero_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor_noncontiguous_and_special_values        |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor_out                                     |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_out                                     |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_out                                     |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor_out_noncontiguous                       |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_out_rejects_non_double_output                         |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor                                                       |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_byte                                                  |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_inplace                                               |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_inplace                                               |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_byte                                                  |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_inplace_byte                                          |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_value_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_params                                                |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_preserves_wide_values                                        |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_int_range                                             |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_noncontig                                             |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_int_broadcast                                         |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_int_zero_size                                         |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_bool_rejects                                          |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_reference_rounding_before_widening                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_ords                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_list                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_zero_tensor                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_inf_tie                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_inf_tie_large                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_nan                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_mixed_dtypes                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_ord0_raises                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_length_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                      | test_foreach_norm_backward_int_rejected                                |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                      | test_fractional_max_pool2d                                             |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                      | test_fractional_max_pool2d_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py    | test_functional_sym_constrain_range_for_size                           |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fake_quant.py            | test_accuracy_fused_moving_avg_obs_fake_quant                          |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                     | test_gather_sparse_backward_float                                      |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                     | test_gather_sparse_backward_duplicate                                  |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                     | test_gather_sparse_backward_int                                        |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                     | test_gather_sparse_backward_edge                                       |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                     | test_gather_sparse_backward_negative_dim                               |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                     | test_gather_sparse_backward_scalar                                     |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                     | test_gather_sparse_backward_scalar_paths                               |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                  | test_geometric_                                                        |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                  | test_geometric_various_p                                               |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                  | test_geometric                                                         |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                  | test_geometric_backward_                                               |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                  | test_geometric_inplace_version                                         |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                  | test_geometric_inplace_generator_and_identity                          |      1 |      0 |       0 |        1 |
| tests/test_greater_.py                                   | test_greater_                                                          |      1 |      0 |       0 |        1 |
| tests/test_greater_.py                                   | test_greater_fp64_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                 | test_native_group_norm                                                 |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                 | test_group_norm                                                        |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                 | test_group_norm_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                               | test_aten_dispatch_for_gt_backward_                                    |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                               | test_gt_backward_                                                      |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                               | test_saved_tensor_invalidation_for_gt_backward_                        |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                               | test_leaf_rejection_for_gt_backward_                                   |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                               | test_broadcast_operand_gradient_for_gt_backward_                       |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                               | test_version_without_grad_for_gt_backward_                             |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                               | test_invalid_empty_broadcast_for_gt_backward_                          |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                               | test_restricted_view_for_gt_backward_                                  |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                               | test_public_api_for_gt_backward_                                       |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid_backward.py                       | test_hardsigmoid_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_hash_tensor.py                                | test_hash_tensor                                                       |      1 |      0 |       0 |        1 |
| tests/test_hash_tensor.py                                | test_hash_tensor_native_nondifferentiability                           |      1 |      0 |       0 |        1 |
| tests/test_hash_tensor.py                                | test_hash_tensor_integer_output_has_no_grad                            |      1 |      0 |       0 |        1 |
| tests/test_hash_tensor.py                                | test_hash_tensor_int_dtypes                                            |      1 |      0 |       0 |        1 |
| tests/test_hash_tensor.py                                | test_hash_tensor_multidim                                              |      1 |      0 |       0 |        1 |
| tests/test_hash_tensor.py                                | test_hash_tensor_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_basic                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_with_range                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_with_weight                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_density                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_boundary_and_outliers                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_auto_range_constant_dim                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_empty_input                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_rejects_inverted_range                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_range_bound_formatting                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_auto_range_must_be_finite                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_finite_auto_range_unchanged              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_auto_range_reports_lowest_dimension      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_zero_width_explicit_range                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_rejects_non_finite_explicit_range        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_finite_check_precedes_min_max            |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_zero_width_explicit_range_2d             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_zero_width_edges_match_linspace          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_out                                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_out_weighted_density                     |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_bin_boundary_precision                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_density_zero_total                       |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_density_cancelling_weights               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_out_resize                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_out_dtype_mismatch                       |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_cts.py                   | test_histogramdd_from_bin_cts_out_non_contiguous                       |      1 |      0 |       0 |        1 |
| tests/test_hypot.py                                      | test_hypot                                                             |      1 |      0 |       0 |        1 |
| tests/test_hypot.py                                      | test_hypot_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac                                                           |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_boundary_x_zero                                           |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_boundary_a_one                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_boundary_large_x                                          |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_extreme_asym                                              |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_extreme_asym_large                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_inf_nan                                                   |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_extreme_ratios                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_large_a_small_x                                           |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_series_cf_boundary                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_asym_threshold                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_large_a_moderate_x                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_log_uniform                                               |      1 |      0 |       0 |        1 |
| tests/test_index_copy.py                                 | test_index_copy_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_index_select_backward.py                      | test_index_select_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_index_select_backward.py                      | test_index_select_backward_1d                                          |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_gems_route                                                 |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out_gems_route                                             |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm                                                            |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_int32_overflow                                             |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out_int32_overflow                                         |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_observes_mat2_inplace_updates                              |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_observes_inference_mat2_inplace_updates                    |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_does_not_reuse_packed_mat2_for_distinct_alias              |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out_k_zero                                                 |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_invalid_inputs                                             |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_mixed_input_devices                                        |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                     | test_int_mm_out_validation                                             |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                 | test_is_nonzero                                                        |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                 | test_is_nonzero_exception                                              |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                   | test_isposinf                                                          |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                   | test_isposinf_int                                                      |      1 |      0 |       0 |        1 |
| tests/test_kron.py                                       | test_kron                                                              |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_                                                            |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_mixed_dtype_                                                |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_broadcast_noncontiguous_and_empty_                          |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_special_values_                                             |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_extreme_integral_exponents_                                 |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_fp64_exponent_precision_                                    |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_complex_                                                    |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_complex128_exponent_precision_                              |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_overlapping_operands_                                       |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_rejects_internally_overlapping_self_                        |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_rejects_integer_self_                                       |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_rejects_complex_to_real_                                    |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_rejects_expanding_self_                                     |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_mixed_precision_extreme_exponent_                           |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_int64_exponent_outside_int32_range_                         |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_complex_integral_extremes_                                  |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                     | test_ldexp_conjugated_complex_exponent_                                |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal                                                        |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal_byte                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal_scalar_byte                                            |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal_float_range                                            |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal_int_range                                              |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal_same_value_extremes                                    |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal_scalar_float_range                                     |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal_scalar_int_range                                       |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal_scalar_float_params                                    |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                 | test_less_equal_scalar_int_params                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                            | test_linalg_cholesky                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                            | test_linalg_cholesky_upper                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                            | test_linalg_cholesky_batch                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig_backward.py                        | test_linalg_eig_backward_matches_closed_form_exactly                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig_backward.py                        | test_linalg_eig_backward_grad_w_only                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig_backward.py                        | test_linalg_eig_backward_gradients                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig_backward.py                        | test_linalg_eig_backward_eigenvalue_only                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig_backward.py                        | test_linalg_eig_backward_eigenvector_normalization                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward_single_element                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward_noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward_uses_autograd_function                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward_requires_grad_mode                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward_empty                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                           | test_linalg_lu_factor                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                           | test_linalg_lu_factor_out                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                           | test_linalg_lu_factor_zero_pivot                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                           | test_linalg_lu_factor_zero_pivot_no_pivot_dense                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_2d                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_2d_keepdim                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_batch                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_batch_nondefault_dim                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_dtype_param                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_large                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_1d_rejected                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_same_dim_rejected                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_unsupported_ord_rejected                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward_batched                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward_float64                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward_large                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward_entry_point                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward_entry_point_batched                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward_via_backward_method                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward_hermitian                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward_atol_rtol                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward_rejects_differentiable_atol                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                       | test_linalg_pinv_backward_no_grad_forward                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_lower_left                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_upper_left                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_right                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_unitriangular                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_batched                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_batched_multiblock                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_grid_above_core_count                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_linalg_solve_triangular_out                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_residual_f64                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_empty                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                    | test_large_n_f64                                                       |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_linear_2d_with_bias                                               |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_linear_2d_without_bias                                            |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_linear_3d_with_bias                                               |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_linear_1d_with_bias                                               |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_linear_bias_cancellation                                          |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_operator_contract_linear_noncontiguous_batches                    |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_operator_contract_linear_bias_stride                              |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_operator_contract_linear_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_operator_contract_linear_single_split_epilogue                    |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_review_linear_broadcast_bias                                      |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_review_linear_nd_bias_version_contract                            |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_review_linear_bias_shape_guard                                    |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                               | test_log_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                               | test_log_backward_direct                                               |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                               | test_log_backward_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                               | test_log_backward_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                               | test_log_backward_permuted_3d                                          |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                               | test_log_backward_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                               | test_log_backward_reused_graph_unaligned_gradient                      |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax                                                       |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_accuracy_log_softmax_out                                          |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_data                                         |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_data_large_reduction                         |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_accuracy_log_softmax_backward_out                                 |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_autograd                                     |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_non_last_dim                                 |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_expanded_grad                                |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_invalid_dim                                  |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_fp64                                         |      1 |      0 |       0 |        1 |
| tests/test_logical_xor.py                                | test_logical_xor                                                       |      1 |      0 |       0 |        1 |
| tests/test_lstm.py                                       | test_lstm                                                              |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                         | test_mT                                                                |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                         | test_mT_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                         | test_mT_shares_storage                                                 |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                         | test_mT_autograd                                                       |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                         | test_mT_rank1_raises                                                   |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter_backward.py                    | test_accuracy_masked_scatter_backward                                  |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd                                                         |      1 |      0 |       0 |        1 |
| tests/test_max_pool2d.py                                 | test_max_pool2d_with_indices                                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool2d.py                                 | test_max_pool2d_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_max_pool2d.py                                 | test_max_pool2d_with_indices_backward                                  |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean                                                              |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_empty                                                        |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_empty_explicit_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_empty_rejects_non_floating_input                             |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_empty_rejects_non_floating_dtype                             |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim                                                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_empty_explicit_dtype                                     |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_large_k                                                  |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_large_innerdim                                           |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_keepdim_all_reduce                                  |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_backward_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_explicit_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_use_gems                                            |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_no_grad_input                                       |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_cpu_keeps_native_path                               |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_rejects_complex                                     |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_public_rejects_complex                              |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_reduction_mean_explicit_dtype                                     |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_large_rows_grid_y                                   |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_fp64_large_grad                                     |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                    | test_mhc_post_vs_ref                                                   |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                    | test_mhc_split_sinkhorn                                                |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                    | test_mhc_pre_vs_ref                                                    |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                    | test_mhc_bwd_vs_ref                                                    |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                    | test_hc_head_fused_kernel_vs_ref                                       |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                           | test_mkldnn_rnn_layer                                                  |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                           | test_mkldnn_rnn_layer_direct_wrapper                                   |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                           | test_mkldnn_rnn_layer_direct_backward                                  |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim                                                           |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_int_dtype                                                 |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_intlist_overload                                          |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_identity                                                  |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_result_aliases_input                                      |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_non_contiguous_input                                      |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_empty_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_out_of_range                                              |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_destination_out_of_range                                  |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_length_mismatch                                           |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_repeated_axis                                             |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_0d_out_of_range                                           |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_real_dispatch                                    |      0 |      1 |       0 |        1 |
| TOTAL                                                    |                                                                        |    682 |      1 |      99 |      782 |
|                           filepath                            |                              function                              | passed | skipped | SUBTOTAL |
| ------------------------------------------------------------- | ------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_formula_matches_aten_cpu      |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_strided_grad_output           |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_odd_class_count               |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_hinge_uses_input_dtype        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward                               |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_target_patterns               |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_noncontiguous                 |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_class_count                   |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_extra_reduction_values        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_special_values                |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_empty_batch                   |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_scalar_grad_output            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_half_dtypes                   |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_invalid_target_dtype          |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_invalid_is_target_dtype       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_invalid_target_shape          |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                 | test_multilabel_margin_loss_backward_invalid_reduction             |      1 |       0 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num                                                    |      1 |       0 |        1 |
| tests/test_nansum_backward.py                                 | test_backward                                                      |      1 |       0 |        1 |
| tests/test_nansum_backward.py                                 | test_dispatch_and_compute                                          |      1 |       0 |        1 |
| tests/test_nansum_backward.py                                 | test_saved_hooks_and_fresh_data                                    |      1 |       0 |        1 |
| tests/test_nansum_backward.py                                 | test_nondefault_stream                                             |      1 |       0 |        1 |
| tests/test_nansum_backward.py                                 | test_infinite_input_gradient                                       |      1 |       0 |        1 |
| tests/test_native_channel_shuffle.py                          | test_native_channel_shuffle                                        |      1 |       0 |        1 |
| tests/test_neg.py                                             | test_neg                                                           |      1 |       0 |        1 |
| tests/test_neg.py                                             | test_neg_                                                          |      1 |       0 |        1 |
| tests/test_neg.py                                             | test_neg_bf16_small_tensor                                         |      1 |       0 |        1 |
| tests/test_neg.py                                             | test_neg__bf16_small_tensor                                        |      1 |       0 |        1 |
| tests/test_neg.py                                             | test_neg_bf16_preserves_signed_zero                                |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_3d                                  |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_2d                                  |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_sum_s                               |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_cache_invalidation                  |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_ragged_idx                          |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_backward_3d                         |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_backward_zero_length                |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_backward_ragged_idx                 |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_backward_needs_input_grad           |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_accuracy_nested_tensor_strides                                |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_stored_noncontiguous                    |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_stored_transposed                       |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_empty_nested                            |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_scalar_nesting                          |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_cpu_nested                              |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_non_nested_error                        |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_dispatch_stability                      |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_registered_on_autograd_key              |      1 |       0 |        1 |
| tests/test_new_ones.py                                        | test_new_ones                                                      |      1 |       0 |        1 |
| tests/test_new_ones.py                                        | test_new_ones_different_size                                       |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_backward                                                      |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_dispatch_and_compute                                          |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_saved_hooks_and_fresh_data                                    |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_nondefault_stream                                             |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_nll_saved_weight_version_check                                |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_nll_loss2d_forward_preserves_weight_version_check             |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_nll_loss2d_forward_zero_weight_mean_nan_contract              |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_nll_loss2d_forward_all_ignored_index_contract                 |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_out_of_range_target_rejected_in_isolated_process              |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_undefined_loss_gradient_and_contiguous_copy_fastpath          |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_byte_target                                                   |      1 |       0 |        1 |
| tests/test_nonzero_numpy.py                                   | test_nonzero_numpy                                                 |      1 |       0 |        1 |
| tests/test_nonzero_numpy.py                                   | test_nonzero_numpy_low_precision                                   |      1 |       0 |        1 |
| tests/test_normal_functional.py                               | test_normal_functional                                             |      1 |       0 |        1 |
| tests/test_ones.py                                            | test_ones                                                          |      1 |       0 |        1 |
| tests/test_ones.py                                            | test_ones_empty                                                    |      1 |       0 |        1 |
| tests/test_outer.py                                           | test_outer                                                         |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_single                         |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_multi                          |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_infers_terminal_total_L        |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_empty_output                   |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_noncontiguous_dense            |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_float64_preserves_bits         |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_float16_preserves_bits         |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_validation                     |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_revalidates_mutated_offsets    |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_                                                |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_default_params                                  |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_mean_std                                        |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_inplace_semantics                               |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_non_contiguous                                  |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_empty                                           |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_batched_key                                     |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_stream_continuity                               |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_large_offset                                    |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_statistics                                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_partition                                       |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_partition_rejects_nonpositive_tiles             |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_partition_rejects_nonpositive_max_grid          |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_codegen_config_balance_grid_defaults_off                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_codegen_config_accepts_balance_grid_opt_in                    |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_partition_covers_each_tile_once                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_generated_wrapper_source_and_runtime_partition  |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_cache_isolation                                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_real_kernel_covers_non_power_of_two_tail        |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_backward                                                      |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_dispatch_and_compute                                          |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_saved_hooks_and_fresh_data                                    |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_nondefault_stream                                             |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_polygamma_derivative_wide_positive_domain                     |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_negative_order_autograd_error_and_no_mutation                 |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_higher_order_index_uses_compact_derivative_loop               |      1 |       0 |        1 |
| tests/test_prod.py                                            | test_prod                                                          |      1 |       0 |        1 |
| tests/test_prod.py                                            | test_prod_dim_int                                                  |      1 |       0 |        1 |
| tests/test_prod.py                                            | test_prod_dim_multi_tile                                           |      1 |       0 |        1 |
| tests/test_prod.py                                            | test_reduction_integer_reductions                                  |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel                                          |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_last_axis                                |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_extremes                                 |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_tie_cases                                |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_round_trip                               |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_float_zero_points                        |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_float_zero_points_tie_cases              |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_float_zero_points_qscheme_differs        |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_out                                      |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_out_matches_aten_out                     |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_out_rejects_wrong_dtype                  |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_out_noncontiguous                        |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_non_float_input                  |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_float_zero_point_non_float_input |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_bad_axis                         |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_cpu_qparams                      |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_multi_dim_qparams                |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_short_qparams                    |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_integer_scales                   |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_unsupported_dtype                |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_out_of_range_zero_point          |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_zero_point_error_matches_native          |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_accepts_valid_zero_points                |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg                                                       |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_                                                      |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_backward                                              |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_backward_functional                                   |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_backward_noncontiguous                                |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_backward_single_kernel                                |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_spec_float                                            |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_spec_int_promote                                      |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg__spec                                                 |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_special_values                                        |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_scalar_params                                         |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_                                              |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_ignores_upstream                              |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_results_are_independent                       |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_non_contiguous                                |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_rejects_leaf                                  |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_rejects_leaf_view                             |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_overloads                                     |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_multiple_inputs                               |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_uses_triton_kernel                            |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_real_dispatch                                 |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_graph_reuse                                   |      1 |       0 |        1 |
| tests/test_reflection_pad1d_backward.py                       | test_reflection_pad1d_backward                                     |      1 |       0 |        1 |
| tests/test_relu6_.py                                          | test_relu6_                                                        |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward                                    |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_output_dtype_mismatch         |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_input_takes_input_options     |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor                                           |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_lazy_bits                                 |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_gradient                                  |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_invalid_shape                             |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_tiled_copy                                |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round                                                         |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_                                                        |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_out                                                     |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_low_precision                                           |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round__low_precision                                          |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_out_low_precision                                       |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_decimals                                                |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_decimals_half_scaled_tie                                |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_half_to_even                                            |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward                                                |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward_registered_dispatch                            |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward_noncontiguous                                  |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward_single_kernel                                  |      1 |       0 |        1 |
| tests/test_rrelu_with_noise_backward.py                       | test_rrelu_with_noise_backward                                     |      1 |       0 |        1 |
| tests/test_safe_softmax.py                                    | test_safe_softmax                                                  |      1 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable.py | test_scaled_dot_product_fused_attention_overrideable               |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_vjp                                                           |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_registered_forward_backward                                   |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_index_autograd                                                |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_fresh_gradients                                      |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_current_stream_and_hooks                             |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_saved_tensor_hook_layout                             |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_vjp                                            |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_native_unsupported_gradient_shape              |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_invalid_dim                                    |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_supplied_gradient                                     |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_repeated_destinations_vjp                             |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_indices                                       |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_transposed_scatter_layout                                     |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_frozen_larger_source                                          |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_shape                                         |      1 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter                                                |      1 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter_with_self_overlapping_input                    |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_vjp                                                           |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_sign_always_zero                                              |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_registered_forward_backward                                   |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_pointwise_autograd                                            |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_prepared_fresh_gradients                                      |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_prepared_current_stream_and_hooks                             |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_prepared_saved_tensor_hook_layout                             |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_sign_gradient_is_independent_and_writable                     |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_sign_backward_does_not_retain_input_values                    |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh                                                          |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_large_values                                             |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_                                                         |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_spec_float                                               |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_spec_int_promote                                         |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh__spec                                                    |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_special_values                                           |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_scalar_params                                            |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_int_extreme_values                                       |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                            | test_slow_conv2d_backward                                          |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                            | test_slow_conv2d_backward_dispatches_to_gems                       |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                            | test_slow_conv2d_backward_output_mask_combinations                 |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                            | test_slow_conv2d_backward_float64_exact                            |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d                                         |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_bias                                    |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_strided_bias                            |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_output_padding_dilation                 |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_scalar_stride                           |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_wide_inner_row                                        |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax                                                       |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_underscore_softmax                                            |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_underscore_softmax_half_to_float                              |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_out                                                   |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_out                                          |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward                                              |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_split_reduction                              |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_dim_and_empty                                |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_consumes_forward_output                      |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_kernel_attribution                           |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_out_and_strided_grad                         |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_split_grid_limit                                              |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward                                         |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_matches_native_autograd                 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_broadcast                               |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_large_vector_bias                       |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_needs_input_grad                        |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_zero_scalars                            |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_dispatch                                |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_single_kernel_attribution               |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_empty_pattern                           |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_inference_unchanged                     |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_backward                             |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_backward_csc                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_backward_non_contiguous_values       |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_backward_needs_input_grad            |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_backward_dispatch_and_cpu_isolation  |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_infer_size_cpu_indices               |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum                                                |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_keeps_layout_not_values                        |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_explicit_zeros                                 |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_empty_input                                    |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_dtype                                          |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_unsorted_columns                               |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_out                                            |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_rejects_bad_request                            |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward                                |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_output_mask                    |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_empty_rows                     |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_large_n                        |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_rejects_strided_self           |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_rejects_shape_mismatch         |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_rejects_unknown_reduce         |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_rejects_prod                   |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_strided_inputs                 |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_dispatch_reaches_gems_impl                                    |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_tile.py                     | test_sparse_semi_structured_tile                                   |      1 |       0 |        1 |
| tests/test_special_bessel_j1.py                               | test_special_bessel_j1                                             |      1 |       0 |        1 |
| tests/test_special_bessel_j1.py                               | test_special_bessel_j1_small_int                                   |      1 |       0 |        1 |
| tests/test_special_entr.py                                    | test_special_entr                                                  |      1 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc                                              |      1 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_boundary_x_zero                              |      1 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_boundary_a_one                               |      1 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_boundary_large_x                             |      1 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_broadcast                                    |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_backward                                           |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_backward_strides                                   |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_backward_edges                                     |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_backward_negative_views                            |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_double_backward                                    |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_forward_only_override                              |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_backward_fp64                                      |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit                                                 |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit_out                                             |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit_eps_none                                        |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit_extreme_values                                  |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit_nan_input                                       |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit_inf_input                                       |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit_out_of_range                                    |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit_out_eps_none                                    |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit_out_out_of_range                                |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit_out_extreme_values                              |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit_out_nan_input                                   |      1 |       0 |        1 |
| tests/test_special_logit.py                                   | test_special_logit_out_inf_input                                   |      1 |       0 |        1 |
| tests/test_special_ndtri_backward.py                          | test_special_ndtri_backward                                        |      1 |       0 |        1 |
| tests/test_special_ndtri_backward.py                          | test_special_ndtri_backward_strides                                |      1 |       0 |        1 |
| tests/test_special_ndtri_backward.py                          | test_special_ndtri_backward_edges                                  |      1 |       0 |        1 |
| tests/test_special_ndtri_backward.py                          | test_special_ndtri_backward_tail                                   |      1 |       0 |        1 |
| tests/test_special_ndtri_backward.py                          | test_special_ndtri_backward_negative_views                         |      1 |       0 |        1 |
| tests/test_special_ndtri_backward.py                          | test_special_ndtri_double_backward                                 |      1 |       0 |        1 |
| tests/test_special_ndtri_backward.py                          | test_special_ndtri_forward_only_override                           |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py          | test_special_shifted_chebyshev_polynomial_w                        |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py          | test_special_shifted_chebyshev_polynomial_w_n_out_of_range         |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_broadcast                                        |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_out                                              |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_tensor_scalar                                    |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_tensor_scalar_out                                |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_scalar_tensor                                    |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_scalar_tensor_out                                |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_special_values                                   |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_numerical_regimes                                |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_negative_noninteger_q                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_integer_promotion                                |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_half_bfloat16_promotion                          |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_rejects_native_low_precision                     |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_out_exact_alias                                  |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_out_partial_overlap_rejected                     |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_out_casts_after_float_compute                    |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_q_gradient                                       |      1 |       0 |        1 |
| tests/test_special_zeta.py                                    | test_special_zeta_x_gradient_is_not_implemented                    |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_all_size_one_dims                                     |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_dim                                                   |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_dims                                                  |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_noncontiguous_layout                                  |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_keeps_conjugate_bit                                   |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_result_writes_through_to_input                        |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_backward                                              |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_out_of_range_dim_raises                               |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_out_of_range_dims_raises                              |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_duplicate_dims_raises                                 |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_rejects_non_tensor                                    |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                             | test_standard_gamma_grad                                           |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                             | test_standard_gamma_grad_near_mode                                 |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                             | test_standard_gamma_grad_away_from_mode                            |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                             | test_standard_gamma_grad_small_output                              |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                             | test_standard_gamma_grad_mismatched_dtype_raises                   |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                             | test_standard_gamma_grad_integer_dtype_raises                      |      1 |       0 |        1 |
| tests/test_subtract_.py                                       | test_subtract                                                      |      1 |       0 |        1 |
| tests/test_subtract_.py                                       | test_subtract_float_alpha_rejected                                 |      1 |       0 |        1 |
| tests/test_subtract_.py                                       | test_subtract__float_alpha_rejected                                |      1 |       0 |        1 |
| tests/test_subtract_.py                                       | test_subtract_                                                     |      1 |       0 |        1 |
| tests/test_subtract_.py                                       | test_subtract_value_ranges                                         |      1 |       0 |        1 |
| tests/test_subtract_.py                                       | test_subtract__value_ranges                                        |      1 |       0 |        1 |
| tests/test_subtract_.py                                       | test_subtract_alpha_params                                         |      1 |       0 |        1 |
| tests/test_subtract_.py                                       | test_subtract__alpha_params                                        |      1 |       0 |        1 |
| tests/test_subtract_.py                                       | test_subtract_int_dtype_edges                                      |      1 |       0 |        1 |
| tests/test_subtract_.py                                       | test_subtract_broadcast                                            |      1 |       0 |        1 |
| tests/test_subtract_.py                                       | test_subtract__broadcast                                           |      1 |       0 |        1 |
| tests/test_swapdims_.py                                       | test_swapdims_                                                     |      1 |       0 |        1 |
| tests/test_swapdims_.py                                       | test_swapdims__negative_dims                                       |      1 |       0 |        1 |
| tests/test_swapdims_.py                                       | test_swapdims__non_contiguous                                      |      1 |       0 |        1 |
| tests/test_swapdims_.py                                       | test_swapdims__scalar_and_empty                                    |      1 |       0 |        1 |
| tests/test_swapdims_.py                                       | test_swapdims__aliasing                                            |      1 |       0 |        1 |
| tests/test_swapdims_.py                                       | test_swapdims__version_counter                                     |      1 |       0 |        1 |
| tests/test_swapdims_.py                                       | test_swapdims__version_counter_identity                            |      1 |       0 |        1 |
| tests/test_swapdims_.py                                       | test_swapdims__invalid_dims                                        |      1 |       0 |        1 |
| tests/test_swapdims_.py                                       | test_swapdims__expanded_overlap                                    |      1 |       0 |        1 |
| tests/test_swapdims_.py                                       | test_swapdims__int_dtypes                                          |      1 |       0 |        1 |
| tests/test_tan_backward.py                                    | test_tan_backward                                                  |      1 |       0 |        1 |
| tests/test_tan_backward.py                                    | test_tan_backward_zero                                             |      1 |       0 |        1 |
| tests/test_tan_backward.py                                    | test_torch_tan_dispatches_to_gems                                  |      1 |       0 |        1 |
| tests/test_tan_backward.py                                    | test_torch_tan_cpu_autograd_isolated                               |      1 |       0 |        1 |
| tests/test_tan_backward.py                                    | test_tan_backward_strided                                          |      1 |       0 |        1 |
| tests/test_tan_backward.py                                    | test_tan_float64_precision                                         |      1 |       0 |        1 |
| tests/test_tan_backward.py                                    | test_tan_backward_first_order_only                                 |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_accuracy_thnn_fused_gru_cell                                  |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_accuracy_thnn_fused_gru_cell_noncontiguous                    |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_accuracy_thnn_fused_gru_cell_empty                            |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_accuracy_thnn_fused_gru_cell_hidden_bias_without_input_bias   |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_accuracy_thnn_fused_gru_cell_rejects_input_bias_only          |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_thnn_fused_gru_cell_rejects_unsupported_dtype                 |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_accuracy_thnn_fused_gru_cell_out                              |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_accuracy_thnn_fused_gru_cell_out_resize                       |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_thnn_fused_gru_cell_out_aliases_input                         |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_thnn_fused_gru_cell_out_rejects_invalid_dtype                 |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_thnn_fused_gru_cell_out_rejects_invalid_device                |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_thnn_fused_gru_cell_out_rejects_overlapping_outputs           |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                             | test_thnn_fused_gru_cell_backward_end_to_end                       |      1 |       0 |        1 |
| tests/test_tile.py                                            | test_tile                                                          |      1 |       0 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_w8a16_fp8                                                |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_tril_indices                                                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_triu_indices                                                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_tril_indices_default_options                                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_triu_indices_default_options                                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_tril_indices_sparse_int64_extremes                            |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_triu_indices_sparse_int64_extremes                            |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_tril_indices_far_offset_fast_paths                            |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_triu_indices_far_offset_fast_paths                            |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_tril_indices_int32_emitted_value_boundary                     |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_triu_indices_int32_emitted_value_boundary                     |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_tril_indices_rejects_unrepresentable_int32_value              |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_triu_indices_rejects_unrepresentable_int32_value              |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_tril_indices_invalid_arguments                                |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_triu_indices_invalid_arguments                                |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_tril_indices_rejects_size_overflow                            |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_triu_indices_rejects_size_overflow                            |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_tril_indices_rejects_allocation_size_overflow                 |      1 |       0 |        1 |
| tests/test_triangular_indices.py                              | test_triu_indices_rejects_allocation_size_overflow                 |      1 |       0 |        1 |
| tests/test_triu.py                                            | test_triu                                                          |      1 |       0 |        1 |
| tests/test_triu.py                                            | test_triu_noncontiguous                                            |      1 |       0 |        1 |
| tests/test_triu.py                                            | test_triu_                                                         |      1 |       0 |        1 |
| tests/test_triu.py                                            | test_triu_inplace_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                         | test_unflatten_dense_tensors                                       |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                         | test_unflatten_dense_tensors_metadata                              |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                         | test_unflatten_dense_tensors_strided_flat                          |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                         | test_unflatten_dense_tensors_exceeds_flat                          |      1 |       0 |        1 |
| tests/test_unique_consecutive.py                              | test_accuracy_unique_consecutive                                   |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py                    | test_vjp                                                           |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py                    | test_registered_forward_backward                                   |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py                    | test_masked_broadcast                                              |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py                    | test_index_autograd                                                |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py                    | test_negative_indices_forward_parity                               |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py                    | test_masked_index_does_not_save_input_values                       |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py                    | test_broadcast_singleton_and_empty_fill                            |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                          | test_upsample_bilinear2d_aa                                        |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                          | test_upsample_bilinear2d_aa_downsampling                           |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                          | test_upsample_bilinear2d_aa_non_contiguous                         |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                          | test_upsample_bilinear2d_aa_empty_and_singleton                    |      1 |       0 |        1 |
| tests/test_upsample_nearest2d.py                              | test_upsample_nearest2d                                            |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d.py                        | test_upsample_nearest_exact3d                                      |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args                               |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args_invalid                       |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args_dense_and_scalar              |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args_invalid_high_rank             |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args_values_nnz                    |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args_singleton_uncoalesced_values  |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args_strided_offset                |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args_error_across_tiles            |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args_index_dtype_message           |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args_dispatch                      |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy                                 |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_dtype_mapping                   |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_values                          |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_noncontiguous_batch             |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_transposed                      |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_high_rank_noncontiguous         |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_expanded                        |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_storage_offset                  |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_independent_storage             |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_empty                           |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_error_paths                     |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward                           |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_requires_contiguous       |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_rejects_invalid_dim       |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_empty_reduction           |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_special_norms             |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_double_backward           |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward                                                |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_broadcast                                      |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_grad_self_is_reduced                           |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_mixed_dtype                                    |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_mixed_precision                                |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_zero_self_and_grad                             |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_zero_other_grad_other                          |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_noncontiguous                                  |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_broadcast_strided                              |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_fp64_precision                                 |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_rejects_wrong_grad_shape                       |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_empty                                          |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_registered_dispatch                            |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_unit_grad                                      |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                                  | test_xlogy_backward_keeps_cpu_autograd                             |      1 |       0 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_special_values                               |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_storage_offset                               |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_fallback                                     |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_scalar_delegates                             |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_metadata_delegates                           |      0 |       1 |        1 |
| tests/test_prod.py                                            | test_integer_product_override_non_inner                            |      0 |       1 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_spec_fp8                                              |      0 |       1 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_multi_device                              |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8_weight_updates                             |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8_encodings                                  |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8                                            |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8_mthreads_shapes                            |      0 |       1 |        1 |
| tests/test_round.py                                           | test_round_fp8                                                     |      0 |       1 |        1 |
| tests/test_round.py                                           | test_round__fp8                                                    |      0 |       1 |        1 |
| tests/test_round.py                                           | test_round_out_fp8                                                 |      0 |       1 |        1 |
| tests/test_round.py                                           | test_round_decimals_aten_overload                                  |      0 |       1 |        1 |
| tests/test_sign_backward.py                                   | test_backward_input_device_guard                                   |      0 |       1 |        1 |
| tests/test_sinh.py                                            | test_sinh_spec_fp8                                                 |      0 |       1 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_half_to_float                                |      0 |       1 |        1 |
| tests/test_softmax.py                                         | test_hopper_single_tail                                            |      0 |       1 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_expanded_grad                           |      0 |       1 |        1 |
| tests/test_special_bessel_j1.py                               | test_special_bessel_j1_rejects_fp8                                 |      0 |       1 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py          | test_special_shifted_chebyshev_polynomial_w_non_finite             |      0 |       1 |        1 |
| tests/test_subtract_.py                                       | test_ascend_subtract_integer_wrap                                  |      0 |       1 |        1 |
| tests/test_subtract_.py                                       | test_ascend_subtract_mixed_integer_wrap                            |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_w8a16_fp8_grouped_scale_nvidia                           |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_w8a16_fp8_row_scale                                      |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_edges                                                |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_all_encodings                                        |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_empty                                                |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_strides_graph_and_ties                               |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_validation                                           |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_partition_tails                                      |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_partition_cutoff_ties                                |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_single_group_scales                                  |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_ascend                                               |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_edges_ascend                                         |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_maximum_row_ascend                                   |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_all_finite_encodings_ascend                          |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_graph_replay_changed_inputs_ascend                   |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_large_cutoff_ties_and_zero_scale_ascend              |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_unaligned_storage_and_current_stream_ascend          |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_large_k_ascend                                       |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_over_sort_capacity_ascend                            |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                                  | test_topk_fp8_output_dtype_and_strides_ascend                      |      0 |       1 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args_merge_tail                    |      0 |       1 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py                 | test_validate_sparse_coo_tensor_args_broadcast_columns             |      0 |       1 |        1 |
| tests/test_vander_kunlunxin.py                                | test_vander_large_flat_offset                                      |      0 |       1 |        1 |
| TOTAL                                                         |                                                                    |    463 |      48 |      511 |
