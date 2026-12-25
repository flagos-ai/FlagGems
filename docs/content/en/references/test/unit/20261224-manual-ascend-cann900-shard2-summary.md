|                         filepath                          |                               function                                | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------------------- | --------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_prune_keywords.py                     | tests/ppu/test_gemm_prune_keywords.py                                 |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                               | test_scaled_mm_v2                                                     |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                               | test_scaled_mm_v2_bias                                                |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                               | test_scaled_mm_v2_vs_torch                                            |      0 |      0 |       1 |        1 |
| tests/test_acos.py                                        | test_acos_backward_fused_kernel_count                                 |      0 |      0 |       1 |        1 |
| tests/test_addmv.py                                       | test_addmv_backward_fused_kernel_count                                |      0 |      0 |       1 |        1 |
| tests/test_addmv.py                                       | test_addmv_backward_fp64_cancellation                                 |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                       | test_angle_backward_complex                                           |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                       | test_angle_backward_zero_and_axes                                     |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                       | test_angle_backward_single_kernel                                     |      0 |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_float8_byte_path                        |      0 |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_out_float8_byte_path                    |      0 |      0 |       1 |        1 |
| tests/test_atan2_backward.py                              | test_atan2_backward_large_contiguous                                  |      0 |      0 |       1 |        1 |
| tests/test_atan2_backward.py                              | test_atan2_backward_broadcast_reduction                               |      0 |      0 |       1 |        1 |
| tests/test_conj.py                                        | test_conj                                                             |      0 |      0 |       1 |        1 |
| tests/test_conj.py                                        | test__conj                                                            |      0 |      0 |       1 |        1 |
| tests/test_conj.py                                        | test__conj_returns_zero_copy_conjugate_view                           |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_fp16_input_weight_same_shape                    |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_fp16_unaligned_input                            |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_singleton_nonunit_stride                                    |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_float8_e8m0fnu                                      |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_float8_e8m0fnu_to_float32                           |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_functional_float8                                           |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_thead_copy_runtime_row_strides                                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                 | test_cudnn_affine_grid_generator                                      |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                 | test_cudnn_affine_grid_generator_identity                             |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                 | test_cudnn_affine_grid_generator_out                                  |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                 | test_cudnn_affine_grid_generator_non_contiguous                       |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                 | test_cudnn_affine_grid_generator_fp64_precision                       |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                 | test_cudnn_affine_grid_generator_out_resizes                          |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                 | test_cudnn_affine_grid_generator_out_non_contiguous                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                 | test_cudnn_affine_grid_generator_out_rejects                          |      0 |      0 |       1 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_fp8                                                      |      0 |      0 |       1 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_fp64_scale                                               |      0 |      0 |       1 |        1 |
| tests/test_embedding.py                                   | test_evas_embedding_row_shards                                        |      0 |      0 |       1 |        1 |
| tests/test_embedding.py                                   | test_embedding_dense_backward                                         |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine_transposed            |      0 |      0 |       1 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                  | test_fill_mem_eff_dropout_mask_                                       |      0 |      0 |       1 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                  | test_fill_mem_eff_dropout_mask__value_range                           |      0 |      0 |       1 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                  | test_fill_mem_eff_dropout_mask__inplace                               |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor                                        |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor_noncontiguous_and_special_values       |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_scalar                                        |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                 | test_float_power_scalar_tensor                                        |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor_out                                    |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_scalar_out                                    |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                 | test_float_power_scalar_tensor_out                                    |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor_out_noncontiguous                      |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                 | test_float_power_out_rejects_non_double_output                        |      0 |      0 |       1 |        1 |
| tests/test_fp8_einsum.py                                  | test_accuracy_fp8_einsum                                              |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_reservations_interoperate_with_native_rand         |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_large_64bit_indexing                               |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_rejects_graph_capture_without_consuming_rng        |      0 |      0 |       1 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_complex_rejected                               |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                    | test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator  |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                    | test_enabled_flagtree_policy_propagates_contract_failures             |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                    | test_cost_model_failures_fuse_only_auto                               |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                    | test_auto_source_failure_warns_once_retries_and_recovers              |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                    | test_cost_model_singleton_does_not_load_or_swallow_legacy_failure     |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                    | test_flagtree_proposer_cache_tracks_resolved_model_version            |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                    | test_strict_prune_auto_missing_model_retries_legacy_space             |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                    | test_hopper_mm_config_compiles_without_runtime_registration           |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                    | test_mul_config_compiles_and_binds_runtime_kernels                    |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                    | test_libcache_concurrent_write_on_signal                              |      0 |      0 |       1 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_complex                                    |      0 |      0 |       1 |        1 |
| tests/test_linalg_norm.py                                 | test_matrix_2d                                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_norm.py                                 | test_matrix_batch                                                     |      0 |      0 |       1 |        1 |
| tests/test_linalg_norm.py                                 | test_keepdim_dtype                                                    |      0 |      0 |       1 |        1 |
| tests/test_log2.py                                        | test_log2_complex                                                     |      0 |      0 |       1 |        1 |
| tests/test_log2.py                                        | test_log2__complex                                                    |      0 |      0 |       1 |        1 |
| tests/test_lt_.py                                         | test_lt__float8                                                       |      0 |      0 |       1 |        1 |
| tests/test_lt_.py                                         | test_lt_scalar__float8                                                |      0 |      0 |       1 |        1 |
| tests/test_lt_.py                                         | test_lt_float8_out_of_place_reference                                 |      0 |      0 |       1 |        1 |
| tests/test_matrix_H.py                                    | test_matrix_H_conjugate_state                                         |      0 |      0 |       1 |        1 |
| tests/test_matrix_H.py                                    | test_matrix_H_registered_dispatch_preserves_lazy_conj_and_backward    |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_with_indices_backward.py            | test_accuracy_max_pool3d_with_indices_backward_channels_last_3d       |      0 |      0 |       1 |        1 |
| tests/test_multiply_.py                                   | test_multiply__low_precision_fp8                                      |      0 |      0 |       1 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_fp8                                               |      0 |      0 |       1 |        1 |
| tests/test_pad_packed_sequence.py                         | test_pad_packed_sequence                                              |      0 |      0 |       1 |        1 |
| tests/test_pad_packed_sequence.py                         | test_pad_packed_sequence_padding                                      |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                          | test_rms_norm_w8a16_fp8_weight_updates                                |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                          | test_rms_norm_w8a16_fp8_encodings                                     |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                          | test_rms_norm_w8a16_fp8                                               |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                          | test_rms_norm_w8a16_fp8_mthreads_shapes                               |      0 |      0 |       1 |        1 |
| tests/test_round.py                                       | test_round_fp8                                                        |      0 |      0 |       1 |        1 |
| tests/test_round.py                                       | test_round__fp8                                                       |      0 |      0 |       1 |        1 |
| tests/test_round.py                                       | test_round_out_fp8                                                    |      0 |      0 |       1 |        1 |
| tests/test_round.py                                       | test_round_decimals_half_scaled_tie                                   |      0 |      0 |       1 |        1 |
| tests/test_round.py                                       | test_round_backward_single_kernel                                     |      0 |      0 |       1 |        1 |
| tests/test_round.py                                       | test_round_decimals_aten_overload                                     |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm                                                        |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm_out                                                    |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm_empty                                                  |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm_schema                                                 |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm_fast_route                                             |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm_descriptor_dtype_switch                                |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_tensor                                              |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_tensor_nan_inf                                      |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_tensor_sorter                                       |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_tensor_noncontiguous                                |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_scalar                                              |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_tensor_out                                          |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_scalar_out                                          |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_byte_boundaries                                     |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_scalar_byte_boundaries                              |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_2d                                 |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_lengths                            |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_1d                                 |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_out                                |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_noncontiguous_out                  |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_fallback                           |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_mixed_dtype                               |      0 |      0 |       1 |        1 |
| tests/test_sin_backward.py                                | test_backward_input_device_guard                                      |      0 |      0 |       1 |        1 |
| tests/test_sin_backward.py                                | test_prepared_current_stream_and_hooks                                |      0 |      0 |       1 |        1 |
| tests/core/test_benchmark_recording.py                    | test_supported_timings_survive_partial_skips                          |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_later_parameter_cannot_hide_failure                              |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_teardown_failure_overrides_successful_call                       |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_all_skipped_parameters_remain_skipped                            |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_reference_only_reporting_is_unchanged                            |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_recording_disabled_leaves_results_untouched                      |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_preserves_values_and_metadata                         |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_observes_view_values_without_mutation                 |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_changed_values                                |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_shape                                   |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_dtype                                   |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_device                                  |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_allows_host_only_contracts                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_replay_uses_fixed_retry_count                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_vendor_backend_uses_graph_replay                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_unsupported_replay_falls_back_to_event           |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_transposed_and_expanded                      |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_levels                                       |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_mutation_through_view                        |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_dispatch_stability                           |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_inference_tensor                             |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_scalar_and_empty                             |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_dtype_dispatch                               |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos                                                             |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos_backward_registered_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos_backward_special_values                                     |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos_backward_noncontiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos_backward_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                         | test_adaptive_max_pool1d_accuracy                                     |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                         | test_adaptive_max_pool1d_list_output_size                             |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                         | test_adaptive_max_pool1d_edge_cases                                   |      1 |      0 |       0 |        1 |
| tests/test_add_rms_norm.py                                | test_add_rms_norm                                                     |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv                                                            |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv_backward_registered_dispatch                               |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv_backward_broadcast_bias                                    |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv_backward_single_input                                      |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv_backward_noncontiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                       | test_addmv_backward_empty_dimensions                                  |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all                                                              |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_dim                                                          |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_dims                                                         |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_reduction_limits                                             |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_scalar_and_tail_accuracy                                     |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_grid_stride_accuracy                                         |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_stage_one_every_tile_accuracy                                |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_stage_two_multitile_accuracy                                 |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_real_core_dim_and_ub_limits                                  |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_noncontiguous_accuracy                                       |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_empty_identity_without_launch                                |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_floating_truth_accuracy                                      |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_dim_and_dims_exact_accuracy                                  |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_dim_nested_loops_accuracy                                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_dim_tail_masks_review                                        |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                       | test_angle                                                            |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                       | test_angle_backward_real                                              |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                       | test_angle_backward_registered_dispatch                               |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                       | test_angle_backward_noncontiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                     | test_arcsinh                                                          |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                     | test_arcsinh_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy                                         |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_default_storage_offset                  |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_out_noncontiguous                       |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_out_resizes                             |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_out_aliases_input                       |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_out_dtype_mismatch_raises               |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                              | test_atan2_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                              | test_atan2_backward_singular                                          |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                              | test_backward_real_dispatch                                           |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                              | test_backward_uses_gems_compute                                       |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                              | test_atan2_backward_bf16_broadcast_rounding                           |      1 |      0 |       0 |        1 |
| tests/test_avg_pool2d.py                                  | test_avg_pool2d                                                       |      1 |      0 |       0 |        1 |
| tests/test_avg_pool2d.py                                  | test_avg_pool2d_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                            | test_batch_norm_stats                                                 |      1 |      0 |       0 |        1 |
| tests/test_bilinear.py                                    | test_bilinear                                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift.py                          | test_bitwise_left_shift                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar_extremes                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar_tensor_bounds                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar_                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar__tensor_bounds                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar__extremes                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar__bool_edge                                    |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                    | test_can_cast_category_boundaries                                     |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                    | test_can_cast_full_dtype_grid                                         |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                    | test_can_cast_registered_on_composite_key                             |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat                                                              |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_empty_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_out_matches_reference                                        |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_single_input_is_a_copy                                       |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_multi_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_fake_tensor_never_reads_storage                              |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_export_uses_custom_op                                        |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_out_fake_meta_and_functionalize                              |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_meta_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul                                                     |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_nan_inf                                             |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_empty_list                                  |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_non_tensor                                  |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_1d_matrix                                   |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_3d_tensor                                   |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_mismatched_dims                             |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_int_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_out_rejects_wrong_dtype                             |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                              | test_clamp_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                              | test_clamp_backward_one_sided                                         |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                              | test_clamp_backward_expanded_grad                                     |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                              | test_clamp_backward_noncontiguous_input                               |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                              | test_clamp_backward_nan_and_boundary                                  |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                              | test_clamp_backward_rounded_bounds                                    |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                              | test_clamp_backward_integer_bounds                                    |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                  | test_coalesced_                                                       |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                  | test_coalesced__toggle                                                |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                  | test_coalesced__invalid_layout                                        |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d.py                            | test_conv_depthwise2d                                                 |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d                                                 |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_bias                                            |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_dilation                                        |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_groups                                          |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_output_padding                                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_same_dtype                                          |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_flat_grid_cap_stays_in_bounds                               |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_broadcast                                           |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_dtype_fallback                                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_mixed_dtype_triton                                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_functional_same_dtype                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_functional_broadcast                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_contiguous_boundaries_exact                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_empty_exact                                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_noncontiguous_source_exact                                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_noncontiguous_destination_exact                             |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_dtype_conversion_matches_cpu                                |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_broadcast_sources_exact                                     |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_unaligned_storage_offset_exact                              |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_preserves_special_values_exact                              |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_across_devices_exact                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_across_devices_is_refused_when_re_entered                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_identical_alias_is_a_no_op                                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_functional_shapes_exact                                     |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_functional_strided_template_exact                           |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_functional_cross_dtype_exact                                |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_splits_when_wider_than_pointwise_can_index                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_flat_grid_never_exceeds_core_dim                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_capped_grid_covers_every_tile                               |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_flat_kernel_offset_widths_agree                                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_real_large_input_exact                                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_ascend_review_lazy_bits                                     |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_ascend_review_overlap                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_ascend_review_lazy_same_storage                             |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_ascend_review_component_capped_offsets                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_rejects_expanded_destination                                |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_capped_grid_unaligned_tail                                  |      1 |      0 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                       | test_cosine_embedding_loss                                            |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_posdim                                             |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_posdim_with_nan                                    |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_posdim_bool                                        |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_negdim                                             |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_negdim_with_nan                                    |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_negdim_bool                                        |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_dim0                                               |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad                                                          |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_                                                         |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_out_byte                                                 |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_value_ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad__value_ranges                                            |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_out_value_ranges                                         |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_params                                                   |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_out_params                                               |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_byte                                                     |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy                                                    |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_int                                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_low_precision                                      |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_single_element                                     |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_value_ranges                                       |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_params                                             |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_ascend_strided_copy                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_ascend_storage_word_views                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_ascend_grid_stride                                 |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_coo                                                |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_matches_indices_formula                            |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_unsupported_layouts_raise                          |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_dispatch_stability                                 |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                    | test_dropout_                                                         |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                    | test_dropout__noop                                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding.py                                   | test_embedding                                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding.py                                   | test_embedding_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_matches_reference                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_long_bags                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_invalid_indices                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_fp32_coefficients                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_direct_table_operand                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_column_major_grad_output                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_noncontiguous_inputs                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_validation                                  |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist.py                              | test_euclidean_dist                                                   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine                       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine_grad_factor           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_boundaries    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_out           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_noncontiguous |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_empty         |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_fake_quantize_per_tensor_affine_cachemask_invalid_qparams        |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                   | test_full_like                                                        |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_rng_bridge_build_failure                           |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_python_reservation_matches_native                  |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_python_reservation_contract                        |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout                                                    |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_layout                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_generator_replay_and_independence                  |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_generator_word_increment                           |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_generator_counter_carry                            |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_generator_offset_overflow_leaves_state_unchanged   |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_default_generator_replay                           |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_empty_default_rng                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_rejects_nonfloating_dtype                          |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_rejects_wrong_generator_device                     |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_concurrent_generator_reservations                  |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_aten_autograd_uses_gems                            |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_checkpoint_replays_default_rng                     |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_special_values                                     |      1 |      0 |       0 |        1 |
| tests/test_gcd_.py                                        | test_gcd_                                                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler                                                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_oh_ne_iw                                            |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_nearest_half_integer                                |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_dim_one_reflection                                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_5d                                                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_5d_varied_output                                    |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_out_of_range_grid                                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_empty_output                                        |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_error_paths                                         |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell                                                |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_zero_sized                                     |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_invalid_input                                  |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_autograd_graph                                 |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_keyword_arguments                              |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid_backward.py                        | test_hardsigmoid_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_heaviside.py                                   | test_heaviside_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_heaviside.py                                   | test_heaviside_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                       | test_hspmm_accuracy                                                   |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                       | test_hspmm_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                       | test_hspmm_uncoalesced_input                                          |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                          | test_i0                                                               |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                          | test_i0_                                                              |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                          | test_i0_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                          | test_i0_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                     | test_ilshift                                                          |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                     | test_ilshift_int8                                                     |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                     | test_ilshift_range                                                    |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                     | test_ilshift_broadcast_shift_counts                                   |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                     | test_ilshift_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                     | test_ilshift_scalar_shift                                             |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                     | test_ilshift_zero_count_range                                         |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_functional                               |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_multi_index                              |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_none_slot                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_bool_mask                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_negative_index                           |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_matches_autograd_grad                    |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_no_index_identity                        |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                     | test_inverse                                                          |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                     | test_inverse_batch                                                    |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                     | test_inverse_requires_pivoting                                        |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                     | test_inverse_identity_product                                         |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                     | test_inverse_noncontiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                     | test_inverse_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                     | test_inverse_unsupported_dtype                                        |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                    | test_isfinite                                                         |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                    | test_isfinite_ascend_large_shapes                                     |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py              | test_jagged_to_padded_dense_forward                                   |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py              | test_jagged_to_padded_dense_forward_padding                           |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                  | test_leaky_relu                                                       |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                  | test_leaky_relu_                                                      |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                  | test_leaky_relu_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                  | test_leaky_relu_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libentry_uses_process_local_lock                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libentry_replaces_inherited_lock                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libentry_fork_child_first_calls_share_one_lock                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_flagtune_environment_controls_operator_selection                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_tuning_mode_environment_matrix                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_tuning_mode_defers_missing_package_handling_to_policy            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_flagtune_public_operator_selection                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_flagtune_registered_include_group                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_legacy_fallback_honors_operator_include                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_expanded_request_does_not_probe_platform_package                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_adapted_operator_rejects_invalid_cost_model_setting              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_disabled_flagtune_does_not_probe_platform_package                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_adapted_tuning_mode_prefers_cost_model_when_both_enabled         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_tuning_mode_rejects_non_binary_environment_values                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_adapted_libtuner_switches_default_expanded_and_cost_model        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libtuner_apply_defers_model_availability_to_policy               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_official_triton_libtuner_uses_unadapted_routes                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_decorator_cascade                                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_pass_kernel_arg_via_kw                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_kernel_arg_apply_default                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_threadsafety                                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_descriptor_cache_key_uses_resolved_type                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_descriptor_cache_key_without_descriptor_module                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_model_bundle_missing_error_supports_older_flagtree               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libentry_key_without_vendor_hook                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libentry_key_with_hygon_backend                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libentry_key_normalizes_descriptor_arguments                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libentry_run_normalizes_keyword_descriptors                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libentry_key_orders_specialization_then_dns_then_constexpr       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libentry_key_buckets_integers_by_triton_width                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libentry_launch_options_key_selects_compile_options              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libentry_run_separates_compile_options                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_hash_generation                                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_hash_changes_when_dependency_modified                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_official_triton_treats_model_annotation_as_unadapted             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_operator_fuse_invalidates_existing_dispatch_caches               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_legacy_fallback_prunes_and_restores_tuner_state                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_flagtree_policy_is_bypassed_when_cost_model_is_disabled          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_strict_prune_rejects_illegal_launches                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_bench_treats_backend_compile_error_as_non_candidate              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_bench_still_raises_backend_compile_error_when_strict             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_strict_prune_cost_model_policy                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_cost_model_retries_pruned_expanded_space                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_benchmark_success_count_tracks_finite_uncached_benchmarks        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_ordinary_libtuner_keeps_legacy_benchmark_arguments               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_cost_model_protocol_stays_explicit                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_replay_fallback_reuses_event_config_cache_namespace              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_config_cache_namespace_separates_replay_protocols                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_adapted_config_cache_namespace_separates_tuning_modes            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_benchmark_config_reuses_kernel_context_and_bypasses_caches       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_run_holds_tensor_arguments_weakly                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_benchmark_config_rejects_released_tensor_context                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_libcache_vllm_signal_scenario                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                    | test_tuner_releases_input_after_failure                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_partial_grad                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_large_reduction                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_empty                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_reused_graph_unaligned_gradient            |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor_ex.py                        | test_linalg_ldl_factor_ex                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward_lu_only                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward_b_only                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward_noncontiguous                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward_forward_unchanged                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward_flags                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_vector_1d                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_vector_nd                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_matrix_2d_svd                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_bad_dim_length_rejected                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_ord_without_dim_requires_1d_2d                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_unsupported_matrix_ord_rejected                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_fro_on_1d_rejected                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_vecdot.py                               | test_linalg_vecdot                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_vecdot.py                               | test_linalg_vecdot_out                                                |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2                                                             |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_value_ranges                                                |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_                                                            |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2__value_ranges                                               |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_forward_requires_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_backward_special_values                                     |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_backward_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_backward_permuted_3d                                        |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_noncontiguous                       |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_special_values                      |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_outputs                             |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_reused_graph_unaligned_gradient     |      1 |      0 |       0 |        1 |
| tests/test_logical_xor.py                                 | test_logical_xor                                                      |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                         | test_lt_                                                              |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                         | test_lt_scalar_                                                       |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                         | test_lt__value_ranges                                                 |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                         | test_lt_scalar__value_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter_backward.py                     | test_accuracy_masked_scatter_backward                                 |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter_backward.py                     | test_accuracy_masked_scatter_backward_persistent                      |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                    | test_matrix_H                                                         |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                    | test_matrix_H_strided_input                                           |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                    | test_matrix_H_write_through                                           |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                    | test_matrix_H_0d_scalar                                               |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                    | test_matrix_H_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                    | test_matrix_H_special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                    | test_matrix_H_rejects_non_matrix                                      |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py            | test_accuracy_max_pool3d_with_indices_backward                        |      1 |      0 |       0 |        1 |
| tests/test_mixed_dtypes_linear.py                         | test_mixed_dtypes_linear                                              |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_moe_load_balance_loss_matches_reference                          |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_bitset_histogram_path                                            |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_repeated_logits_ties_resolve_to_lowest_index                     |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_tle_path_with_irregular_large_shape                              |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_noncontiguous_logits_and_mask                                    |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_all_masked_tokens_return_zero                                    |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_default_top_k_is_two                                             |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_moe_load_balance_loss_validation                                 |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                   | test_multiply_                                                        |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                   | test_multiply_tensor_scalar_                                          |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                   | test_multiply__spec_float                                             |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                   | test_multiply__spec_int                                               |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                   | test_multiply__spec_broadcast                                         |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                   | test_multiply_tensor_scalar__spec                                     |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                      | test_nansum                                                           |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                      | test_nansum_dim                                                       |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                      | test_nansum_dim_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                      | test_nansum_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                      | test_nansum_edge                                                      |      1 |      0 |       0 |        1 |
| tests/test_ne.py                                          | test_ne                                                               |      1 |      0 |       0 |        1 |
| tests/test_ne.py                                          | test_ne_scalar                                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_3d                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_2d                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_sum_s                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_cache_invalidation                     |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_ragged_idx                             |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_backward_3d                            |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_backward_zero_length                   |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_backward_ragged_idx                    |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_backward_needs_input_grad              |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_basic                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_batch_sizes                              |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_with_lengths                             |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_minmax_seqlen                            |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_ragged_idx                               |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_int32_offsets                            |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward.py                          | test_nll_loss2d_forward                                               |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                        | test_norm                                                             |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                        | test_norm_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                        | test_norm_scalaropt_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_accuracy_not_equal                                               |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_accuracy_not_equal_scalar                                        |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_float                                             |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_int                                               |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_bool                                              |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_broadcast                                         |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_strided_tensor_and_scalar                              |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_identical                                         |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_scalar_spec_float                                      |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_scalar_spec_int                                        |      1 |      0 |       0 |        1 |
| tests/test_operator_discovery.py                          | test_benchmark_op_name_keeps_leading_underscore                       |      1 |      0 |       0 |        1 |
| tests/test_operator_discovery.py                          | test_operator_name_selects_tests                                      |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle.py                               | test_pixel_shuffle                                                    |      1 |      0 |       0 |        1 |
| tests/test_polar.py                                       | test_polar                                                            |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                        | test_prod                                                             |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                        | test_prod_dim_int                                                     |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                        | test_prod_dim_multi_tile                                              |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                            | test_random_backward_                                                 |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                            | test_random_backward_ignores_upstream                                 |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                            | test_random_backward_results_are_independent                          |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                            | test_random_backward_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                            | test_random_backward_rejects_leaf                                     |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                            | test_random_backward_rejects_leaf_view                                |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                            | test_random_backward_overloads                                        |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                            | test_random_backward_multiple_inputs                                  |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                            | test_random_backward_uses_triton_kernel                               |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                            | test_random_backward_real_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                            | test_random_backward_graph_reuse                                      |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                            | test_reflection_pad2d                                                 |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                            | test_reflection_pad2d_list_padding                                    |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                            | test_reflection_pad2d_empty_padding                                   |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                            | test_reflection_pad2d_3d_input                                        |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                            | test_reflection_pad2d_out                                             |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                            | test_reflection_pad2d_out_3d_input                                    |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                            | test_reflection_pad2d_out_empty_padding                               |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                         | test_remainder_nonfinite_contract                                     |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                         | test_remainder_integer_controls                                       |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                         | test_remainder_empty_contract                                         |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                | test_accuracy_reshape_copy                                            |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                | test_accuracy_reshape_copy_noncontiguous_input                        |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                | test_accuracy_reshape_copy_broadcast_input                            |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                | test_accuracy_reshape_copy_storage_offset                             |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                | test_accuracy_reshape_copy_independent_storage                        |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                | test_accuracy_reshape_copy_zero_dim                                   |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                | test_accuracy_reshape_copy_size_mismatch                              |      1 |      0 |       0 |        1 |
| tests/test_round.py                                       | test_round                                                            |      1 |      0 |       0 |        1 |
| tests/test_round.py                                       | test_round_                                                           |      1 |      0 |       0 |        1 |
| tests/test_round.py                                       | test_round_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_round.py                                       | test_round_low_precision                                              |      1 |      0 |       0 |        1 |
| tests/test_round.py                                       | test_round__low_precision                                             |      1 |      0 |       0 |        1 |
| tests/test_round.py                                       | test_round_out_low_precision                                          |      1 |      0 |       0 |        1 |
| tests/test_round.py                                       | test_round_decimals                                                   |      1 |      0 |       0 |        1 |
| tests/test_round.py                                       | test_round_half_to_even                                               |      1 |      0 |       0 |        1 |
| tests/test_round.py                                       | test_round_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_round.py                                       | test_round_backward_registered_dispatch                               |      1 |      0 |       0 |        1 |
| tests/test_round.py                                       | test_round_backward_noncontiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                      | test_rshift_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                      | test_rshift_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                      | test_rshift_output_overloads                                          |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                | test_scaled_dot_product_flash_attention                               |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                | test_scaled_dot_product_flash_attention_ascend_dispatch               |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                | test_scaled_dot_product_attention_legacy                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                | test_scaled_dot_product_attention_legacy_backward                     |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                | test_scaled_dot_product_attention_square_qk_even_mn                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                | test_scaled_dot_product_attention_nonsquare_qk                        |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                | test_scaled_dot_product_attention_ascend_d256_gradients               |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                | test_scaled_dot_product_attention_ascend_d256_cached_gradients        |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_import_enumerates_all_cases_without_device_calls                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_ascend_known_fnuz_conversion_is_unsupported                      |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_unrelated_compiler_errors_are_not_skipped                        |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_metax_known_native_rowwise_rejection                             |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_other_native_errors_are_not_skipped                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_resource_and_unknown_errors_propagate                            |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_unselected_tests_do_not_probe                                    |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_c_contiguous_stride_normal                                       |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_c_contiguous_stride_with_zero_size                               |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_f_contiguous_stride_normal                                       |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_f_contiguous_stride_with_zero_size                               |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_ordered_stride_normal                                            |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_ordered_stride_with_zero_size                                    |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_stride_order                                                     |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_shape_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_shape1                                              |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_shape2                                              |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_stride_empty                                        |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_stride1                                             |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_the_same_stride2                                             |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_c_contiguous_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_all_c_contiguous1                                                |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_heuristics_for_tile_size                                         |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_heuristics_for_num_warps                                         |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_transposed_is_not_viewable                        |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_keeps_transposed_layout                           |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_unit_dims_any_stride                              |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_scalar_and_empty                                  |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                 | test_compute_stride_matches_torch_view                                |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                | test_vjp                                                              |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                | test_registered_forward_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                | test_pointwise_autograd                                               |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                | test_prepared_fresh_gradients                                         |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                | test_prepared_saved_tensor_hook_layout                                |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                | test_sin_supplied_gradient                                            |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                | test_prepared_rejects_incompatible_gradient_metadata                  |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                | test_native_low_precision_cos_rounding                                |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                | test_recursive_higher_derivatives_match_native                        |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                                | test_mixed_layout_rounding                                            |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d_backward.py                | test_slow_conv_dilated2d_backward                                     |      0 |      1 |       0 |        1 |
| TOTAL                                                     |                                                                       |    544 |      1 |     114 |      659 |
|                       filepath                       |                                 function                                 | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_softmax.py                                | test_softmax_wide_inner_row                                              |      1 |       0 |        1 |
| tests/test_softmax.py                                | test_softmax                                                             |      1 |       0 |        1 |
| tests/test_softmax.py                                | test_softmax_out                                                         |      1 |       0 |        1 |
| tests/test_softmax.py                                | test_softmax_backward_out                                                |      1 |       0 |        1 |
| tests/test_softmax.py                                | test_softmax_backward                                                    |      1 |       0 |        1 |
| tests/test_softmax.py                                | test_softmax_backward_split_reduction                                    |      1 |       0 |        1 |
| tests/test_softmax.py                                | test_softmax_backward_dim_and_empty                                      |      1 |       0 |        1 |
| tests/test_softmax.py                                | test_softmax_backward_consumes_forward_output                            |      1 |       0 |        1 |
| tests/test_softmax.py                                | test_softmax_backward_kernel_attribution                                 |      1 |       0 |        1 |
| tests/test_softmax.py                                | test_softmax_backward_out_and_strided_grad                               |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                      | test_sparse_bsr_tensor_explicit_size                                     |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                      | test_sparse_bsr_tensor_infer_size                                        |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                      | test_sparse_bsr_tensor_blocksize                                         |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                      | test_sparse_bsr_tensor_rejects_wrong_layout                              |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm                                                           |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce                                                    |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_dense_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_rejects_dense_sparse                                      |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_rejects_shape_mismatch                                    |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce_rejects_non_csr                                    |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce_rejects_unknown_reduce                             |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_dispatch_reaches_gems_impl                                          |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_cpu_inputs_fall_back_without_recursing                              |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_requires_grad_rejected                                              |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_reduce_against_aten_cpu                                             |      1 |       0 |        1 |
| tests/test_special_expit.py                          | test_special_expit                                                       |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_tensor_tensor_broadcast               |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_fast_degrees                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_special_x                             |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_promotion_and_nonfinite_degree        |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_large_degree_fast_exit_and_recurrence |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_is_not_differentiable                 |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_n_scalar                              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_x_scalar                              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_scalar_noncontiguous_layouts          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_out                                   |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_out_resize_and_noncontiguous          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_n_scalar_out                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_x_scalar_out                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_rejects_unsupported_compute_dtype     |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i1.py             | test_special_modified_bessel_i1                                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i1.py             | test_special_modified_bessel_i1_out                                      |      1 |       0 |        1 |
| tests/test_special_spherical_bessel_j0.py            | test_special_spherical_bessel_j0                                         |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt                                                                |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_                                                               |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_backward                                                       |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_backward_layout                                                |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_backward_special_values                                        |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_backward_saved_result_version                                  |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_backward_cpu_during_dispatch                                   |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std                                                                 |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes                                                            |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_negative_dims                                              |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_scalar_and_empty                                           |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_storage_offset_preserved                                   |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_shares_storage                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_autograd                                                   |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_invalid_axes                                               |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_dispatch_reaches_gems_impl                                 |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_backward                                                       |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_backward_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_backward_repeated_indices                                      |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_backward_negative_indices                                      |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_backward_needs_input_grad                                      |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_torch_dispatch_and_cpu_isolation                               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward                              |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_optional_grads               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_noncontiguous                |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_empty                        |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_special_values               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_is_differentiable            |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_invalid_shape                |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_all_grads_none_short_circuit |      1 |       0 |        1 |
| tests/test_topk_backward.py                          | test_topk_backward                                                       |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss                                                 |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_p1_eps                                          |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_extremal_p                                      |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_empty_feature_dim                               |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py           | test_accuracy_underscore_sobol_engine_draw                               |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py           | test_accuracy_underscore_sobol_engine_draw_with_offset                   |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py           | test_accuracy_underscore_sobol_engine_draw_edge_cases                    |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py           | test_accuracy_underscore_sobol_engine_draw_large                         |      1 |       0 |        1 |
| tests/test_unique_consecutive.py                     | test_accuracy_unique_consecutive                                         |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py           | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py           | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py           | test_masked_broadcast                                                    |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py           | test_index_autograd                                                      |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py           | test_negative_indices_forward_parity                                     |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py           | test_masked_index_does_not_save_input_values                             |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa_backward.py        | test_upsample_bilinear2d_aa_backward                                     |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d.py               | test_accuracy__upsample_nearest_exact1d                                  |      1 |       0 |        1 |
| tests/test_var_mean.py                               | test_var_mean                                                            |      1 |       0 |        1 |
| tests/test_vstack.py                                 | test_accuracy_vstack                                                     |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zeros                                                               |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_inplace_boundaries_exact                                       |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_overwrites_special_values_exact                                |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_noncontiguous_storage_exact                                    |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_repeated_calls_exact                                           |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zeros_factory_poisoned_allocation_exact                             |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_launch_core_dim_limit                                          |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_real_large_input_exact                                         |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_capped_grid_covers_all_tiles_exact                             |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zeros_factory_capped_grid_exact                                     |      1 |       0 |        1 |
| tests/test_softmax.py                                | test_softmax_backward_half_to_float                                      |      0 |       1 |        1 |
| tests/test_special_bessel_y0.py                      | test_special_bessel_y0                                                   |      0 |       1 |        1 |
| tests/test_special_bessel_y0.py                      | test_special_bessel_y0_small_int                                         |      0 |       1 |        1 |
| tests/test_special_bessel_y0.py                      | test_special_bessel_y0_rejects_fp8                                       |      0 |       1 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_scalar_float64_precision              |      0 |       1 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_broadcast_and_promotion                         |      0 |       1 |        1 |
| tests/test_zeros.py                                  | test_zero_launch_grid_capped_at_program_limit                            |      0 |       1 |        1 |
| tests/test_zeros.py                                  | test_zero_capped_grid_covers_all_tiles                                   |      0 |       1 |        1 |
| TOTAL                                                |                                                                          |    104 |       8 |      112 |
