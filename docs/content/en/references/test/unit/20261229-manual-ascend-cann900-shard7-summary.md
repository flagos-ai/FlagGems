|                             filepath                              |                                 function                                 | passed | failed | skipped | SUBTOTAL |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_row_mask_hint.py                              | tests/ppu/test_gemm_row_mask_hint.py                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_cli_requires_config_and_variant                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_cli_rejects_unsafe_variant                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_cli_rejects_negative_progress_interval                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_status_and_disabled_progress_have_explicit_output_contract          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_rejects_same_platform_with_different_architectures         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_exports_platform_identity_and_retained_architecture        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_routed_training_separates_model_dtype_groups                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_routed_training_excludes_unsupported_rows                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_routed_training_does_not_export_empty_or_failed_collection          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_collection_rows_are_flattened_to_streaming_training_jsonl           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_mul_collection_rows_reuse_derived_variant_inputs                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_collection_failure_uses_workload_not_model_input_dimensions         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_collection_failure_reports_missing_workload_dimensions              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_generic_config_timing_serialization_uses_triton_quantile_order      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_generic_config_progress_interval_handles_environment_values         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_worker_log_forwarding_buffers_partial_lines                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_worker_environment_contains_device_and_database_overrides           |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_addmv_kl3.py                                 | test_addmv_empty_backward_nonfinite                                      |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                       | test_scaled_mm_v2                                                        |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                       | test_scaled_mm_v2_bias                                                   |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                       | test_scaled_mm_v2_vs_torch                                               |      0 |      0 |       1 |        1 |
| tests/test_acos.py                                                | test_acos_backward_fused_kernel_count                                    |      0 |      0 |       1 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_fused_kernel_count                                   |      0 |      0 |       1 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_fp64_cancellation                                    |      0 |      0 |       1 |        1 |
| tests/test_all.py                                                 | test_all_dim_keeps_nvidia_dense_provider                                 |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                               | test_angle_backward_complex                                              |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                               | test_angle_backward_zero_and_axes                                        |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                               | test_angle_backward_single_kernel                                        |      0 |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_float8_byte_path                           |      0 |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_float8_byte_path                       |      0 |      0 |       1 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_large_contiguous                                     |      0 |      0 |       1 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_broadcast_reduction                                  |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_fp64                                  |      0 |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                                    | test_bf16_stable_rows                                                    |      0 |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                                    | test_torch_sort_stable_dispatches_bf16_rows                              |      0 |      0 |       1 |        1 |
| tests/test_bitwise_and_tensor.py                                  | test_bitwise_and_tensor_                                                 |      0 |      0 |       1 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short_strided                                                  |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_registered_reduction                                        |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_cast_before_reduce                                |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex128_reduction_low_precision_rounding                         |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_mean_integer_dtype_guard                                    |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_scalar_and_empty                                  |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_multiple_dims                                     |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_sum_public_out_flags_and_stride                             |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_sum_strided_view_input_and_out                              |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_sum_out_resize_and_input_alias                              |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_sum_empty_zero_stride_out                                   |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_real_input_complex_sum_out_infers_dtype                             |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_multiple_partial_stages                           |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_nonfinite_device_contract                         |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_metax_complex64_global_product                                      |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                                   | test_complex_reduction_legal_graph_replay                                |      0 |      0 |       1 |        1 |
| tests/test_convolution_double_backward_fast.py                    | test_convolution_double_backward_fast_path                               |      0 |      0 |       1 |        1 |
| tests/test_convolution_double_backward_fast.py                    | test_convolution_double_backward_fast_path_presence                      |      0 |      0 |       1 |        1 |
| tests/test_convolution_double_backward_fast.py                    | test_convolution_double_backward_negative_padding                        |      0 |      0 |       1 |        1 |
| tests/test_cumsum_.py                                             | test_enflame_cumsum_integer_promotion                                    |      0 |      0 |       1 |        1 |
| tests/test_cumsum_.py                                             | test_enflame_cumsum_word_carry_and_modular_overflow                      |      0 |      0 |       1 |        1 |
| tests/test_cumsum_.py                                             | test_enflame_cumsum_out_strided_copy_contract                            |      0 |      0 |       1 |        1 |
| tests/test_cumsum_.py                                             | test_gcu300_cumsum_int64_strided_output_layouts                          |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_flat                                         |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_shapes                                       |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_non_contiguous                               |      0 |      0 |       1 |        1 |
| tests/test_heaviside_.py                                          | test_heaviside__unsupported_dtype                                        |      0 |      0 |       1 |        1 |
| tests/test_index_select.py                                        | test_evas_index_select_long_row_grid                                     |      0 |      0 |       1 |        1 |
| tests/test_kernel_utils.py                                        | test_prepared_launch_reuses_code_on_current_stream                       |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator     |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_enabled_flagtree_policy_propagates_contract_failures                |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_cost_model_failures_fuse_only_auto                                  |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_auto_source_failure_warns_once_retries_and_recovers                 |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_cost_model_singleton_does_not_load_or_swallow_legacy_failure        |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_flagtree_proposer_cache_tracks_resolved_model_version               |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_strict_prune_auto_missing_model_retries_legacy_space                |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_hopper_mm_config_compiles_without_runtime_registration              |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_mul_config_compiles_and_binds_runtime_kernels                       |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_libcache_concurrent_write_on_signal                                 |      0 |      0 |       1 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_complex                                       |      0 |      0 |       1 |        1 |
| tests/test_linalg_norm.py                                         | test_matrix_2d                                                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_norm.py                                         | test_matrix_batch                                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_norm.py                                         | test_keepdim_dtype                                                       |      0 |      0 |       1 |        1 |
| tests/test_log2.py                                                | test_log2_complex                                                        |      0 |      0 |       1 |        1 |
| tests/test_log2.py                                                | test_log2__complex                                                       |      0 |      0 |       1 |        1 |
| tests/test_lt_.py                                                 | test_lt__float8                                                          |      0 |      0 |       1 |        1 |
| tests/test_lt_.py                                                 | test_lt_scalar__float8                                                   |      0 |      0 |       1 |        1 |
| tests/test_lt_.py                                                 | test_lt_float8_out_of_place_reference                                    |      0 |      0 |       1 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_conjugate_state                                            |      0 |      0 |       1 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_registered_dispatch_preserves_lazy_conj_and_backward       |      0 |      0 |       1 |        1 |
| tests/test_multiply_.py                                           | test_multiply__low_precision_fp8                                         |      0 |      0 |       1 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_nondefault_stream                                                   |      0 |      0 |       1 |        1 |
| tests/test_norm_backward.py                                       | test_nondefault_stream                                                   |      0 |      0 |       1 |        1 |
| tests/test_pixel_shuffle_backward.py                              | test_nondefault_stream                                                   |      0 |      0 |       1 |        1 |
| tests/test_polar_backward.py                                      | test_nondefault_stream                                                   |      0 |      0 |       1 |        1 |
| tests/test_polar_backward.py                                      | test_polar_rejects_mixed_inputs                                          |      0 |      0 |       1 |        1 |
| tests/test_repeat.py                                              | test_repeat_backward_single_kernel                                       |      0 |      0 |       1 |        1 |
| tests/test_repeat.py                                              | test_kunlun_repeat_backward_launch_entry                                 |      0 |      0 |       1 |        1 |
| tests/test_repeat.py                                              | test_thead_scalar_repeat_integer_count                                   |      0 |      0 |       1 |        1 |
| tests/test_repeat.py                                              | test_iluvatar_repeat_high_rank                                           |      0 |      0 |       1 |        1 |
| tests/test_rsqrt.py                                               | test_rsqrt_backward_single_kernel                                        |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math.py                   | test_flaggems_sdpa_math_dispatch_gqa                                     |      0 |      0 |       1 |        1 |
| tests/test_sigmoid.py                                             | test_sigmoid_fp64                                                        |      0 |      0 |       1 |        1 |
| tests/test_sigmoid.py                                             | test_sigmoid_backward_fp64                                               |      0 |      0 |       1 |        1 |
| tests/test_sigmoid.py                                             | test_thead_sigmoid_fp32_matches_aten                                     |      0 |      0 |       1 |        1 |
| tests/test_sinc_backward.py                                       | test_backward_input_device_guard                                         |      0 |      0 |       1 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                     | test_reference_is_timed_on_both_sides                                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                     | test_missing_reference_is_an_error                                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                     | test_custom_execution_must_explicitly_support_contract                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                     | test_candidate_timer_cannot_be_omitted                                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                     | test_timer_must_actually_invoke_reference                                |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_transposed_and_expanded                         |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_levels                                          |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_mutation_through_view                           |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_dispatch_stability                              |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_inference_tensor                                |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_scalar_and_empty                                |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_dtype_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos                                                                |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_list_output_size                                |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_edge_cases                                      |      1 |      0 |       0 |        1 |
| tests/test_add_rms_norm.py                                        | test_add_rms_norm                                                        |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv                                                               |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_broadcast_bias                                       |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_single_input                                         |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_backward_empty_dimensions                                     |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all                                                                 |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim                                                             |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dims                                                            |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_reduction_limits                                                |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_scalar_and_tail_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_grid_stride_accuracy                                            |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_stage_one_every_tile_accuracy                                   |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_stage_two_multitile_accuracy                                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_real_core_dim_and_ub_limits                                     |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_noncontiguous_accuracy                                          |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_empty_identity_without_launch                                   |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_floating_truth_accuracy                                         |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim_and_dims_exact_accuracy                                     |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim_nested_loops_accuracy                                       |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim_tail_masks_review                                           |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_operator_contract_all_transposed                                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_operator_contract_all_empty_axes                                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_operator_contract_all_uint8_global                                  |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_operator_contract_all_empty_axes_no_reduce_launch                   |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_global_layout_includes_only_logical_values                      |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                               | test_angle                                                               |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                               | test_angle_backward_real                                                 |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                               | test_angle_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                               | test_angle_backward_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                             | test_arcsinh                                                             |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                             | test_arcsinh_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy                                            |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_default_storage_offset                     |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_resizes                                |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_aliases_input                          |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                  |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_singular                                             |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_backward_real_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_backward_uses_gems_compute                                          |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_bf16_broadcast_rounding                              |      1 |      0 |       0 |        1 |
| tests/test_avg_pool2d.py                                          | test_avg_pool2d                                                          |      1 |      0 |       0 |        1 |
| tests/test_avg_pool2d.py                                          | test_avg_pool2d_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_output_mask                           |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_requires_running_stats                |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_via_autograd                          |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_mixed_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_chunked_mask                          |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_empty_dimension                       |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_no_update_backward.py                       | test_batch_norm_no_update_backward_empty_partial_mask                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                                  | test_bitwise_and_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift_                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__shapes                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__ranges                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__counts                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__broadcast                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__bools                                          |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize                                                           |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_right                                                     |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_int32                                                     |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_boundary_cases                                            |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_noncontiguous_input                                       |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_matching_dtypes                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short                                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short_complex_real_component                                   |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward_saturation                                            |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward_                                                      |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward__leaf_error_preserves_input                           |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu__backward_saturation                                           |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_backward_real_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_backward_uses_gems_compute                                          |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_inplace_saved_version_is_checked                                    |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_cached_numeric_backward_uses_new_gradients                          |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_numeric_backward_cached_launch_uses_forward_stream                  |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_inplace_saved_result_layout                                    |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp                                                               |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp_                                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_ascend_fp64_scalar_clamp_and_grad                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_ascend_fp64_scalar_clamp_inplace_alias                              |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_ascend_fp64_clamp_lone_nan_bound                                    |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_ascend_fp64_tensor_clamp                                            |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp_preserves_wide_values                                         |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp_scalar_checks_finite_overflow                                 |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_ascend_clamp_max_inplace_checks_finite_overflow                     |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_noncontiguous_grad                                   |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_noncontiguous_input                                  |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_memory_format                                        |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_dtype_mismatched_grad                                |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_backward_accumulates_into_grad                       |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_is_an_identity_pass_through                          |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                              | test_conv1d                                                              |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                              | test_conv1d_padding                                                      |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                              | test_conv1d_dilation                                                     |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose1d.py                                    | test_conv_transpose1d                                                    |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose1d.py                                    | test_conv_transpose1d_bias                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose1d.py                                    | test_conv_transpose1d_groups                                             |      1 |      0 |       0 |        1 |
| tests/test_corrcoef.py                                            | test_corrcoef                                                            |      1 |      0 |       0 |        1 |
| tests/test_corrcoef.py                                            | test_corrcoef_1d                                                         |      1 |      0 |       0 |        1 |
| tests/test_corrcoef.py                                            | test_corrcoef_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_cross_entropy_loss.py                                  | test_cross_entropy_loss_indices                                          |      1 |      0 |       0 |        1 |
| tests/test_cross_entropy_loss.py                                  | test_cross_entropy_loss_probabilities                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward_empty_batch                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward_reaches_autograd               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward_through_dispatcher             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward_wide_channels                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose_backward.py                | test_cudnn_convolution_transpose_backward_honours_allow_tf32             |      1 |      0 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_cumsum_                                                             |      1 |      0 |       0 |        1 |
| tests/test_dgeglu.py                                              | test_dgeglu                                                              |      1 |      0 |       0 |        1 |
| tests/test_digmma.py                                              | test_digamma_                                                            |      1 |      0 |       0 |        1 |
| tests/test_dot.py                                                 | test_dot                                                                 |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_portable_abi                             |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_preserves_nibble_bytes_and_segment_order |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_noncontiguous_inputs                     |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_zero_out_features                        |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_rejects_invalid_contract                 |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                          | test_dyn_quant_pack_4bit_weight_rejects_device_mismatch                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward_use_gems_entry                            |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward_general_p_and_duplicates                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward_renorm_bridge                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward_fused_threshold_and_noncontiguous         |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                           | test_embedding_renorm_backward_autograd_bridge_threshold                 |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential                                                         |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential_moments                                                 |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential_far_left_tail                                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_mask_semantics  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_noncontiguous   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_empty           |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift                                                       |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift_int_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                                | test_flip_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                                | test_flip_backward_empty_or_singleton                                    |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                                | test_flip                                                                |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                                | test_flip_with_non_dense_input                                           |      1 |      0 |       0 |        1 |
| tests/test_fmod_scalar_.py                                        | test_fmod_scalar_inplace_int16                                           |      1 |      0 |       0 |        1 |
| tests/test_fmod_scalar_.py                                        | test_fmod_scalar_inplace_ascend                                          |      1 |      0 |       0 |        1 |
| tests/test_fmod_scalar_.py                                        | test_fmod_scalar_inplace_byte_ascend                                     |      1 |      0 |       0 |        1 |
| tests/test_frac_.py                                               | test_frac_                                                               |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range.py                      | test_functional_sym_constrain_range                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_forward_autograd_bridge                      |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_rejects_invalid_inputs                       |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_mask_semantics                               |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_ge                                                                  |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_ge_native_nondifferentiability                                      |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_ge_scalar                                                           |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_comparisons_preserve_wide_values                                    |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_ascend_fp64_tensor_comparisons_special_values                       |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_comparison_common_dtype_differs_from_arithmetic_opmath              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d                                                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_oh_ne_iw                                            |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_nearest_half_integer                                |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_dim_one_reflection                                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_ascend_dtypes                                       |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_strided_grid                                        |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_panel_boundary                                      |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_wide_tiles                                          |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt                                                                  |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_native_nondifferentiability                                      |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_scalar_rounding_no_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_wrapped_integer_scalar                                           |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_scalar                                                           |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish_                                                          |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish                                                           |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_heaviside_.py                                          | test_heaviside_                                                          |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                              | test_accuracy_hstack                                                     |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                              | test_exception_hstack                                                    |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                                | test_iand                                                                |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                                | test_iand_scalar_int                                                     |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                                | test_iand_scalar_bool                                                    |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col                                                              |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_dynamic                                               |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_invalid_geometry                                      |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_defaults                                              |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_payloads                                              |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_gradient                                              |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                              | test_im2col_ascend_negative_views                                        |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                        | test_index_select                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                        | test_index_select_non_contiguous_index                                   |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                        | test_index_select_empty_index_and_empty_input                            |      1 |      0 |       0 |        1 |
| tests/test_ior_scalar.py                                          | test_ior_scalar                                                          |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                                | test_accuracy_isin                                                       |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                                | test_accuracy_isin_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                                | test_accuracy_isin_tensor_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_copy_logical_layout                                                 |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_copy_dtype_and_invalid_reshape                                      |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_prepared_launch_uses_public_api_and_fresh_arguments                 |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_shared_index_modes                                                  |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_shared_index_clamps_before_negative_wrap                            |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_saved_tensor_packing_keeps_tensor_identity                          |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                        | test_shared_index_accepts_boolean_and_integer_masks                      |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu                                                          |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu_                                                         |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_uses_process_local_lock                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_replaces_inherited_lock                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_fork_child_first_calls_share_one_lock                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtune_environment_controls_operator_selection                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuning_mode_environment_matrix                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuning_mode_defers_missing_package_handling_to_policy               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtune_public_operator_selection                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtune_registered_include_group                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_legacy_fallback_honors_operator_include                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_expanded_request_does_not_probe_platform_package                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_operator_rejects_invalid_cost_model_setting                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_disabled_flagtune_does_not_probe_platform_package                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_tuning_mode_prefers_cost_model_when_both_enabled            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuning_mode_rejects_non_binary_environment_values                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_libtuner_switches_default_expanded_and_cost_model           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libtuner_apply_defers_model_availability_to_policy                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_official_triton_libtuner_uses_unadapted_routes                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_decorator_cascade                                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_pass_kernel_arg_via_kw                                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_kernel_arg_apply_default                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_threadsafety                                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_descriptor_cache_key_uses_resolved_type                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_descriptor_cache_key_without_descriptor_module                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_model_bundle_missing_error_supports_older_flagtree                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_without_vendor_hook                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_with_hygon_backend                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_normalizes_descriptor_arguments                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_run_normalizes_keyword_descriptors                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_orders_specialization_then_dns_then_constexpr          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_buckets_integers_by_triton_width                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_launch_options_key_selects_compile_options                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_run_separates_compile_options                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_hash_generation                                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_hash_changes_when_dependency_modified                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_official_triton_treats_model_annotation_as_unadapted                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_operator_fuse_invalidates_existing_dispatch_caches                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_legacy_fallback_prunes_and_restores_tuner_state                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtree_policy_is_bypassed_when_cost_model_is_disabled             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_strict_prune_rejects_illegal_launches                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_bench_treats_backend_compile_error_as_non_candidate                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_bench_still_raises_backend_compile_error_when_strict                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_strict_prune_cost_model_policy                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_cost_model_retries_pruned_expanded_space                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_success_count_tracks_finite_uncached_benchmarks           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_ordinary_libtuner_keeps_legacy_benchmark_arguments                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_cost_model_protocol_stays_explicit                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_replay_fallback_reuses_event_config_cache_namespace                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_config_cache_namespace_separates_replay_protocols                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_config_cache_namespace_separates_tuning_modes               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_config_reuses_kernel_context_and_bypasses_caches          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_run_holds_tensor_arguments_weakly                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_config_rejects_released_tensor_context                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libcache_vllm_signal_scenario                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuner_releases_input_after_failure                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_partial_grad                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_noncontiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_large_reduction                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_reused_graph_unaligned_gradient               |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor_ex.py                                | test_linalg_ldl_factor_ex                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward_lu_only                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward_b_only                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward_noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward_forward_unchanged                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward_flags                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_vector_1d                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_vector_nd                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_matrix_2d_svd                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_bad_dim_length_rejected                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_ord_without_dim_requires_1d_2d                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_unsupported_matrix_ord_rejected                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_fro_on_1d_rejected                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_vecdot.py                                       | test_linalg_vecdot                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_vecdot.py                                       | test_linalg_vecdot_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                                | test_log2                                                                |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_value_ranges                                                   |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_                                                               |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                                | test_log2__value_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_forward_requires_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_backward_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_backward_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_backward_permuted_3d                                           |      1 |      0 |       0 |        1 |
| tests/test_logical_xor.py                                         | test_logical_xor                                                         |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                                 | test_lt_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                                 | test_lt_scalar_                                                          |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                                 | test_lt__value_ranges                                                    |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                                 | test_lt_scalar__value_ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter_backward.py                             | test_accuracy_masked_scatter_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter_backward.py                             | test_accuracy_masked_scatter_backward_persistent                         |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H                                                            |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_strided_input                                              |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_write_through                                              |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_0d_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_rejects_non_matrix                                         |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py                    | test_accuracy_max_pool3d_with_indices_backward                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py                    | test_accuracy_max_pool3d_with_indices_backward_channels_last_3d          |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py                    | test_accuracy_max_pool3d_with_indices_backward_ascend_dispatch           |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py                    | test_accuracy_max_pool3d_with_indices_backward_ascend_autograd           |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py                    | test_accuracy_max_pool3d_with_indices_backward_ascend_tails              |      1 |      0 |       0 |        1 |
| tests/test_mixed_dtypes_linear.py                                 | test_mixed_dtypes_linear                                                 |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_moe_load_balance_loss_matches_reference                             |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_bitset_histogram_path                                               |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_repeated_logits_ties_resolve_to_lowest_index                        |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_tle_path_with_irregular_large_shape                                 |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_noncontiguous_logits_and_mask                                       |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_all_masked_tokens_return_zero                                       |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_default_top_k_is_two                                                |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_moe_load_balance_loss_validation                                    |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply_                                                           |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply_tensor_scalar_                                             |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply__spec_float                                                |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply__spec_int                                                  |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply__spec_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply_tensor_scalar__spec                                        |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                              | test_nansum                                                              |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                              | test_nansum_dim                                                          |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                              | test_nansum_dim_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                              | test_nansum_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                              | test_nansum_edge                                                         |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                                 | test_ne_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                                 | test_ne__low_precision                                                   |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                                 | test_ne_scalar_                                                          |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                                 | test_ne_scalar__low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_nested_select_backward.py                              | test_nested_select_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_nested_select_backward.py                              | test_nested_select_backward_1d_components                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_2d                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_1d                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_lengths                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_min_seqlen                             |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_nll_saved_weight_version_check                                      |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_nll_loss2d_forward_preserves_weight_version_check                   |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_nll_loss2d_forward_zero_weight_mean_nan_contract                    |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_nll_loss2d_forward_all_ignored_index_contract                       |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_out_of_range_target_rejected_in_isolated_process                    |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_undefined_loss_gradient_and_contiguous_copy_fastpath                |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_byte_target                                                         |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                       | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                       | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                       | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                       | test_optional_and_fractional_norm                                        |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                       | test_inference_and_training_share_forward_reduction                      |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                          | test_accuracy_not_equal_                                                 |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                          | test_accuracy_not_equal__low_precision                                   |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                          | test_accuracy_not_equal_scalar_                                          |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                          | test_accuracy_not_equal_scalar__low_precision                            |      1 |      0 |       0 |        1 |
| tests/test_or_scalar.py                                           | test_or_scalar                                                           |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                        | test_pad_sequence_correctness                                            |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                        | test_pad_sequence_padding_value                                          |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                        | test_pad_sequence_empty_error                                            |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                        | test_pad_sequence_high_rank_boundary                                     |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                        | test_pad_sequence_large_batch_correctness                                |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                        | test_pad_sequence_invalid_shape                                          |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                        | test_pad_sequence_scalar_error                                           |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                        | test_pad_sequence_noncontiguous_boundary                                 |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                        | test_pad_sequence_mixed_device_error                                     |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                        | test_pad_sequence_mixed_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                        | test_pad_sequence_zero_output                                            |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                              | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                              | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                              | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                              | test_invalid_pixel_shuffle_parameters                                    |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                              | test_pixel_shuffle_factors_and_leading_strides                           |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                              | test_pixel_shuffle_input_mutation                                        |      1 |      0 |       0 |        1 |
| tests/test_polar_backward.py                                      | test_inference_bypasses_polar_function                                   |      1 |      0 |       0 |        1 |
| tests/test_polar_backward.py                                      | test_polar_rejects_unsupported_dtype_before_launch                       |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                                | test_public_log_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                                | test_public_extrema_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                                | test_public_logsumexp_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                                | test_public_logsumexp_backward_scalar                                    |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                                | test_public_logcumsumexp_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                                | test_public_max_unpool_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                                | test_public_lu_unpack_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                                | test_public_logsumexp_backward_scalar_nonfinite                          |      1 |      0 |       0 |        1 |
| tests/test_range.py                                               | test_range                                                               |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                           | test_reflection_pad2d_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                           | test_reflection_pad2d_backward_3d                                        |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                           | test_reflection_pad2d_backward_ascend_edge                               |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                           | test_reflection_pad2d_backward_ascend_dynamic                            |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                           | test_reflection_pad2d_backward_ascend_large_grid                         |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                           | test_reflection_pad2d_backward_ascend_invalid_padding                    |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                           | test_reflection_pad2d_backward_ascend_cancellation                       |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                              | test_repeat                                                              |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                              | test_scalar_repeat_has_fresh_storage                                     |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                              | test_repeat_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                              | test_repeat_backward_leading_dims_round_between_sums                     |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                              | test_repeat_backward_zero_repeat                                         |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                              | test_repeat_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                              | test_repeat_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                              | test_scalar_repeat_retains_backward_and_fresh_storage                    |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                              | test_resize                                                              |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                              | test_resize_                                                             |      1 |      0 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                 | test_rms_norm_w8a16_int8                                                 |      1 |      0 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                 | test_rms_norm_w8a16_int8_ragged_shapes                                   |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_csc                                                |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_bsc                                                |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_batched                                            |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_wrong_layout                                       |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_out                                                |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_out_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_out_resize                                         |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_out_dtype_mismatch_raises                          |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_large_and_ragged                                   |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_out_slice_no_clobber                               |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_log_and_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                               | test_rsqrt                                                               |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                               | test_rsqrt_                                                              |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                               | test_rsqrt_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                               | test_rsqrt_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                               | test_rsqrt_backward_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                   | test_scaled_dot_product_attention_math                                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                   | test_scaled_dot_product_attention_math_gqa                               |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                   | test_scaled_dot_product_attention_math_positional_dropout_mask_gqa       |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                   | test_scaled_dot_product_attention_math_broadcast_heads                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                   | test_scaled_dot_product_attention_math_legacy_positional_scale           |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                   | test_scaled_dot_product_attention_math_empty_heads                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                   | test_scaled_dot_product_attention_math_empty_heads_invalid_broadcast     |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                   | test_scaled_dot_product_attention_math_empty_grid                        |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                   | test_scaled_dot_product_attention_math_invalid_gqa                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_softmax.py                                      | test_scaled_softmax_forward                                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_softmax.py                                      | test_scaled_softmax_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_lengths                                              |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_offsets                                              |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_backward_lengths                                     |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_lengths_out                                          |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_offsets_out                                          |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_backward_lengths_out                                 |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_backward_offsets_out                                 |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_backward_offsets                                     |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_indices_unsupported                                  |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                                             | test_sigmoid                                                             |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                                             | test_sigmoid_                                                            |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                                             | test_sigmoid_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_sinc_backward.py                                       | test_vjp                                                                 |      1 |      0 |       0 |        1 |
| tests/test_sinc_backward.py                                       | test_sinc_small_values                                                   |      1 |      0 |       0 |        1 |
| tests/test_sinc_backward.py                                       | test_registered_forward_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_sinc_backward.py                                       | test_pointwise_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_sinc_backward.py                                       | test_sinc_double_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_sinc_backward.py                                       | test_sinc_half_large_input                                               |      1 |      0 |       0 |        1 |
| tests/test_sinc_backward.py                                       | test_mixed_layout_rounding                                               |      1 |      0 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_operator_contract_cumsum_inplace_dtype_and_strided_alias            |      0 |      1 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_operator_contract_cumsum_boolean_shortcuts                          |      0 |      1 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_ascend_cumsum_narrow_strided_offset                                 |      0 |      1 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_cumsum_inplace_strided_double_preserves_low_bits                    |      0 |      1 |       0 |        1 |
| tests/test_cumsum_.py                                             | test_ascend_cumsum_double_registered_variants                            |      0 |      1 |       0 |        1 |
| tests/test_equal.py                                               | test_equal                                                               |      0 |      1 |       0 |        1 |
| tests/test_equal.py                                               | test_equal_integer_precision                                             |      0 |      1 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                        | test_log_sigmoid_forward_backward                                        |      0 |      1 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                        | test_log_sigmoid_forward_backward_noncontiguous                          |      0 |      1 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                        | test_log_sigmoid_forward_backward_special_values                         |      0 |      1 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                        | test_log_sigmoid_forward_backward_outputs                                |      0 |      1 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                        | test_log_sigmoid_forward_backward_reused_graph_unaligned_gradient        |      0 |      1 |       0 |        1 |
| TOTAL                                                             |                                                                          |    483 |     12 |     103 |      598 |
|                     filepath                     |                                function                                | passed | skipped | SUBTOTAL |
| ------------------------------------------------ | ---------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_softmax.py                            | test_softmax_wide_inner_row                                            |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax                                                           |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_out                                                       |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_backward_out                                              |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_backward                                                  |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_backward_split_reduction                                  |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_backward_dim_and_empty                                    |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_backward_consumes_forward_output                          |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_backward_kernel_attribution                               |      1 |       0 |        1 |
| tests/test_softmax.py                            | test_softmax_backward_out_and_strided_grad                             |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                  | test_sparse_bsr_tensor_explicit_size                                   |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                  | test_sparse_bsr_tensor_infer_size                                      |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                  | test_sparse_bsr_tensor_blocksize                                       |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                  | test_sparse_bsr_tensor_rejects_wrong_layout                            |      1 |       0 |        1 |
| tests/test_sparse_mm.py                          | test_sparse_mm                                                         |      1 |       0 |        1 |
| tests/test_sparse_mm.py                          | test_sparse_mm_reduce                                                  |      1 |       0 |        1 |
| tests/test_sparse_mm.py                          | test_sparse_mm_dense_noncontiguous                                     |      1 |       0 |        1 |
| tests/test_sparse_mm.py                          | test_sparse_mm_rejects_dense_sparse                                    |      1 |       0 |        1 |
| tests/test_sparse_mm.py                          | test_sparse_mm_rejects_shape_mismatch                                  |      1 |       0 |        1 |
| tests/test_sparse_mm.py                          | test_sparse_mm_reduce_rejects_non_csr                                  |      1 |       0 |        1 |
| tests/test_sparse_mm.py                          | test_sparse_mm_reduce_rejects_unknown_reduce                           |      1 |       0 |        1 |
| tests/test_sparse_mm.py                          | test_dispatch_reaches_gems_impl                                        |      1 |       0 |        1 |
| tests/test_sparse_mm.py                          | test_cpu_inputs_fall_back_without_recursing                            |      1 |       0 |        1 |
| tests/test_sparse_mm.py                          | test_requires_grad_rejected                                            |      1 |       0 |        1 |
| tests/test_sparse_mm.py                          | test_reduce_against_aten_cpu                                           |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py             | test_special_erfcx_backward                                            |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py             | test_special_erfcx_backward_strides                                    |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py             | test_special_erfcx_backward_edges                                      |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py             | test_special_erfcx_double_backward                                     |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py             | test_special_erfcx_forward_only_override                               |      1 |       0 |        1 |
| tests/test_special_i0e_backward.py               | test_special_i0e_backward                                              |      1 |       0 |        1 |
| tests/test_special_i0e_backward.py               | test_special_i0e_backward_strides                                      |      1 |       0 |        1 |
| tests/test_special_i0e_backward.py               | test_special_i0e_backward_edges                                        |      1 |       0 |        1 |
| tests/test_special_i0e_backward.py               | test_special_i0e_double_backward                                       |      1 |       0 |        1 |
| tests/test_special_i0e_backward.py               | test_special_i0e_forward_only_override                                 |      1 |       0 |        1 |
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
| tests/test_softmax.py                            | test_softmax_backward_half_to_float                                    |      0 |       1 |        1 |
| tests/test_softmax.py                            | test_hopper_single_tail                                                |      0 |       1 |        1 |
| tests/test_softmax.py                            | test_split_grid_limit                                                  |      0 |       1 |        1 |
| tests/test_special_bessel_y0.py                  | test_special_bessel_y0                                                 |      0 |       1 |        1 |
| tests/test_special_bessel_y0.py                  | test_special_bessel_y0_small_int                                       |      0 |       1 |        1 |
| tests/test_special_bessel_y0.py                  | test_special_bessel_y0_rejects_fp8                                     |      0 |       1 |        1 |
| tests/test_special_erfcx_backward.py             | test_special_erfcx_backward_negative_views                             |      0 |       1 |        1 |
| tests/test_special_i0e_backward.py               | test_special_i0e_backward_negative_views                               |      0 |       1 |        1 |
| tests/test_special_i0e_backward.py               | test_special_i0e_backward_fp64                                         |      0 |       1 |        1 |
| tests/test_special_i0e_backward.py               | test_special_i0e_backward_fp64_large_inputs                            |      0 |       1 |        1 |
| tests/test_squeeze.py                            | test_squeeze_keeps_conjugate_bit                                       |      0 |       1 |        1 |
| tests/test_tan_backward.py                       | test_tan_float64_precision                                             |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_fp64_opmath                          |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_unsupported_fp64                     |      0 |       1 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py  | test_upsample_nearest_exact3d_backward_uint8                           |      0 |       1 |        1 |
| tests/test_var_mean.py                           | test_operator_contract_var_mean_strided_fp64                           |      0 |       1 |        1 |
| tests/test_zeros.py                              | test_zero_launch_grid_capped_at_program_limit                          |      0 |       1 |        1 |
| tests/test_zeros.py                              | test_zero_capped_grid_covers_all_tiles                                 |      0 |       1 |        1 |
| TOTAL                                            |                                                                        |    130 |      18 |      148 |
