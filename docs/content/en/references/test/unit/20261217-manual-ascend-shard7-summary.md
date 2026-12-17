|                             filepath                              |                                 function                                  | passed | failed | skipped | SUBTOTAL |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_prune_keywords.py                             | tests/ppu/test_gemm_prune_keywords.py                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_cli_requires_config_and_variant                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_cli_rejects_unsafe_variant                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_cli_rejects_negative_progress_interval                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_status_and_disabled_progress_have_explicit_output_contract           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_rejects_same_platform_with_different_architectures          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_exports_platform_identity_and_retained_architecture         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_routed_training_separates_model_dtype_groups                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_routed_training_excludes_unsupported_rows                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_routed_training_does_not_export_empty_or_failed_collection           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_collection_rows_are_flattened_to_streaming_training_jsonl            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_mul_collection_rows_reuse_derived_variant_inputs                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_collection_failure_uses_workload_not_model_input_dimensions          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_collection_failure_reports_missing_workload_dimensions               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_generic_config_timing_serialization_uses_triton_quantile_order       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_generic_config_progress_interval_handles_environment_values          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_worker_log_forwarding_buffers_partial_lines                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_worker_environment_contains_device_and_database_overrides            |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                       | test_scaled_mm_v2                                                         |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                       | test_scaled_mm_v2_bias                                                    |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                       | test_scaled_mm_v2_vs_torch                                                |      0 |      0 |       1 |        1 |
| tests/test_acos.py                                                | test_acos_backward_fused_kernel_count                                     |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                               | test_angle_backward_complex                                               |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                               | test_angle_backward_zero_and_axes                                         |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                               | test_angle_backward_single_kernel                                         |      0 |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_float8_byte_path                            |      0 |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_float8_byte_path                        |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8                                                             |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8_graph_replay                                                |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8_einsum_graph_full_range                                     |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_channel_int8_bmm_keyword_config                                      |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_channel_int8_bmm_input_contract                                      |      0 |      0 |       1 |        1 |
| tests/test_conj_copy.py                                           | test_conj_copy                                                            |      0 |      0 |       1 |        1 |
| tests/test_conj_copy.py                                           | test_conj_copy_out                                                        |      0 |      0 |       1 |        1 |
| tests/test_conj_copy.py                                           | test_conj_copy_with_conj_bit                                              |      0 |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward                                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward_fp64_split                                 |      0 |      0 |       1 |        1 |
| tests/test_fft_irfftn.py                                          | test_fft_irfftn                                                           |      0 |      0 |       1 |        1 |
| tests/test_fft_irfftn.py                                          | test_fft_irfftn_complex32                                                 |      0 |      0 |       1 |        1 |
| tests/test_fft_irfftn.py                                          | test_fft_irfftn_complex128                                                |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                                 | test_hardshrink_backward                                                  |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                                 | test_hardshrink_backward_special_values                                   |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator      |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_enabled_flagtree_policy_propagates_contract_failures                 |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_cost_model_failures_fuse_only_auto                                   |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_auto_source_failure_warns_once_retries_and_recovers                  |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_cost_model_singleton_does_not_load_or_swallow_legacy_failure         |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_flagtree_proposer_cache_tracks_resolved_model_version                |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_strict_prune_auto_missing_model_retries_legacy_space                 |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_hopper_mm_config_compiles_without_runtime_registration               |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_mul_config_compiles_and_binds_runtime_kernels                        |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                            | test_libcache_concurrent_write_on_signal                                  |      0 |      0 |       1 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_complex                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_norm.py                                         | test_matrix_2d                                                            |      0 |      0 |       1 |        1 |
| tests/test_linalg_norm.py                                         | test_matrix_batch                                                         |      0 |      0 |       1 |        1 |
| tests/test_linalg_norm.py                                         | test_keepdim_dtype                                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_vander.py                                       | test_linalg_vander_complex                                                |      0 |      0 |       1 |        1 |
| tests/test_linalg_vander.py                                       | test_linalg_vander_with_N_complex                                         |      0 |      0 |       1 |        1 |
| tests/test_log2.py                                                | test_log2_complex                                                         |      0 |      0 |       1 |        1 |
| tests/test_log2.py                                                | test_log2__complex                                                        |      0 |      0 |       1 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_conjugate_state                                             |      0 |      0 |       1 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_registered_dispatch_preserves_lazy_conj_and_backward        |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight                                         |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_size_inferred                           |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_params                                  |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_out                                     |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_special_values                          |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_rejects_backward                        |      0 |      0 |       1 |        1 |
| tests/test_native_dropout_backward.py                             | test_nondefault_stream                                                    |      0 |      0 |       1 |        1 |
| tests/test_nll_loss2d_backward.py                                 | test_nondefault_stream                                                    |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_shapes                                                   |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_dtypes                                                   |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_dst_types                                                |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_scale_alg                                                |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_block_sizes                                              |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_batched_input                                            |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_boundary_blocks                                          |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_scale_shape                                                          |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_should_use_triton_returns_bool                                       |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_pick_rows_valid                                                      |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_reuse                                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_repr                                                            |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_shape_mismatch_raises                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_dst_type_raises                                              |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_scale_alg_raises                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_block_size_raises                                            |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_round_mode_raises                                            |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_axis_raises                                                  |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_1d_input_raises                                                      |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_non_contiguous_input                                                 |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_dtype_fp8_e4m3                                                |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_dtype_fp8_e5m2                                                |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_shape                                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_device                                                        |      0 |      0 |       1 |        1 |
| tests/test_real.py                                                | test_real_autograd_view_relation                                          |      0 |      0 |       1 |        1 |
| tests/test_real.py                                                | test_real_conjugate_nonleaf_inplace_view_replay                           |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_inplace_extrema_special_values                        |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_sum_contention                                        |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_amin_nan_layout                                       |      0 |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl_uncoalesced_coo                                |      0 |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl_duplicate_columns                              |      0 |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl_unsorted_columns                               |      0 |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl_nonfinite_other                                |      0 |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl_rejects_block_layouts                          |      0 |      0 |       1 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                     | test_reference_is_timed_on_both_sides                                     |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                     | test_missing_reference_is_an_error                                        |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                     | test_custom_execution_must_explicitly_support_contract                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                     | test_candidate_timer_cannot_be_omitted                                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                     | test_timer_must_actually_invoke_reference                                 |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_transposed_and_expanded                          |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_levels                                           |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_mutation_through_view                            |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_dispatch_stability                               |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_inference_tensor                                 |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_scalar_and_empty                                 |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_dtype_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos                                                                 |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_registered_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_special_values                                         |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_accuracy                                         |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_list_output_size                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_edge_cases                                       |      1 |      0 |       0 |        1 |
| tests/test_add_rms_norm.py                                        | test_add_rms_norm                                                         |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv                                                                |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                               | test_addmv_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all                                                                  |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim                                                              |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dims                                                             |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_reduction_limits                                                 |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_scalar_and_tail_accuracy                                         |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_grid_stride_accuracy                                             |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_stage_one_every_tile_accuracy                                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_stage_two_multitile_accuracy                                     |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_real_core_dim_and_ub_limits                                      |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_noncontiguous_accuracy                                           |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_empty_identity_without_launch                                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_floating_truth_accuracy                                          |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim_and_dims_exact_accuracy                                      |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim_nested_loops_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                 | test_all_dim_tail_masks_review                                            |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                               | test_angle                                                                |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                               | test_angle_backward_real                                                  |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                               | test_angle_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                               | test_angle_backward_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                             | test_arcsinh                                                              |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                             | test_arcsinh_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy                                             |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_default_storage_offset                      |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_noncontiguous                           |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_resizes                                 |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_aliases_input                           |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                   |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_complex                                          |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_zero_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_one_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_two_dim_identity                                 |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_high_rank_identity                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_alias_semantics                                  |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_dtype_neutrality                                 |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_zero_sized                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_dispatch_stability                               |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py                           | test_batch_norm_backward_elemt                                            |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                           | test_bernoulli_                                                           |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                           | test_bernoulli_various_p                                                  |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                           | test_bernoulli                                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar_tensor.py                           | test_bitwise_and_scalar_tensor                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                                 | test_bitwise_right_shift                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                                 | test_bitwise_right_shift_                                                 |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_channel_int8_bmm                                                     |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_channel_int8_bmm_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8_aligned                                                     |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8_einsum_shapes                                               |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8_rejects_non_int8                                            |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_channel_int8_bmm_output_arguments                                    |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                           | test_cast_Long                                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                           | test_cast_Long_strided                                                    |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward_saturation                                             |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward_                                                       |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_backward__leaf_error_preserves_input                            |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu__backward_saturation                                            |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_backward_real_dispatch                                               |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_backward_uses_gems_compute                                           |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_inplace_saved_version_is_checked                                     |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_cached_numeric_backward_uses_new_gradients                           |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_numeric_backward_cached_launch_uses_forward_stream                   |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                                       | test_celu_inplace_saved_result_layout                                     |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp                                                                |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp_                                                               |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im                                                               |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward_large_rows                                           |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward_expanded_grad                                        |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                           | test_conv_depthwise2d_backward_fp32                                       |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                           | test_conv_depthwise2d_backward_half                                       |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                           | test_conv_depthwise2d_backward_non_contiguous                             |      1 |      0 |       0 |        1 |
| tests/test_convert_weight_to_int4pack.py                          | test_convert_weight_to_int4pack                                           |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign                                                             |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_byte                                                        |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_value_ranges                                                |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_out_value_ranges                                            |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign__value_ranges                                               |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_params                                                      |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_out_params                                                  |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign__params                                                     |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross                                                                |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross_default_dim                                                    |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross_noncontiguous_input_and_out                                    |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross_rejects_different_input_ranks                                  |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum                                                               |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                              | test_keeps_declared_name_when_backend_is_available                        |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                              | test_uses_registered_privateuse1_name                                     |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                              | test_env_override_wins                                                    |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                              | test_falls_back_to_declared_name_without_privateuse1                      |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward_functional                                          |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward_negative_input                                      |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward_igamma_precision                                    |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward_use_gems_entry                                      |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide                                                               |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_low_precision                                                 |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_value_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_low_precision_value_ranges                                    |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_broadcast                                                     |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_sentinel_divisors                                             |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_scalar_params                                                 |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_scalar_params_low_precision                                   |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_channelwise                                    |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_groupwise                                      |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_rounding_and_nibbles                           |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_invalid                                        |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_compile                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_.py                                   | test_embedding_renorm_                                                    |      1 |      0 |       0 |        1 |
| tests/test_equal.py                                               | test_equal                                                                |      1 |      0 |       0 |        1 |
| tests/test_equal.py                                               | test_equal_integer_precision                                              |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential                                                          |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential_moments                                                  |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential_far_left_tail                                            |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_mask_semantics   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_noncontiguous    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_empty            |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                          | test_fft_irfftn_default_s                                                 |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr                                                      |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_non_float                                            |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_low_precision                                        |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_fliplr_rejects_inputs_with_fewer_than_two_dims                       |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_range                                                |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_identity_layout                                      |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_range_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_reduction_large.py                             | test_large_foreach_reduction_on_device                                    |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm                                                       |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm_zero_size                                             |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm_duplicate_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_add_rms_norm.py                                  | test_fused_add_rms_norm                                                   |      1 |      0 |       0 |        1 |
| tests/test_gather_block_quantized.py                              | test_gather_block_quantized                                               |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                             | test_greater                                                              |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                             | test_greater_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                             | test_greater_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                             | test_greater_scalar_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_accuracy                                              |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_large_weight_offset                                   |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_core_api                                              |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_invalid_core_limit                                    |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_core_api_unavailable                                  |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_group_boundaries                                      |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_rejects_invalid_group_list_type                       |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_rejects_invalid_metadata                              |      1 |      0 |       0 |        1 |
| tests/test_hardshrink_backward.py                                 | test_hardshrink_backward_grad_input                                       |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type                            |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_dense_family               |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_sparse_family              |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_opaque                     |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_cross_family               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                         | test_histogramdd_basic                                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                         | test_histogramdd_with_range                                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                         | test_histogramdd_density                                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                         | test_histogramdd_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                         | test_histogramdd_degenerate_range                                         |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                                  | test_i0                                                                   |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                                  | test_i0_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                                  | test_i0_out                                                               |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                                  | test_i0_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift                                                              |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_int8                                                         |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_range                                                        |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_broadcast_shift_counts                                       |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_scalar_shift                                                 |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_zero_count_range                                             |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_functional                                   |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_multi_index                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_none_slot                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_bool_mask                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_negative_index                               |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_matches_autograd_grad                        |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_no_index_identity                            |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse                                                              |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_batch                                                        |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_requires_pivoting                                            |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_identity_product                                             |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_noncontiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_empty                                                        |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_unsupported_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                            | test_isfinite                                                             |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py                      | test_jagged_to_padded_dense_forward                                       |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py                      | test_jagged_to_padded_dense_forward_padding                               |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu                                                           |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu_                                                          |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_uses_process_local_lock                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_replaces_inherited_lock                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_fork_child_first_calls_share_one_lock                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtune_environment_controls_operator_selection                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuning_mode_environment_matrix                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuning_mode_defers_missing_package_handling_to_policy                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtune_public_operator_selection                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtune_registered_include_group                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_legacy_fallback_honors_operator_include                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_expanded_request_does_not_probe_platform_package                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_operator_rejects_invalid_cost_model_setting                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_disabled_flagtune_does_not_probe_platform_package                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_tuning_mode_prefers_cost_model_when_both_enabled             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuning_mode_rejects_non_binary_environment_values                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_libtuner_switches_default_expanded_and_cost_model            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libtuner_apply_defers_model_availability_to_policy                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_official_triton_libtuner_uses_unadapted_routes                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_decorator_cascade                                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_pass_kernel_arg_via_kw                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_kernel_arg_apply_default                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_threadsafety                                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_descriptor_cache_key_uses_resolved_type                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_descriptor_cache_key_without_descriptor_module                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_model_bundle_missing_error_supports_older_flagtree                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_without_vendor_hook                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_with_hygon_backend                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_normalizes_descriptor_arguments                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_run_normalizes_keyword_descriptors                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_orders_specialization_then_dns_then_constexpr           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_buckets_integers_by_triton_width                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_launch_options_key_selects_compile_options                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_run_separates_compile_options                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_hash_generation                                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_hash_changes_when_dependency_modified                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_official_triton_treats_model_annotation_as_unadapted                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_operator_fuse_invalidates_existing_dispatch_caches                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_legacy_fallback_prunes_and_restores_tuner_state                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtree_policy_is_bypassed_when_cost_model_is_disabled              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_strict_prune_rejects_illegal_launches                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_bench_treats_backend_compile_error_as_non_candidate                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_bench_still_raises_backend_compile_error_when_strict                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_strict_prune_cost_model_policy                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_cost_model_retries_pruned_expanded_space                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_success_count_tracks_finite_uncached_benchmarks            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_ordinary_libtuner_keeps_legacy_benchmark_arguments                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_cost_model_protocol_stays_explicit                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_replay_fallback_reuses_event_config_cache_namespace                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_config_cache_namespace_separates_replay_protocols                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_config_cache_namespace_separates_tuning_modes                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_config_reuses_kernel_context_and_bypasses_caches           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_run_holds_tensor_arguments_weakly                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_config_rejects_released_tensor_context                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libcache_vllm_signal_scenario                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuner_releases_input_after_failure                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor_ex.py                                | test_linalg_ldl_factor_ex                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward_b_only                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_vector_1d                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_bad_dim_length_rejected                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_ord_without_dim_requires_1d_2d                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_unsupported_matrix_ord_rejected                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_fro_on_1d_rejected                                                   |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                          | test_logical_or                                                           |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_strided_input                                               |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_write_through                                               |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_0d_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H_rejects_non_matrix                                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean                                                                 |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty_explicit_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty_rejects_non_floating_input                                |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty_rejects_non_floating_dtype                                |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_empty_explicit_dtype                                        |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_none_keepdim                                                |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_shape                               |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_unsupported_dtype                       |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_padding                             |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_stride                              |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_groups                              |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_input_size                          |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_none_operand                            |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_dense_operand                           |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim                                                              |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_int_dtype                                                    |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_intlist_overload                                             |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_identity                                                     |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_result_aliases_input                                         |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_autograd                                                     |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_out_of_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_destination_out_of_range                                     |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_length_mismatch                                              |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_repeated_axis                                                |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_0d_out_of_range                                              |      1 |      0 |       0 |        1 |
| tests/test_mvlgamma.py                                            | test_mvlgamma                                                             |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                             | test_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                             | test_dispatch_and_compute                                                 |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                             | test_saved_hooks_and_fresh_data                                           |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                             | test_constant_mask_scale_boundaries                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_basic                      |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_int64_sizes                |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_empty_and_scalar_paths     |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_zero_components            |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_int32_truncation           |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_non_contiguous_raw_read    |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_dtype_error                |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_dim_error                  |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_constructs_nested_tensor   |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_dispatch_and_repeatability |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                        | test_nested_view_from_buffer_copy                                         |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                 | test_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                    | test_registers_operators_to_torch_ops_namespace                           |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                    | test_idempotent_multiple_calls                                            |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                    | test_silu_and_mul_callable                                                |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                    | test_silu_and_mul_with_clamp_callable                                     |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                    | test_rms_norm_callable                                                    |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                    | test_silu_and_mul_dtypes                                                  |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                    | test_silu_and_mul_shapes                                                  |      1 |      0 |       0 |        1 |
| tests/test_real.py                                                | test_real_non_complex_returns_input                                       |      1 |      0 |       0 |        1 |
| tests/test_real.py                                                | test_real_float8_returns_input                                            |      1 |      0 |       0 |        1 |
| tests/test_real.py                                                | test_real_conjugate_view_version_tracking                                 |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                          | test_replication_pad1d_backward_grad_output_dtype_mismatch                |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                          | test_replication_pad1d_backward_grad_input_takes_input_options            |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_large_hidden                                                |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_data                                                        |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_data_dispatch                                               |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                              | test_rrelu_                                                               |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                              | test_rrelu__custom_bounds                                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                              | test_rrelu__inplace                                                       |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_invalid_reduce                                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_invalid_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out_dtype_mismatch                                    |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_two_                                                  |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                                | test_set_source_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                                | test_set_source_tensor_storage_offset                                     |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                                | test_set_default                                                          |      1 |      0 |       0 |        1 |
| tests/test_sin.py                                                 | test_sin                                                                  |      1 |      0 |       0 |        1 |
| tests/test_sin.py                                                 | test_sin_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_softplus.py                                            | test_softplus                                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                            | test_sparse_bsr_tensor_unsafe                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                            | test_sparse_bsr_tensor_unsafe_dtype                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                            | test_sparse_bsr_tensor_unsafe_skips_index_validation                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl_selector                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl_dense_noncontiguous                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl_rejects_strided_self                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl_rejects_shape_mismatch                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl_rejects_unknown_reduce                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl_rejects_prod                                   |      1 |      0 |       0 |        1 |
| tests/test_special_bessel_y1.py                                   | test_special_bessel_y1                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_expm1.py                                       | test_accuracy_special_expm1                                               |      1 |      0 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py                       | test_special_legendre_polynomial_p                                        |      1 |      0 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py                       | test_special_legendre_polynomial_p_various_n                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward                                                |      0 |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_partial_grad                                   |      0 |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_noncontiguous                                  |      0 |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_large_reduction                                |      0 |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_empty                                          |      0 |      1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_reused_graph_unaligned_gradient                |      0 |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward                                             |      0 |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward_lu_only                                     |      0 |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward_noncontiguous                               |      0 |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward_forward_unchanged                           |      0 |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                            | test_linalg_lu_solve_backward_flags                                       |      0 |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_vector_nd                                                            |      0 |      1 |       0 |        1 |
| tests/test_linalg_norm.py                                         | test_matrix_2d_svd                                                        |      0 |      1 |       0 |        1 |
| tests/test_linalg_vander.py                                       | test_linalg_vander                                                        |      0 |      1 |       0 |        1 |
| tests/test_linalg_vander.py                                       | test_linalg_vander_with_N                                                 |      0 |      1 |       0 |        1 |
| tests/test_log2.py                                                | test_log2                                                                 |      0 |      1 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_value_ranges                                                    |      0 |      1 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_noncontiguous                                                   |      0 |      1 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_                                                                |      0 |      1 |       0 |        1 |
| tests/test_log2.py                                                | test_log2__value_ranges                                                   |      0 |      1 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_forward_requires_grad                                           |      0 |      1 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_backward                                                        |      0 |      1 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_backward_special_values                                         |      0 |      1 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_backward_non_contiguous                                         |      0 |      1 |       0 |        1 |
| tests/test_log2.py                                                | test_log2_backward_permuted_3d                                            |      0 |      1 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                                 | test_log_sigmoid_forward                                                  |      0 |      1 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                                 | test_log_sigmoid_forward_known_values                                     |      0 |      1 |       0 |        1 |
| tests/test_logical_or.py                                          | test_logical_or_                                                          |      0 |      1 |       0 |        1 |
| tests/test_lt.py                                                  | test_lt                                                                   |      0 |      1 |       0 |        1 |
| tests/test_lt.py                                                  | test_lt_scalar                                                            |      0 |      1 |       0 |        1 |
| tests/test_masked_scatter.py                                      | test_accuracy_masked_scatter                                              |      0 |      1 |       0 |        1 |
| tests/test_masked_scatter.py                                      | test_accuracy_masked_scatter_                                             |      0 |      1 |       0 |        1 |
| tests/test_masked_scatter.py                                      | test_accuracy_masked_scatter_empty                                        |      0 |      1 |       0 |        1 |
| tests/test_masked_scatter.py                                      | test_accuracy_masked_scatter_empty_                                       |      0 |      1 |       0 |        1 |
| tests/test_masked_scatter.py                                      | test_accuracy_masked_scatter_non_contiguous_                              |      0 |      1 |       0 |        1 |
| tests/test_masked_scatter.py                                      | test_accuracy_masked_scatter_non_contiguous_empty_                        |      0 |      1 |       0 |        1 |
| tests/test_matrix_H.py                                            | test_matrix_H                                                             |      0 |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_reduce_all                                                  |      0 |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim                                                             |      0 |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_empty                                                       |      0 |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_large_k                                                     |      0 |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_large_innerdim                                              |      0 |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_non_contiguous_input                                         |      0 |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_empty_tensor                                                 |      0 |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                        | test_nested_view_from_buffer_copy_oversized_tail                          |      0 |      1 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                 | test_dispatch_and_compute                                                 |      0 |      1 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                 | test_saved_hooks_and_fresh_data                                           |      0 |      1 |       0 |        1 |
| tests/test_norm.py                                                | test_norm                                                                 |      0 |      1 |       0 |        1 |
| tests/test_norm.py                                                | test_norm_scalar                                                          |      0 |      1 |       0 |        1 |
| tests/test_norm.py                                                | test_norm_scalaropt_dim                                                   |      0 |      1 |       0 |        1 |
| tests/test_outer.py                                               | test_outer                                                                |      0 |      1 |       0 |        1 |
| tests/test_poisson.py                                             | test_poisson                                                              |      0 |      1 |       0 |        1 |
| tests/test_poisson.py                                             | test_poisson_varying_rates                                                |      0 |      1 |       0 |        1 |
| tests/test_poisson.py                                             | test_poisson_large_lambda                                                 |      0 |      1 |       0 |        1 |
| tests/test_poisson.py                                             | test_poisson_zero_rate                                                    |      0 |      1 |       0 |        1 |
| tests/test_rand.py                                                | test_rand                                                                 |      0 |      1 |       0 |        1 |
| tests/test_real.py                                                | test_real_uses_flag_gems_view_path                                        |      0 |      1 |       0 |        1 |
| tests/test_real.py                                                | test_real_complex_view_semantics                                          |      0 |      1 |       0 |        1 |
| tests/test_real.py                                                | test_real_noncontiguous_complex_view                                      |      0 |      1 |       0 |        1 |
| tests/test_reglu.py                                               | test_reglu                                                                |      0 |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                          | test_replication_pad1d_backward                                           |      0 |      1 |       0 |        1 |
| tests/test_resize_output.py                                       | test_resize_output                                                        |      0 |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_forward_modes                                               |      0 |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_comprehensive_forward_shapes                                |      0 |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_dropout_one                                                 |      0 |      1 |       0 |        1 |
| tests/test_rrelu_.py                                              | test_rrelu__training                                                      |      0 |      1 |       0 |        1 |
| tests/test_rrelu_.py                                              | test_rrelu__non_contiguous                                                |      0 |      1 |       0 |        1 |
| tests/test_rwkv_ka_fusion.py                                      | test_accuracy_rwkv_kafusion                                               |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable.py     | test_scaled_dot_product_fused_attention_overrideable                      |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_prod_launch_boundary                                  |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce                                                       |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_                                                      |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out                                                   |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_high_dim                                              |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce__high_dim                                             |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out_high_dim                                          |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_high_dim_active_prefix                                |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce__high_dim_active_prefix                               |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out_high_dim_active_prefix                            |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_5d_canonical_gate                                     |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_empty                                                 |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce__empty                                                |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out_empty                                             |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_noncontiguous                                         |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_high_contention                                       |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_nan                                                   |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_prod_nan                                              |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_prod_partial_blocks                                   |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_inplace_prod_partial_blocks                           |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out_prod_partial_blocks                               |      0 |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d_backward.py                        | test_slow_conv_dilated3d_backward                                         |      0 |      1 |       0 |        1 |
| tests/test_softplus.py                                            | test_softplus_backward                                                    |      0 |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                               | test_sparse_mm_reduce_impl                                                |      0 |      1 |       0 |        1 |
| TOTAL                                                             |                                                                           |    374 |     93 |     104 |      571 |
|                     filepath                      |                           function                           | passed | skipped | SUBTOTAL |
| ------------------------------------------------- | ------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_special_modified_bessel_k1.py          | test_special_modified_bessel_k1_small_int                    |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py          | test_special_modified_bessel_k1                              |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py          | test_special_modified_bessel_k1_out                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py          | test_special_modified_bessel_k1_out_rejects_integral_out     |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                     | test_special_xlog1py                                         |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                     | test_special_xlog1py_small_int                               |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                     | test_special_xlog1py_x_zero                                  |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                     | test_special_xlog1py_y_nan                                   |      1 |       0 |        1 |
| tests/test_squeeze.py                             | test_squeeze_all_size_one_dims                               |      1 |       0 |        1 |
| tests/test_squeeze.py                             | test_squeeze_dim                                             |      1 |       0 |        1 |
| tests/test_squeeze.py                             | test_squeeze_dims                                            |      1 |       0 |        1 |
| tests/test_squeeze.py                             | test_squeeze_noncontiguous_layout                            |      1 |       0 |        1 |
| tests/test_squeeze.py                             | test_squeeze_result_writes_through_to_input                  |      1 |       0 |        1 |
| tests/test_squeeze.py                             | test_squeeze_backward                                        |      1 |       0 |        1 |
| tests/test_squeeze.py                             | test_squeeze_out_of_range_dim_raises                         |      1 |       0 |        1 |
| tests/test_squeeze.py                             | test_squeeze_out_of_range_dims_raises                        |      1 |       0 |        1 |
| tests/test_squeeze.py                             | test_squeeze_duplicate_dims_raises                           |      1 |       0 |        1 |
| tests/test_squeeze.py                             | test_squeeze_rejects_non_tensor                              |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_tensor_tensor                                       |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_tensor_scalar                                       |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_tensor_tensor_                                      |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_tensor_scalar_                                      |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_scalar_tensor                                       |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_scalar_scalar                                       |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_contract_rejects_integer_alpha_before_writes        |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_contract_uses_result_dtype_for_alpha                |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_contract_allows_only_cpu_scalars_across_devices     |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_contract_rejects_bool_subtraction                   |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_integral_alpha_range_before_writes                  |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_integral_alpha_range_boundary                       |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_integral_alpha_uses_promoted_dtype_for_inplace      |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_integral_alpha_scalar_abi_before_dispatch           |      1 |       0 |        1 |
| tests/test_sub.py                                 | test_sub_inplace_cpu_scalar_destination_stays_on_cpu         |      1 |       0 |        1 |
| tests/test_t_copy.py                              | test_accuracy_t_copy                                         |      1 |       0 |        1 |
| tests/test_t_copy.py                              | test_accuracy_t_copy_out                                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d                                             |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d_kernel_padding_stride                       |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d_without_bias                                |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d_default_bias                                |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d_int_kernel_and_defaults                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d_empty                                       |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d_noncontiguous_input                         |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d_does_not_mutate_operands                    |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d_rejects_unsupported_dtype                   |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d_rejects_non_tensor_weight                   |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d_rejects_rank3_weight                        |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                         | test_thnn_conv2d_rejects_cin_mismatch                        |      1 |       0 |        1 |
| tests/test_topk.py                                | test_topk_radix_tle_config_uses_large_fp32_shape_heuristic   |      1 |       0 |        1 |
| tests/test_topk.py                                | test_topk_ascend_dsa                                         |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                 | test_triplet_margin_loss                                     |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                 | test_triplet_margin_loss_p1_eps                              |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                 | test_triplet_margin_loss_extremal_p                          |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                 | test_triplet_margin_loss_empty_feature_dim                   |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py             | test_unflatten_dense_tensors                                 |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py             | test_unflatten_dense_tensors_metadata                        |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py             | test_unflatten_dense_tensors_strided_flat                    |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py             | test_unflatten_dense_tensors_exceeds_flat                    |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py              | test_unique_dim_consecutive_int                              |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py              | test_unique_dim_consecutive_float                            |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py              | test_unique_dim_consecutive_edge                             |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py              | test_unique_dim_consecutive_wide_rows                        |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d.py                 | test_upsample_bilinear2d                                     |      1 |       0 |        1 |
| tests/test_upsample_nearest3d.py                  | test_upsample_nearest3d                                      |      1 |       0 |        1 |
| tests/test_vander.py                              | test_vander                                                  |      1 |       0 |        1 |
| tests/test_vander.py                              | test_vander_non_contiguous                                   |      1 |       0 |        1 |
| tests/test_vander.py                              | test_vander_int                                              |      1 |       0 |        1 |
| tests/test_vander.py                              | test_vander_int64_large                                      |      1 |       0 |        1 |
| tests/test_vander.py                              | test_vander_negative_values                                  |      1 |       0 |        1 |
| tests/test_vander.py                              | test_vander_zero_n                                           |      1 |       0 |        1 |
| tests/test_vander.py                              | test_vander_negative_n                                       |      1 |       0 |        1 |
| tests/test_vander.py                              | test_vander_invalid_rank                                     |      1 |       0 |        1 |
| tests/test_vander.py                              | test_vander_output_dtype                                     |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward                     |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_requires_contiguous |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_rejects_invalid_dim |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_empty_reduction     |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_special_norms       |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_double_backward     |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                     | test_special_xlog1py_float8                                  |      0 |       1 |        1 |
| tests/test_squeeze.py                             | test_squeeze_keeps_conjugate_bit                             |      0 |       1 |        1 |
| tests/test_sub.py                                 | test_sub_complex_complex                                     |      0 |       1 |        1 |
| tests/test_sub.py                                 | test_sub_complex_float_tensor                                |      0 |       1 |        1 |
| tests/test_sub.py                                 | test_sub_complex_int_tensor                                  |      0 |       1 |        1 |
| tests/test_sub.py                                 | test_sub_complex_int_scalar                                  |      0 |       1 |        1 |
| tests/test_topk.py                                | test_topk                                                    |      0 |       1 |        1 |
| tests/test_topk.py                                | test_topk_3d_lastdim                                         |      0 |       1 |        1 |
| tests/test_topk.py                                | test_topk_non_contiguous_input                               |      0 |       1 |        1 |
| tests/test_topk.py                                | test_topk_radix_tle_large_fp32_k256_correctness              |      0 |       1 |        1 |
| tests/test_triplet_margin_loss.py                 | test_triplet_margin_loss_broadcast_and_promotion             |      0 |       1 |        1 |
| tests/test_vander.py                              | test_vander_fp64                                             |      0 |       1 |        1 |
| tests/test_vander.py                              | test_vander_complex                                          |      0 |       1 |        1 |
| TOTAL                                             |                                                              |     78 |      13 |       91 |
