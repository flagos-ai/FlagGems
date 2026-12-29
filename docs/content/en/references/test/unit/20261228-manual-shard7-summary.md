|                         filepath                          |                                function                                | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_runtime.py                            | tests/ppu/test_gemm_runtime.py                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_cli_requires_config_and_variant                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_cli_rejects_unsafe_variant                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_cli_rejects_negative_progress_interval                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_status_and_disabled_progress_have_explicit_output_contract        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_rejects_same_platform_with_different_architectures       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_training_exports_platform_identity_and_retained_architecture      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_routed_training_separates_model_dtype_groups                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_routed_training_excludes_unsupported_rows                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_routed_training_does_not_export_empty_or_failed_collection        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_collection_rows_are_flattened_to_streaming_training_jsonl         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_mul_collection_rows_reuse_derived_variant_inputs                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_collection_failure_uses_workload_not_model_input_dimensions       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_collection_failure_reports_missing_workload_dimensions            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_generic_config_timing_serialization_uses_triton_quantile_order    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_generic_config_progress_interval_handles_environment_values       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_worker_log_forwarding_buffers_partial_lines                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                     | test_worker_environment_contains_device_and_database_overrides         |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_addmv_kl3.py                         | test_addmv_empty_backward_nonfinite                                    |      0 |      0 |       1 |        1 |
| tests/test__fused_rms_norm_backward.py                    | test_ascend_fused_rms_norm_wide_bounded                                |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                       | test_acosh__fp8                                                        |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_reduction_limits                                              |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_scalar_and_tail_accuracy                                      |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_grid_stride_accuracy                                          |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_stage_one_every_tile_accuracy                                 |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_stage_two_multitile_accuracy                                  |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_real_core_dim_and_ub_limits                                   |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_noncontiguous_accuracy                                        |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_empty_identity_without_launch                                 |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_floating_truth_accuracy                                       |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_dim_and_dims_exact_accuracy                                   |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_dim_nested_loops_accuracy                                     |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_dim_tail_masks_review                                         |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_operator_contract_all_empty_axes_no_reduce_launch                 |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                      | test_arccos_range_fp8                                                  |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                      | test_arccos_special_values_fp8                                         |      0 |      0 |       1 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_out_noncontiguous                                         |      0 |      0 |       1 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_fp8_rejects                                               |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                           | test_beam_search_score                                                 |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                           | test_beam_search_score_                                                |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8                                                          |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_graph_replay                                             |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_einsum_graph_full_range                                  |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_mthreads_bmm_w8a8_channel_dispatch                                |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_rejects_mixed_fp8_int8                                   |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_keyword_config                                   |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_input_contract                                   |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                           | test_complex_sum_strided_view_input_and_out                            |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                           | test_metax_complex64_global_product                                    |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_dynamic                 |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_sum_only                |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_cached_runtime_shape    |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_negative_views          |      0 |      0 |       1 |        1 |
| tests/test_fp8_einsum.py                                  | test_accuracy_fp8_einsum                                               |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_ascend_config                                                |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_tile_boundaries                                              |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_finite_edge_accuracy                                         |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_layout_and_storage                                           |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_public_api_accuracy                                          |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_forward_backward_against_autograd                            |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_more_than_65535_tiles                                        |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                         | test_hardshrink_backward                                               |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                         | test_hardshrink_backward_special_values                                |      0 |      0 |       1 |        1 |
| tests/test_hygon_flash_dropout.py                         | test_hygon_native_dropout_backward                                     |      0 |      0 |       1 |        1 |
| tests/test_hygon_flash_dropout.py                         | test_hygon_dropout_capability_guards                                   |      0 |      0 |       1 |        1 |
| tests/test_index.py                                       | test_evas_index_row_tail                                               |      0 |      0 |       1 |        1 |
| tests/test_index.py                                       | test_index_noncontiguous_negative                                      |      0 |      0 |       1 |        1 |
| tests/test_index.py                                       | test_index_noncontiguous_graph                                         |      0 |      0 |       1 |        1 |
| tests/test_index.py                                       | test_index_mask_coordinate_order                                       |      0 |      0 |       1 |        1 |
| tests/test_index.py                                       | test_index_tensor_metadata_forms                                       |      0 |      0 |       1 |        1 |
| tests/test_index.py                                       | test_index_boolean_capture_rejected                                    |      0 |      0 |       1 |        1 |
| tests/test_index.py                                       | test_index_out_of_bounds_rejected                                      |      0 |      0 |       1 |        1 |
| tests/test_index.py                                       | test_index_out_of_bounds_block_tail                                    |      0 |      0 |       1 |        1 |
| tests/test_index.py                                       | test_index_noncontiguous_suffix_tail                                   |      0 |      0 |       1 |        1 |
| tests/test_index.py                                       | test_index_large_sparse_noncontiguous                                  |      0 |      0 |       1 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_out_of_bounds                                        |      0 |      0 |       1 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_invalid_shapes                                       |      0 |      0 |       1 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_out_strided_buffer                                   |      0 |      0 |       1 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_out_rejects_dtype                                    |      0 |      0 |       1 |        1 |
| tests/test_less_.py                                       | test_less__fp8_rejected                                                |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                              | test_evas_masked_scatter_capture_bounds                                |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter_non_contiguous_                           |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter_non_contiguous_empty_                     |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                              | test_masked_scatter_strided_negative_views                             |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                              | test_masked_scatter_musa_short_source_preserves_destination            |      0 |      0 |       1 |        1 |
| tests/test_max_pool1d_with_indices.py                     | test_max_pool1d_with_indices_special_values                            |      0 |      0 |       1 |        1 |
| tests/test_max_pool1d_with_indices.py                     | test_max_pool1d_with_indices_bit_patterns                              |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                | test_public_linear_rejects_mismatched_k_before_launch                  |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                | test_public_linear_valid_dimensions_match_reference                    |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                | test_public_linear_matches_fp64_and_keeps_default_configs              |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                | test_public_linear_registered_aten_path                                |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                | test_tuned_linear_capture_and_two_replays                              |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                | test_parameter_metadata_and_values_preserved                           |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                | test_public_selection_exclusion_branches                               |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                | test_selection_metadata_rejections                                     |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                | test_tuned_numerical_boundaries                                        |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                | test_tuned_nonfinite_inputs                                            |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight                                      |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_size_inferred                        |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_params                               |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_out                                  |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_special_values                       |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_rejects_backward                     |      0 |      0 |       1 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_reference_is_timed_on_both_sides                                  |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_missing_reference_is_an_error                                     |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_custom_execution_must_explicitly_support_contract                 |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_candidate_timer_cannot_be_omitted                                 |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py             | test_timer_must_actually_invoke_reference                              |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                    | test_fused_rms_norm_legal_tile_boundary_forward_backward               |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                    | test_fused_rms_norm_empty_forward_backward                             |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                    | test_fused_rms_norm_negative_view                                      |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_                                                   |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_default_params                                     |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_inplace_semantics                                  |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_value_range                                        |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_batched_key                                        |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_stream_continuity                                  |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_large_offset                                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_value_range                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_dim                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_structure                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_special_values                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_out                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_rejects_dtype                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_rejects_dim                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_rejects_dense_input             |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_rejects_mixed_dtype             |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test_sparse_log_softmax_backward_data_dispatch                         |      1 |      0 |       0 |        1 |
| tests/test__transformer_encoder_layer_fwd.py              | test__transformer_encoder_layer_fwd                                    |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh                                                             |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_int_promote                                                 |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_                                                            |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh__integer_rejects                                            |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_strided                                             |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_registered_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_special_values                                     |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_noncontiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_fused_kernel_count                                 |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_                                                   |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_backward_registered_dispatch                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_backward_special_values                             |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_backward_noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_rejects_leaf_without_writing                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_rejects_expanded_write                              |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_version                                             |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_backward_empty                                      |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_fused_forward_kernel_count                          |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_backward_fused_kernel_count                         |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d_backward.py                | test_adaptive_max_pool2d_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_addbmm_.py                                     | test_accuracy_addbmm_                                                  |      1 |      0 |       0 |        1 |
| tests/test_addmv_.py                                      | test_addmv_                                                            |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all                                                               |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_dim                                                           |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_dims                                                          |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_operator_contract_all_transposed                                  |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_operator_contract_all_empty_axes                                  |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_operator_contract_all_uint8_global                                |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_global_layout_includes_only_logical_values                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_dim_keeps_nvidia_dense_provider                               |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale_                                                 |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale__growth_walk                                     |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale__backoff_then_recover                            |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale__intervals                                       |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos                                                            |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_                                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_byte_promote                                               |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos__integer_rejects                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_range                                                      |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_int_promote                                                |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_noncontig                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_zero_size                                                  |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh                                                           |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_                                                          |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_byte_promote                                              |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_range                                                     |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_int_promote                                               |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_noncontig                                                 |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_zero_size                                                 |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py              | test_ascend_only_uses_the_native_raw_stream_for_native_torch_npu       |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2                                                             |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_integer_rejects                                         |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_range                                                       |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_integer                                                     |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_all_integer                                                 |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_boundary_values                                             |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_zero_size                                                   |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_range                                                   |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_zero_size                                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_complex                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_zero_dim                                      |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_one_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_two_dim_identity                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_high_rank_identity                            |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_alias_semantics                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_dtype_neutrality                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_zero_sized                                    |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_dispatch_stability                            |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_.py                                    | test_baddbmm_                                                          |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py         | test_batch_norm_gather_stats_with_counts                               |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py               | test_binary_cross_entropy_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py               | test_binary_cross_entropy_backward_weighted                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift.py                          | test_bitwise_left_shift                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar_extremes                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar_tensor_bounds                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar_                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar__tensor_bounds                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar__extremes                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar__bool_edge                                     |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm                                                  |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_aligned                                                  |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_einsum_shapes                                            |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_rejects_non_int8                                         |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_output_arguments                                 |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half                                                         |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_complex_layout                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_complex_noncontiguous_grad                              |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices                                                      |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_bsc                                                  |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_batched                                              |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_int32_buffer                                         |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_alias_and_mutation                                   |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_unsupported_layout_raises                            |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_dense_and_coo_rejected                               |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward_saturation                                          |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward_                                                    |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward__leaf_error_preserves_input                         |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu__backward_saturation                                         |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_backward_real_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_backward_uses_gems_compute                                        |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_inplace_saved_version_is_checked                                  |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_cached_numeric_backward_uses_new_gradients                        |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_numeric_backward_cached_launch_uses_forward_stream                |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_inplace_saved_result_layout                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper                                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_layouts                                     |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_batch_strides                               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward_expanded_grad                                  |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward_noncontiguous_input                            |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward_nan_and_boundary                               |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward_bound_rounds_to_dtype                          |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce                                                          |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_large_key_space                                          |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_coalesced_input                                          |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_value_ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_nan_inf                                                  |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_rejects_dense_input                                      |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_rejects_csr_input                                        |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_rejects_fp8_input                                        |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce                                                         |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_value_ranges                                            |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_nan_inf                                                 |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_dense_dims                                              |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_out_dense_dims                                          |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_coalesced_input                                 |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_out_rejects_wrong_dtype_and_shape                       |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_dense_input                                     |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_csr_input                                       |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_fp8_input                                       |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_registered_reduction                                      |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_cast_before_reduce                              |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex128_reduction_low_precision_rounding                       |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_mean_integer_dtype_guard                                  |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_scalar_and_empty                                |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_multiple_dims                                   |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_sum_public_out_flags_and_stride                           |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_sum_out_resize_and_input_alias                            |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_sum_empty_zero_stride_out                                 |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_real_input_complex_sum_out_infers_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_multiple_partial_stages                         |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_nonfinite_device_contract                       |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_legal_graph_replay                              |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_constant_pad_nd                                                   |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_constant_pad_nd_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_constant_pad_nd_zero_value                                        |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_constant_pad_nd_partial_dims                                      |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_integer_padding_scalar_is_exact                                   |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_scalar_empty_padding_returns_independent_storage                  |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_padding_fp64_fill_keeps_scalar_bits                               |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_pad_entry_keeps_wide_integer_fill                                 |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_wide_integer_padding_strided_legal_crop                           |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_registered_padding_scalar_payload                                 |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d.py                            | test_conv_depthwise3d                                                  |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo                                   |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_flags                             |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_empty                             |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_strided_inputs                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_out                               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_zero_dim                  |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_rank_mismatch             |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_batch_mismatch            |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_unsupported_dtype         |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_positional_flags          |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_invalid_flag_type         |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_out_dtype_mismatch        |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                    | test_convolution_overrideable                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                    | test_convolution_overrideable_transposed                               |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                    | test_convolution_overrideable_out                                      |      1 |      0 |       0 |        1 |
| tests/test_copysign_backward.py                           | test_copysign_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_copysign_backward.py                           | test_copysign_backward_signed_zeros                                    |      1 |      0 |       0 |        1 |
| tests/test_copysign_backward.py                           | test_copysign_backward_scalar                                          |      1 |      0 |       0 |        1 |
| tests/test_copysign_backward.py                           | test_copysign_backward_expanded_grad                                   |      1 |      0 |       0 |        1 |
| tests/test_copysign_backward.py                           | test_copysign_backward_grad_other_is_zero                              |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross                                                             |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross_default_dim                                                 |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross_noncontiguous_input_and_out                                 |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross_rejects_different_input_ranks                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_out                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_extreme                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_non_contiguous               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_out_non_contiguous           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_unit_dim                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_out_dispatch                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu                                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_dilation                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_asymmetric                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_3d                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_1d                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_no_bias                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_bias_shapes                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_boundary                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_default_args                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_scalar_args                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_out                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_out_no_bias                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_out_default_args                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_out_scalar_args                            |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                      | test_cummax                                                            |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                      | test_cummax_with_nan                                                   |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                      | test_cummaxmin_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid                                              |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid_large                                        |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid_dx                                           |      1 |      0 |       0 |        1 |
| tests/test_dgeglu.py                                      | test_dgeglu                                                            |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward_autograd                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward_misaligned_storage_offset               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward_identical_dims_raise                    |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward_empty_diagonal                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward_use_gems_entry                          |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                  | test_accuracy_dim_arange                                               |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                  | test_accuracy_dim_arange_multi_dim                                     |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                  | test_accuracy_dim_arange_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                  | test_accuracy__dim_arange_error_behavior                               |      1 |      0 |       0 |        1 |
| tests/test_dreglu.py                                      | test_dreglu                                                            |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor                                               |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_views                                         |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_invalid_size                                  |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_negative_dimension_message                    |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_pin_memory_ignored                            |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_non_strided_layout_rejected                   |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dtype_matrix                              |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_resizes_mismatched_out                    |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_non_contiguous_gapped                     |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_transposed_view                           |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_complex_gapped                            |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_zero_size                                 |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_cpu                                       |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_cpu_non_contiguous                        |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_zero_tensor_rejected                      |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_requires_grad_rejected                    |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_meta                                      |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_negative_size                             |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_registered_dispatch_path                      |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_registered_dispatch_path                  |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dispatch_non_contiguous                   |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dispatch_complex                          |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dispatch_complex_non_contiguous           |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dispatch_zero_tensor_rejected             |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_downstream_dispatch                           |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_inplace_view_rejected                         |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dispatch_resize_growth                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward                         |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized                                            |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_memory_format                              |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_device_default_cpu                         |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_out_matches_reference                      |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_requires_quantized_dtype                   |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_rejects_string_memory_format               |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_registered_in_full_config                  |      1 |      0 |       0 |        1 |
| tests/test_erfc_backward.py                               | test_erfc_backward_bit_exact                                           |      1 |      0 |       0 |        1 |
| tests/test_erfc_backward.py                               | test_erfc_backward_autograd                                            |      1 |      0 |       0 |        1 |
| tests/test_erfc_backward.py                               | test_erfc_backward_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_erfc_backward.py                               | test_erfc_backward_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                 | test_exponential                                                       |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                 | test_exponential_moments                                               |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                 | test_exponential_far_left_tail                                         |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py  | test_accuracy_fake_quantize_per_channel_affine_cachemask               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py  | test_accuracy_fake_quantize_per_channel_affine_cachemask_half_to_even  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py  | test_accuracy_fake_quantize_per_channel_affine_cachemask_noncontiguous |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py  | test_accuracy_fake_quantize_per_channel_affine_cachemask_empty         |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout_                                            |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__identity                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__p_one_special_values                       |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__p_one_strided                              |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__empty_returns_input                        |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__invalid_probability                        |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__requires_two_dimensions                    |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal_                                           |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__wrap                                      |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__noncontiguous                             |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__wrap_rejects_out_of_bounds_strided_view            |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__non_float                                 |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__rejects_tensors_with_fewer_than_two_dims           |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__rejects_unequal_higher_dimensions                  |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                        | test_flip_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                        | test_flip_backward_empty_or_singleton                                  |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                        | test_flip                                                              |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                        | test_flip_with_non_dense_input                                         |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax                                                              |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_with_nan                                                     |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_range                                                        |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_nan_injection_grid                                           |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out_range                                                    |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out_strided                                                  |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_empty_and_zero_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_independent_views                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_views                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_special                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_rejected                            |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_zero_tails                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_interleaved_rows                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_batched_views                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_long_view                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_preflight                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_partial_update                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_grad                                |      1 |      0 |       0 |        1 |
| tests/test_full.py                                        | test_full                                                              |      1 |      0 |       0 |        1 |
| tests/test_full.py                                        | test_full_float64_preserves_scalar_bits                                |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_q_path                                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_kv_path                                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_combined                                                          |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                      | test_gather                                                            |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                      | test_gather_strided_index                                              |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                      | test_gather_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                        | test_gelu                                                              |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                        | test_gelu_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                        | test_gelu_                                                             |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_array                                                    |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_scalarint                                                |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_scalararray                                              |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_scalarrayint                                             |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_tensorarray                                              |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_tensorarrayint_promotion                                 |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_output_order_and_negative_dim                            |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_int_promotion                                            |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_quadratic_exactness                                      |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_error_paths                                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d.py                             | test_grid_sampler_3d                                                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d.py                             | test_grid_sampler_3d_varied_output_sizes                               |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d.py                             | test_grid_sampler_3d_explicit_autograd_rejection                       |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell                                                 |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_zero_sized                                      |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_invalid_input                                   |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_complex_rejected                                |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_autograd_graph                                  |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_keyword_arguments                               |      1 |      0 |       0 |        1 |
| tests/test_hardshrink_backward.py                         | test_hardshrink_backward_grad_input                                    |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type                         |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_dense_family            |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_sparse_family           |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_opaque                  |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_cross_family            |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bin_ct                                         |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bin_ct_with_range                              |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bin_ct_with_weight                             |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bin_ct_with_density                            |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bins_tensor                                    |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                   | test_accuracy_histogram_bins_tensor_nonuniform                         |      1 |      0 |       0 |        1 |
| tests/test_igamma_.py                                     | test_igamma_                                                           |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index                                                             |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_nonleading_adjacent_tensor_indices                          |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_with_none_basic_indexing                                    |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_with_none_and_tensor                                        |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_boolean_mask                                                |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_empty_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_1d_special_case                                             |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_error_empty_indices                                         |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_error_too_many_indices                                      |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_int32_offset_overflow                                       |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_large_strided_int32_offset                                  |      1 |      0 |       0 |        1 |
| tests/test_index.py                                       | test_index_noncontiguous_leading                                       |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_                                                     |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_duplicate_index_short_source                         |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_unique_index                                         |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_empty_index                                          |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce                                                      |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_noncontiguous_out_of_place                           |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_out_aliases_input                                    |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_empty_index_out_of_place                             |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_invalid_reduce                                       |      1 |      0 |       0 |        1 |
| tests/test_index_reduce.py                                | test_index_reduce_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_instance_norm.py                               | test_instance_norm                                                     |      1 |      0 |       0 |        1 |
| tests/test_instance_norm.py                               | test_instance_norm_running_var_recovery                                |      1 |      0 |       0 |        1 |
| tests/test_instance_norm.py                               | test_instance_norm_running_var_non_negative                            |      1 |      0 |       0 |        1 |
| tests/test_is_any_true.py                                 | test_is_any_true                                                       |      1 |      0 |       0 |        1 |
| tests/test_is_any_true.py                                 | test_is_any_true_arbitrary_rank                                        |      1 |      0 |       0 |        1 |
| tests/test_is_any_true.py                                 | test_is_any_true_scalar_and_expand                                     |      1 |      0 |       0 |        1 |
| tests/test_is_any_true.py                                 | test_is_any_true_invalid_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                    | test_isneginf                                                          |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                    | test_isneginf_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                      | test_kl_div                                                            |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                      | test_kl_div_zero_target                                                |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                      | test_kl_div_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                      | test_kl_div_functional                                                 |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_integral_exponent_boundaries                                |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_cpu_scalar_operand                                          |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_real_operands_complex_out                                   |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_lazy_conjugation                                            |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp                                                             |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_dtype_promotion                                             |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_zero_dim_promotion                                          |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_broadcast_noncontiguous_and_empty                           |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_complex                                                     |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_alias_resize_and_stride                                 |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_dtype_casting                                           |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_aliasing                                                |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_rejects_partial_overlap                                 |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_rejects_device_mismatch                                 |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_rejects_invalid_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_backward_int_exponent                                       |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_backward_float_exponent                                     |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_autograd_fallthrough_dispatch_registration                        |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                       | test_less_                                                             |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                       | test_less_scalar_                                                      |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                       | test_less__low_precision                                               |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                       | test_less_scalar__low_precision                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_dtype_and_public_api                               |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_integer_input_with_float_dtype                     |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_complex                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_noncontiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_scalar                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_special_values                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_invalid_dim                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                  | test_linalg_eig                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                  | test_linalg_eig_batched                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                               | test_linalg_inv_ex                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                               | test_linalg_inv_ex_singular                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                               | test_linalg_inv_ex_check_errors                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                          | test_linalg_lu_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                          | test_linalg_lu_backward_matches_native                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                          | test_linalg_lu_backward_single_factor                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                          | test_linalg_lu_backward_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                          | test_linalg_lu_backward_forward_unchanged                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                  | test_linalg_matrix_exp_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                  | test_linalg_matrix_exp_backward_batched                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                  | test_linalg_matrix_exp_backward_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                  | test_linalg_matrix_exp_backward_zero_grad_output                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                  | test_linalg_matrix_exp_backward_no_grad_input                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_batched                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_large                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_large_batched                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_rejects_complex                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_out_resizes_and_warns                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_out_rejects_unsafe_cast                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_out_noncontiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test_linalg_solve_ex                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test_linalg_solve_ex_batched                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_batched                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_left_false                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_vector_rhs                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_broadcast_batches                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_row_pivoting                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_singular                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_complex                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_dtype_mismatch                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_aux_outputs_usable                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_directions                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_vector_rhs                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_broadcast                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_formula                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_only_one_input                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_aux_not_differentiable                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_singular_input                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_grad_fn                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_non_contiguous                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_right_solve_two_swaps                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_rank4_broadcast                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                 | test_linalg_vector_norm_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                 | test_linalg_vector_norm_backward_extreme_values                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                 | test_linalg_vector_norm_backward_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_                                                              |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_large_inplace                                                 |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_noncontiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_unsupported_dtype_raises                                      |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_noncontiguous                        |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_special_values                       |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_outputs                              |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_reused_graph_unaligned_gradient      |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                  | test_logical_or                                                        |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                  | test_logical_or_                                                       |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                      | test_lshift_tensor_ranges                                              |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                      | test_lshift_negative_values                                            |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                      | test_lshift_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                      | test_lshift_scalar_ranges                                              |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                      | test_lshift_noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                      | test_ilshift_tensor_ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                      | test_ilshift_zero_dim_tensor_other                                     |      1 |      0 |       0 |        1 |
| tests/test_lshift.py                                      | test_lshift_output_overloads                                           |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                          | test_mH                                                                |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                          | test_mH_non_contiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                          | test_mH_complex                                                        |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                          | test_mH_write_through_view                                             |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                          | test_mH_1d_raises                                                      |      1 |      0 |       0 |        1 |
| tests/test_mH.py                                          | test_mH_0d_warns_and_conjugates                                        |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter                                           |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter_                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_masked_scatter_broadcasts_input                                   |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_masked_scatter_strided_inplace                                    |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_masked_scatter_boolean_tail_public                                |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter_empty                                     |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter_empty_                                    |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_masked_scatter_negative_views                                     |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_masked_scatter_first_tile_and_tail                                |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_masked_scatter_preserves_cpu_negative_dispatch                    |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_masked_scatter_exact_source_pair                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul_bias_activation.py                      | test_matmul_bias_activation                                            |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d_with_indices.py                     | test_max_pool1d_with_indices                                           |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum                                                           |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_cpu_scalar_operand                                        |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_cpu_scalar_precision                                      |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_rejects_non_scalar_cpu_operand                            |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_backward_ties                                             |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_backward_special_values                                   |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_backward_signed_zeros                                     |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_backward_single_sided                                     |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_backward_broadcast                                        |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_backward_expanded_grad                                    |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_backward_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_backward_mixed_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_backward_float64                                          |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                     | test_maximum_backward_empty_broadcast                                  |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_bad_shape                            |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_unsupported_dtype                    |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_bad_padding                          |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_bad_stride                           |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_bad_groups                           |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_bad_input_size                       |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_none_operand                         |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                | test_mkldnn_reorder_conv2d_weight_dense_operand                        |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis                                                          |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_int_dtype                                                |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_intlist_overload                                         |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_identity                                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_result_aliases_input                                     |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_non_contiguous_input                                     |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_empty_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_autograd                                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_out_of_range                                             |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_destination_out_of_range                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_length_mismatch                                          |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_repeated_axis                                            |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                    | test_moveaxis_0d_out_of_range                                          |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_formula_matches_aten_cpu          |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_strided_grad_output               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_odd_class_count                   |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_hinge_uses_input_dtype            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_target_patterns                   |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_noncontiguous                     |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_class_count                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_extra_reduction_values            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_special_values                    |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_empty_batch                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_scalar_grad_output                |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_half_dtypes                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_invalid_target_dtype              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_invalid_is_target_dtype           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_invalid_target_shape              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py             | test_multilabel_margin_loss_backward_invalid_reduction                 |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py              | test_ascend_registry_loads_native_only_exports_on_the_native_runtime   |      0 |      1 |       0 |        1 |
| TOTAL                                                     |                                                                        |    613 |      1 |     103 |      717 |
|                           filepath                            |                                function                                | passed | skipped | SUBTOTAL |
| ------------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_nan_to_num.py                                      | test_nan_to_num                                                        |      1 |       0 |        1 |
| tests/test_nansum_backward.py                                 | test_backward                                                          |      1 |       0 |        1 |
| tests/test_nansum_backward.py                                 | test_dispatch_and_compute                                              |      1 |       0 |        1 |
| tests/test_nansum_backward.py                                 | test_saved_hooks_and_fresh_data                                        |      1 |       0 |        1 |
| tests/test_nansum_backward.py                                 | test_nondefault_stream                                                 |      1 |       0 |        1 |
| tests/test_nansum_backward.py                                 | test_infinite_input_gradient                                           |      1 |       0 |        1 |
| tests/test_native_channel_shuffle.py                          | test_native_channel_shuffle                                            |      1 |       0 |        1 |
| tests/test_neg.py                                             | test_neg                                                               |      1 |       0 |        1 |
| tests/test_neg.py                                             | test_neg_                                                              |      1 |       0 |        1 |
| tests/test_neg.py                                             | test_neg_bf16_small_tensor                                             |      1 |       0 |        1 |
| tests/test_neg.py                                             | test_neg__bf16_small_tensor                                            |      1 |       0 |        1 |
| tests/test_neg.py                                             | test_neg_bf16_preserves_signed_zero                                    |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_3d                                      |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_2d                                      |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_sum_s                                   |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_cache_invalidation                      |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_ragged_idx                              |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_backward_3d                             |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_backward_zero_length                    |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_backward_ragged_idx                     |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                       | test_nested_from_padded_tensor_backward_needs_input_grad               |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_accuracy_nested_tensor_strides                                    |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_stored_noncontiguous                        |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_stored_transposed                           |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_empty_nested                                |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_scalar_nesting                              |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_cpu_nested                                  |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_non_nested_error                            |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_dispatch_stability                          |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                           | test_nested_tensor_strides_registered_on_autograd_key                  |      1 |       0 |        1 |
| tests/test_new_ones.py                                        | test_new_ones                                                          |      1 |       0 |        1 |
| tests/test_new_ones.py                                        | test_new_ones_different_size                                           |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_backward                                                          |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_dispatch_and_compute                                              |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_saved_hooks_and_fresh_data                                        |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_nondefault_stream                                                 |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_nll_saved_weight_version_check                                    |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_nll_loss2d_forward_preserves_weight_version_check                 |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_nll_loss2d_forward_zero_weight_mean_nan_contract                  |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_nll_loss2d_forward_all_ignored_index_contract                     |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_out_of_range_target_rejected_in_isolated_process                  |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_undefined_loss_gradient_and_contiguous_copy_fastpath              |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                     | test_byte_target                                                       |      1 |       0 |        1 |
| tests/test_nonzero_numpy.py                                   | test_nonzero_numpy                                                     |      1 |       0 |        1 |
| tests/test_nonzero_numpy.py                                   | test_nonzero_numpy_low_precision                                       |      1 |       0 |        1 |
| tests/test_normal_functional.py                               | test_normal_functional                                                 |      1 |       0 |        1 |
| tests/test_ones.py                                            | test_ones                                                              |      1 |       0 |        1 |
| tests/test_ones.py                                            | test_ones_empty                                                        |      1 |       0 |        1 |
| tests/test_outer.py                                           | test_outer                                                             |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_single                             |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_multi                              |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_infers_terminal_total_L            |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_empty_output                       |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_noncontiguous_dense                |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_float64_preserves_bits             |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_float16_preserves_bits             |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_validation                         |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py                  | test_padded_dense_to_jagged_forward_revalidates_mutated_offsets        |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_                                                    |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_default_params                                      |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_mean_std                                            |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_inplace_semantics                                   |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_empty                                               |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_batched_key                                         |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_stream_continuity                                   |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_large_offset                                        |      1 |       0 |        1 |
| tests/test_philox_normal_.py                                  | test_philox_normal_statistics                                          |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_partition                                           |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_partition_rejects_nonpositive_tiles                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_partition_rejects_nonpositive_max_grid              |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_codegen_config_balance_grid_defaults_off                          |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_codegen_config_accepts_balance_grid_opt_in                        |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_partition_covers_each_tile_once                     |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_generated_wrapper_source_and_runtime_partition      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_cache_isolation                                     |      1 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                  | test_balanced_grid_real_kernel_covers_non_power_of_two_tail            |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_backward                                                          |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_dispatch_and_compute                                              |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_saved_hooks_and_fresh_data                                        |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_nondefault_stream                                                 |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_polygamma_derivative_wide_positive_domain                         |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_negative_order_autograd_error_and_no_mutation                     |      1 |       0 |        1 |
| tests/test_polygamma_backward.py                              | test_higher_order_index_uses_compact_derivative_loop                   |      1 |       0 |        1 |
| tests/test_prod.py                                            | test_prod                                                              |      1 |       0 |        1 |
| tests/test_prod.py                                            | test_prod_dim_int                                                      |      1 |       0 |        1 |
| tests/test_prod.py                                            | test_prod_dim_multi_tile                                               |      1 |       0 |        1 |
| tests/test_prod.py                                            | test_reduction_integer_reductions                                      |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel                                              |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_last_axis                                    |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_extremes                                     |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_tie_cases                                    |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_round_trip                                   |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_float_zero_points                            |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_float_zero_points_tie_cases                  |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_float_zero_points_qscheme_differs            |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_out                                          |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_out_matches_aten_out                         |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_out_rejects_wrong_dtype                      |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_out_noncontiguous                            |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_non_float_input                      |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_float_zero_point_non_float_input     |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_bad_axis                             |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_cpu_qparams                          |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_multi_dim_qparams                    |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_short_qparams                        |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_integer_scales                       |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_unsupported_dtype                    |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_rejects_out_of_range_zero_point              |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_zero_point_error_matches_native              |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                            | test_quantize_per_channel_accepts_valid_zero_points                    |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg                                                           |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_                                                          |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_backward                                                  |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_backward_functional                                       |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_backward_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_backward_single_kernel                                    |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_spec_float                                                |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_spec_int_promote                                          |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg__spec                                                     |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_special_values                                            |      1 |       0 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_scalar_params                                             |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_                                                  |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_ignores_upstream                                  |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_results_are_independent                           |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_non_contiguous                                    |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_rejects_leaf                                      |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_rejects_leaf_view                                 |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_overloads                                         |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_multiple_inputs                                   |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_uses_triton_kernel                                |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_real_dispatch                                     |      1 |       0 |        1 |
| tests/test_random_backward_.py                                | test_random_backward_graph_reuse                                       |      1 |       0 |        1 |
| tests/test_reflection_pad1d_backward.py                       | test_reflection_pad1d_backward                                         |      1 |       0 |        1 |
| tests/test_relu6_.py                                          | test_relu6_                                                            |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward                                        |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_output_dtype_mismatch             |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_input_takes_input_options         |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor                                               |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_lazy_bits                                     |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_gradient                                      |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_invalid_shape                                 |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_tiled_copy                                    |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round                                                             |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_                                                            |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_out                                                         |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_low_precision                                               |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round__low_precision                                              |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_out_low_precision                                           |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_decimals                                                    |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_decimals_half_scaled_tie                                    |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_half_to_even                                                |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward                                                    |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward_registered_dispatch                                |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward_noncontiguous                                      |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward_single_kernel                                      |      1 |       0 |        1 |
| tests/test_rrelu_with_noise_backward.py                       | test_rrelu_with_noise_backward                                         |      1 |       0 |        1 |
| tests/test_safe_softmax.py                                    | test_safe_softmax                                                      |      1 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable.py | test_scaled_dot_product_fused_attention_overrideable                   |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_vjp                                                               |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_registered_forward_backward                                       |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_index_autograd                                                    |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_fresh_gradients                                          |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_current_stream_and_hooks                                 |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_saved_tensor_hook_layout                                 |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_vjp                                                |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_native_unsupported_gradient_shape                  |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_invalid_dim                                        |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_supplied_gradient                                         |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_repeated_destinations_vjp                                 |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_indices                                           |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_transposed_scatter_layout                                         |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_frozen_larger_source                                              |      1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_shape                                             |      1 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter                                                    |      1 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter_with_self_overlapping_input                        |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_vjp                                                               |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_sign_always_zero                                                  |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_registered_forward_backward                                       |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_pointwise_autograd                                                |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_prepared_fresh_gradients                                          |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_prepared_current_stream_and_hooks                                 |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_prepared_saved_tensor_hook_layout                                 |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_sign_gradient_is_independent_and_writable                         |      1 |       0 |        1 |
| tests/test_sign_backward.py                                   | test_sign_backward_does_not_retain_input_values                        |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh                                                              |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_large_values                                                 |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_                                                             |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_spec_float                                                   |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_spec_int_promote                                             |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh__spec                                                        |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_special_values                                               |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_scalar_params                                                |      1 |       0 |        1 |
| tests/test_sinh.py                                            | test_sinh_int_extreme_values                                           |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                            | test_slow_conv2d_backward                                              |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                            | test_slow_conv2d_backward_dispatches_to_gems                           |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                            | test_slow_conv2d_backward_output_mask_combinations                     |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                            | test_slow_conv2d_backward_float64_exact                                |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d                                             |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_bias                                        |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_strided_bias                                |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_output_padding_dilation                     |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_scalar_stride                               |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_wide_inner_row                                            |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax                                                           |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_out                                                       |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_out                                              |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward                                                  |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_split_reduction                                  |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_dim_and_empty                                    |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_consumes_forward_output                          |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_kernel_attribution                               |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_out_and_strided_grad                             |      1 |       0 |        1 |
| tests/test_softmax.py                                         | test_split_grid_limit                                                  |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward                                             |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_matches_native_autograd                     |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_broadcast                                   |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_large_vector_bias                           |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_needs_input_grad                            |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_zero_scalars                                |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_dispatch                                    |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_single_kernel_attribution                   |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_empty_pattern                               |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_inference_unchanged                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_backward                                 |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_backward_csc                             |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_backward_non_contiguous_values           |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_backward_needs_input_grad                |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_backward_dispatch_and_cpu_isolation      |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_backward.py               | test_sparse_compressed_tensor_infer_size_cpu_indices                   |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum                                                    |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_keeps_layout_not_values                            |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_explicit_zeros                                     |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_empty_input                                        |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_dtype                                              |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_unsorted_columns                                   |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_out                                                |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                                  | test_sparse_csr_sum_rejects_bad_request                                |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward                                    |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_output_mask                        |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_empty_rows                         |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_large_n                            |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_rejects_strided_self               |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_rejects_shape_mismatch             |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_rejects_unknown_reduce             |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_rejects_prod                       |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_sparse_mm_reduce_impl_backward_strided_inputs                     |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                  | test_dispatch_reaches_gems_impl                                        |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_tile.py                     | test_sparse_semi_structured_tile                                       |      1 |       0 |        1 |
| tests/test_special_bessel_j1.py                               | test_special_bessel_j1                                                 |      1 |       0 |        1 |
| tests/test_special_bessel_j1.py                               | test_special_bessel_j1_small_int                                       |      1 |       0 |        1 |
| tests/test_special_entr.py                                    | test_special_entr                                                      |      1 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc                                                  |      1 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_boundary_x_zero                                  |      1 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_boundary_a_one                                   |      1 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_boundary_large_x                                 |      1 |       0 |        1 |
| tests/test_special_gammainc.py                                | test_special_gammainc_broadcast                                        |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_backward                                               |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_backward_strides                                       |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_backward_edges                                         |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_backward_negative_views                                |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_double_backward                                        |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_forward_only_override                                  |      1 |       0 |        1 |
| tests/test_special_i1_backward.py                             | test_special_i1_backward_fp64                                          |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                               | test_special_logsumexp                                                 |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                               | test_special_logsumexp_multi_dim                                       |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                               | test_special_logsumexp_single_element                                  |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                               | test_special_logsumexp_large_values                                    |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                               | test_special_logsumexp_negative_large_values                           |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                               | test_special_logsumexp_all_negative_inf                                |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                               | test_special_logsumexp_zeros                                           |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                               | test_special_logsumexp_extreme_mixed                                   |      1 |       0 |        1 |
| tests/test_special_round.py                                   | test_special_round                                                     |      1 |       0 |        1 |
| tests/test_special_round.py                                   | test_special_round_out                                                 |      1 |       0 |        1 |
| tests/test_special_round.py                                   | test_special_round_midpoints                                           |      1 |       0 |        1 |
| tests/test_special_round.py                                   | test_special_round_decimals                                            |      1 |       0 |        1 |
| tests/test_special_round.py                                   | test_special_round_out_decimals                                        |      1 |       0 |        1 |
| tests/test_special_softmax.py                                 | test_special_softmax                                                   |      1 |       0 |        1 |
| tests/test_special_softmax.py                                 | test_special_softmax_with_dtype                                        |      1 |       0 |        1 |
| tests/test_split_copy.py                                      | test_accuracy_split_copy                                               |      1 |       0 |        1 |
| tests/test_split_copy.py                                      | test_accuracy_split_copy_noncontiguous_input                           |      1 |       0 |        1 |
| tests/test_split_copy.py                                      | test_accuracy_split_copy_strided_input                                 |      1 |       0 |        1 |
| tests/test_split_copy.py                                      | test_accuracy_split_copy_high_rank_noncontiguous                       |      1 |       0 |        1 |
| tests/test_split_copy.py                                      | test_accuracy_split_copy_broadcast_input                               |      1 |       0 |        1 |
| tests/test_split_copy.py                                      | test_accuracy_split_copy_storage_offset                                |      1 |       0 |        1 |
| tests/test_split_copy.py                                      | test_accuracy_split_copy_independent_storage                           |      1 |       0 |        1 |
| tests/test_split_copy.py                                      | test_accuracy_split_copy_tail_chunk                                    |      1 |       0 |        1 |
| tests/test_split_copy.py                                      | test_accuracy_split_copy_error_paths                                   |      1 |       0 |        1 |
| tests/test_squeeze_copy.py                                    | test_squeeze_copy                                                      |      1 |       0 |        1 |
| tests/test_std_backward.py                                    | test_std_backward                                                      |      1 |       0 |        1 |
| tests/test_std_backward.py                                    | test_std_backward_dim                                                  |      1 |       0 |        1 |
| tests/test_std_backward.py                                    | test_std_backward_dispatch                                             |      1 |       0 |        1 |
| tests/test_std_backward.py                                    | test_std_backward_complex                                              |      1 |       0 |        1 |
| tests/test_std_backward.py                                    | test_std_backward_cpu_scope                                            |      1 |       0 |        1 |
| tests/test_sum_backward.py                                    | test_sum_backward                                                      |      1 |       0 |        1 |
| tests/test_sum_backward.py                                    | test_sum_backward_zero_grad                                            |      1 |       0 |        1 |
| tests/test_sum_backward.py                                    | test_sum_backward_dtype                                                |      1 |       0 |        1 |
| tests/test_sum_backward.py                                    | test_sum_backward_dispatch                                             |      1 |       0 |        1 |
| tests/test_sum_backward.py                                    | test_sum_backward_scalar_dispatch                                      |      1 |       0 |        1 |
| tests/test_sum_backward.py                                    | test_sum_backward_invalid_dim                                          |      1 |       0 |        1 |
| tests/test_sum_backward.py                                    | test_sum_backward_cpu_scope                                            |      1 |       0 |        1 |
| tests/test_sym_size.py                                        | test_sym_size                                                          |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                                      | test_te_rmsnorm_fwd                                                    |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                                      | test_te_rmsnorm_fwd_n1                                                 |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                                      | test_te_rmsnorm_bwd                                                    |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py                            | test_thnn_fused_lstm_cell                                              |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py                            | test_thnn_fused_lstm_cell_with_bias                                    |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_dense_layout                                    |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_cross_dtype_cast                                |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_ignores_input_metadata                          |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_grad_view                                       |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_cast_boundaries                                 |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_special_values                                  |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_backward                                        |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_sparse_input                                    |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_sparse_uncoalesced                              |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_sparse_empty_domain                             |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_sparse_compressed                               |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_masked_grad_integer                             |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_masked_grad_dense_input                         |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_rejects_non_tensor_grad                         |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                               | test_to_dense_backward_rejects_invalid_masked_grad                     |      1 |       0 |        1 |
| tests/test_trace_backward.py                                  | test_trace_backward                                                    |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                       | test_triangular_solve_backward                                         |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                       | test_triangular_solve_backward_transpose                               |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                       | test_triangular_solve_backward_unitriangular                           |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                       | test_triangular_solve_backward_single_output                           |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                       | test_triangular_solve_backward_autograd_path                           |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                       | test_triangular_solve_backward_zero_clone_grad                         |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                       | test_triangular_solve_backward_noncontiguous                           |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                       | test_triangular_solve_backward_rejects_nonsquare                       |      1 |       0 |        1 |
| tests/test_true_divide.py                                     | test_true_divide                                                       |      1 |       0 |        1 |
| tests/test_true_divide.py                                     | test_true_divide_broadcast_singleton_axis                              |      1 |       0 |        1 |
| tests/test_true_divide.py                                     | test_true_divide_inplace_router_normalization                          |      1 |       0 |        1 |
| tests/test_true_divide.py                                     | test_true_divide_                                                      |      1 |       0 |        1 |
| tests/test_true_divide.py                                     | test_true_divide_out                                                   |      1 |       0 |        1 |
| tests/test_true_divide.py                                     | test_true_divide_tensor_scalar                                         |      1 |       0 |        1 |
| tests/test_true_divide.py                                     | test_true_divide_tensor_scalar_                                        |      1 |       0 |        1 |
| tests/test_true_divide.py                                     | test_true_divide_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_true_divide.py                                     | test_true_divide_tensor_dispatch                                       |      1 |       0 |        1 |
| tests/test_true_divide.py                                     | test_true_divide_tensor_inplace_dispatch                               |      1 |       0 |        1 |
| tests/test_unfold_copy.py                                     | test_unfold_copy                                                       |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                          | test_unique_dim_consecutive_int                                        |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                          | test_unique_dim_consecutive_float                                      |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                          | test_unique_dim_consecutive_edge                                       |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                          | test_unique_dim_consecutive_wide_rows                                  |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py     | test_vjp                                                               |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py     | test_registered_forward_backward                                       |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py     | test_masked_broadcast                                                  |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py     | test_index_autograd                                                    |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py     | test_prepared_fresh_gradients                                          |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py     | test_prepared_current_stream_and_hooks                                 |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py     | test_prepared_saved_tensor_hook_layout                                 |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py     | test_negative_indices_value_gradients                                  |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward                                      |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_grad_input                           |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_edges                                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_grad_input_resize                    |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_grad_input_errors                    |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_invalid                              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_scale_contract                       |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_deterministic                        |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_clamped_scale_cpu_reference          |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_grad_input_channels_last             |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_channels_last_cache_reuse            |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_grad_input_channels_last_cache_reuse |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_fp64_opmath                          |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_nonfinite_cpu_reference              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_extreme_positive_scales              |      1 |       0 |        1 |
| tests/test_upsample_nearest3d.py                              | test_upsample_nearest3d                                                |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d.py                            | test_upsample_trilinear3d                                              |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py                 | test_validate_sparse_csr_tensor_args                                   |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py                 | test_validate_sparse_csr_tensor_args_invalid_indices                   |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py                 | test_validate_sparse_csr_tensor_args_batched_invalid_indices           |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py                 | test_validate_sparse_csr_tensor_args_zero_rows_nonzero_nnz             |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py                 | test_validate_sparse_csr_tensor_args_zero_rows_invalid_bounds          |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py                 | test_validate_sparse_csr_tensor_args_int32_overflow                    |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py                 | test_validate_sparse_csr_tensor_args_meta                              |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py                 | test_validate_sparse_csr_tensor_args_invalid_metadata                  |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py                 | test_validate_sparse_csr_tensor_args_dispatch                          |      1 |       0 |        1 |
| tests/test_var_mean.py                                        | test_var_mean                                                          |      1 |       0 |        1 |
| tests/test_var_mean.py                                        | test_operator_contract_var_mean_partial_precision                      |      1 |       0 |        1 |
| tests/test_var_mean.py                                        | test_var_mean_large_partial_precision_and_gradient                     |      1 |       0 |        1 |
| tests/test_var_mean.py                                        | test_var_mean_backward_centered_partial_coordinates                    |      1 |       0 |        1 |
| tests/test_var_mean.py                                        | test_var_mean_backward_short_center_zero_offset                        |      1 |       0 |        1 |
| tests/test_var_mean.py                                        | test_operator_contract_var_mean_strided_fp64                           |      1 |       0 |        1 |
| tests/test_var_mean.py                                        | test_var_mean_welford_empty_partial_identity                           |      1 |       0 |        1 |
| tests/test_var_mean.py                                        | test_operator_contract_var_mean_empty_and_scalar                       |      1 |       0 |        1 |
| tests/test_var_mean.py                                        | test_var_mean_normalizes_dims                                          |      1 |       0 |        1 |
| tests/test_var_mean.py                                        | test_var_mean_host_rejects_invalid_dims                                |      1 |       0 |        1 |
| tests/test_var_mean.py                                        | test_var_mean_host_rejects_unsupported_dtype                           |      1 |       0 |        1 |
| tests/test_view_copy.py                                       | test_view_copy                                                         |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_broadcast                                          |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_large_reduction                                    |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward                                                    |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_closed_form                                        |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_all_true_or_false                                  |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_stride_zero_grad                                   |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_zero_grad                                          |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_empty                                              |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_rejects_non_bool_condition                         |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_inplace_operand                                    |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_forward_backward_reaches_gems                               |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_forward_only_condition_has_no_grad                          |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_keeps_cpu_autograd                                 |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_same_shape_stride_zero_operand_values              |      1 |       0 |        1 |
| tests/test_where_backward.py                                  | test_where_backward_transposed_operand_values                          |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero                                                              |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero_                                                             |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero_out                                                          |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero__non_contiguous_view                                         |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero_is_functional                                                |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero_out_resizes_and_preserves_strided_storage                    |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero__int64_column_slice                                          |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero__float32_multi_column_slice                                  |      1 |       0 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_special_values                                   |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_storage_offset                                   |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_fallback                                         |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_scalar_delegates                                 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_metadata_delegates                               |      0 |       1 |        1 |
| tests/test_prod.py                                            | test_integer_product_override_non_inner                                |      0 |       1 |        1 |
| tests/test_rad2deg.py                                         | test_rad2deg_spec_fp8                                                  |      0 |       1 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_multi_device                                  |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8_weight_updates                                 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8_encodings                                      |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8                                                |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8_mthreads_shapes                                |      0 |       1 |        1 |
| tests/test_round.py                                           | test_round_fp8                                                         |      0 |       1 |        1 |
| tests/test_round.py                                           | test_round__fp8                                                        |      0 |       1 |        1 |
| tests/test_round.py                                           | test_round_out_fp8                                                     |      0 |       1 |        1 |
| tests/test_round.py                                           | test_round_decimals_aten_overload                                      |      0 |       1 |        1 |
| tests/test_sign_backward.py                                   | test_backward_input_device_guard                                       |      0 |       1 |        1 |
| tests/test_sinh.py                                            | test_sinh_spec_fp8                                                     |      0 |       1 |        1 |
| tests/test_softmax.py                                         | test_softmax_backward_half_to_float                                    |      0 |       1 |        1 |
| tests/test_softmax.py                                         | test_hopper_single_tail                                                |      0 |       1 |        1 |
| tests/test_sparse_addmm_backward.py                           | test_sparse_addmm_backward_expanded_grad                               |      0 |       1 |        1 |
| tests/test_special_bessel_j1.py                               | test_special_bessel_j1_rejects_fp8                                     |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                                      | test_te_rmsnorm_fwd_vs_te                                              |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                                      | test_te_rmsnorm_bwd_vs_te                                              |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py                    | test_upsample_bilinear2d_backward_unsupported_fp64                     |      0 |       1 |        1 |
| TOTAL                                                         |                                                                        |    415 |      25 |      440 |
