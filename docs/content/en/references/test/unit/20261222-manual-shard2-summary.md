|                         filepath                          |                               function                               | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------------------- | -------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_row_mask_hint.py                      | tests/ppu/test_gemm_row_mask_hint.py                                 |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                       | test_acosh__fp8                                                      |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_reduction_limits                                            |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_scalar_and_tail_accuracy                                    |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_grid_stride_accuracy                                        |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_stage_one_every_tile_accuracy                               |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_stage_two_multitile_accuracy                                |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_real_core_dim_and_ub_limits                                 |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_noncontiguous_accuracy                                      |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_empty_identity_without_launch                               |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_floating_truth_accuracy                                     |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_dim_and_dims_exact_accuracy                                 |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_dim_nested_loops_accuracy                                   |      0 |      0 |       1 |        1 |
| tests/test_all.py                                         | test_all_dim_tail_masks_review                                       |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                      | test_arccos_range_fp8                                                |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                      | test_arccos_special_values_fp8                                       |      0 |      0 |       1 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_fp8_rejects                                             |      0 |      0 |       1 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli_ascend_dynamic                                        |      0 |      0 |       1 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli_ascend_strides_and_generator                          |      0 |      0 |       1 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli_ascend_inplace_view                                   |      0 |      0 |       1 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli_ascend_large_stream                                   |      0 |      0 |       1 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli_ascend_negative_views                                 |      0 |      0 |       1 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli_ascend_reject_before_write                            |      0 |      0 |       1 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli_ascend_zero_gradient                                  |      0 |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized_dynamic_prefix                         |      0 |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized_strided_prefix                         |      0 |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized_quantization_boundaries                |      0 |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized_special_values                         |      0 |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized_multi_wave                             |      0 |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized_invalid_prefix                         |      0 |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized_expanded_storage                       |      0 |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized_negative_view                          |      0 |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized_grad_input                             |      0 |      0 |       1 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized_dispatch                               |      0 |      0 |       1 |        1 |
| tests/test_convolution.py                                 | test_convolution_ascend_large_grid                                   |      0 |      0 |       1 |        1 |
| tests/test_convolution.py                                 | test_convolution_ascend_grouped_channel_tiles                        |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_functional_float8                                          |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_contiguous_boundaries_exact                                |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_empty_exact                                                |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_noncontiguous_source_exact                                 |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_noncontiguous_destination_exact                            |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_dtype_conversion_matches_cpu                               |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_broadcast_sources_exact                                    |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_unaligned_storage_offset_exact                             |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_preserves_special_values_exact                             |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_across_devices_exact                                       |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_across_devices_is_refused_when_re_entered                  |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_identical_alias_is_a_no_op                                 |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_functional_shapes_exact                                    |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_functional_strided_template_exact                          |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_functional_cross_dtype_exact                               |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_splits_when_wider_than_pointwise_can_index                 |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_flat_grid_never_exceeds_core_dim                                |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_capped_grid_covers_every_tile                              |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_flat_kernel_offset_widths_agree                                 |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_real_large_input_exact                                     |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_ascend_review_lazy_bits                                    |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_ascend_review_overlap                                      |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_ascend_review_lazy_same_storage                            |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                        | test_copy_ascend_review_component_capped_offsets                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_kl3_registration                                 |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_kl3_repeated_labels                              |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_kl3_empty_rows                                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_kl3_target_views                                 |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_kl3_transposed                                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_kl3_buffer_limits                                |      0 |      0 |       1 |        1 |
| tests/test_div.py                                         | test_div_scalar__low_precision                                       |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine_transposed           |      0 |      0 |       1 |        1 |
| tests/test_fmod_.py                                       | test_fmod__range_fp8                                                 |      0 |      0 |       1 |        1 |
| tests/test_fmod_.py                                       | test_fmod__bool_rejects                                              |      0 |      0 |       1 |        1 |
| tests/test_fmod_.py                                       | test_fmod_tensor__range_fp8                                          |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_issue_precision                                     |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_long_vector_layouts                                 |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_long_vector_cancellation                            |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_zero_alpha_ignores_nonfinite_inputs                 |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_long_vector_out_alias                               |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_long_vector_zero_strides                            |      0 |      0 |       1 |        1 |
| tests/test_less_.py                                       | test_less__fp8_rejected                                              |      0 |      0 |       1 |        1 |
| tests/test_logical_not.py                                 | test_logical_not__float8                                             |      0 |      0 |       1 |        1 |
| tests/test_long_kthvalue.py                               | test_long_kthvalue                                                   |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py                | test_index_put_large_paged_stride_and_graph                          |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py                | test_index_put_transposed_and_accumulate                             |      0 |      0 |       1 |        1 |
| tests/core/test_benchmark_recording.py                    | test_supported_timings_survive_partial_skips                         |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_later_parameter_cannot_hide_failure                             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_teardown_failure_overrides_successful_call                      |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_all_skipped_parameters_remain_skipped                           |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_reference_only_reporting_is_unchanged                           |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_recording_disabled_leaves_results_untouched                     |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_preserves_values_and_metadata                        |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_observes_view_values_without_mutation                |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_changed_values                               |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_shape                                  |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_dtype                                  |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_device                                 |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_allows_host_only_contracts                           |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_replay_uses_fixed_retry_count                   |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_vendor_backend_uses_graph_replay                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_unsupported_replay_falls_back_to_event          |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss_backward.py                          | test__ctc_loss_backward_accuracy                                     |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss_backward.py                          | test__ctc_loss_backward_zero_infinity                                |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss_backward.py                          | test__ctc_loss_backward_tensor_overload                              |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss_backward.py                          | test__ctc_loss_backward_out                                          |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss_backward.py                          | test__ctc_loss_backward_out_resize                                   |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_                                                 |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_default_params                                   |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_inplace_semantics                                |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_value_range                                      |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_batched_key                                      |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_stream_continuity                                |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                            | test_philox_uniform_large_offset                                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_value_range                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_dim                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_structure                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_special_values                |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_out                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_rejects_dtype                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_rejects_dim                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_rejects_dense_input           |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test__sparse_log_softmax_backward_data_rejects_mixed_dtype           |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py           | test_sparse_log_softmax_backward_data_dispatch                       |      1 |      0 |       0 |        1 |
| tests/test__transformer_encoder_layer_fwd.py              | test__transformer_encoder_layer_fwd                                  |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh                                                           |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_int_promote                                               |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_                                                          |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh__integer_rejects                                          |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_strided                                           |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_registered_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_special_values                                   |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_noncontiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_fused_kernel_count                               |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_backward_                                                 |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_backward_registered_dispatch                      |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_backward_special_values                           |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_backward_noncontiguous                            |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_rejects_leaf_without_writing                      |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_rejects_expanded_write                            |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_version                                           |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_backward_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_fused_forward_kernel_count                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                       | test_acosh_inplace_backward_fused_kernel_count                       |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d_backward.py                | test_adaptive_max_pool2d_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_addbmm_.py                                     | test_accuracy_addbmm_                                                |      1 |      0 |       0 |        1 |
| tests/test_addmv_.py                                      | test_addmv_                                                          |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all                                                             |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_dim                                                         |      1 |      0 |       0 |        1 |
| tests/test_all.py                                         | test_all_dims                                                        |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale_                                               |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale__growth_walk                                   |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale__backoff_then_recover                          |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale__intervals                                     |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos                                                          |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_                                                         |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_byte_promote                                             |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos__integer_rejects                                         |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_range                                                    |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_int_promote                                              |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_noncontig                                                |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_special_values                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_zero_size                                                |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh                                                         |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_                                                        |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_byte_promote                                            |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_range                                                   |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_int_promote                                             |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_broadcast                                               |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_noncontig                                               |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_zero_size                                               |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py              | test_ascend_only_uses_the_native_raw_stream_for_native_torch_npu     |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py              | test_ascend_registry_loads_native_only_exports_on_the_native_runtime |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2                                                           |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_integer_rejects                                       |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_range                                                     |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_integer                                                   |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_all_integer                                               |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_boundary_values                                           |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_zero_size                                                 |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_zero_size                                             |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_complex                                     |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_zero_dim                                    |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_one_dim                                     |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_two_dim_identity                            |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_high_rank_identity                          |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_alias_semantics                             |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_dtype_neutrality                            |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_zero_sized                                  |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_dispatch_stability                          |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_.py                                    | test_baddbmm_                                                        |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py         | test_batch_norm_gather_stats_with_counts                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli_                                                      |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli_various_p                                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                   | test_bernoulli                                                       |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py            | test_binary_cross_entropy_with_logits                                |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py            | test_binary_cross_entropy_with_logits_mean                           |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py            | test_binary_cross_entropy_with_logits_sum                            |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py            | test_binary_cross_entropy_with_logits_weight                         |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py            | test_binary_cross_entropy_with_logits_pos_weight                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                         | test_bitwise_left_shift_                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                         | test_bitwise_left_shift__shapes                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                         | test_bitwise_left_shift__ranges                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                         | test_bitwise_left_shift__counts                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                         | test_bitwise_left_shift__broadcast                                   |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                         | test_bitwise_left_shift__bools                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                   | test_bitwise_xor_scalar_tensor                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                   | test_bitwise_xor_scalar_tensor_extremes                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                   | test_bitwise_xor_scalar_tensor_bounds                                |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                   | test_bucketize                                                       |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                   | test_bucketize_right                                                 |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                   | test_bucketize_int32                                                 |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                   | test_bucketize_boundary_cases                                        |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                   | test_bucketize_noncontiguous_input                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Int.py                                    | test_cast_Int                                                        |      1 |      0 |       0 |        1 |
| tests/test_cast_Int.py                                    | test_cast_Int_strided                                                |      1 |      0 |       0 |        1 |
| tests/test_cast_Int.py                                    | test_cast_Int_dense_extra                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Int.py                                    | test_cast_Int_sparse_coo                                             |      1 |      0 |       0 |        1 |
| tests/test_cast_Int.py                                    | test_cast_Int_sparse_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_csc                                  |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_csc_batched                          |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_bsc                                  |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_strided_ccol_1d                      |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_strided_ccol_multi_dim               |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_empty                                |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_zero_columns                         |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_input_not_mutated                    |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_rejects_non_column_compressed        |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_coo_falls_through_to_native          |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_dtype_of_index_storage               |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_dispatch_stability                   |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_out_device_mismatch                  |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_out_writes_and_returns_out           |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_out_resizes                          |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_out_dtype_mismatch                   |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                           | test_accuracy_ccol_indices_copy_out_rejects_non_column_compressed    |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul                                                    |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_out                                                |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_nan_inf                                            |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_empty_list                                 |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_non_tensor                                 |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_1d_matrix                                  |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_3d_tensor                                  |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_mismatched_dims                            |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_rejects_int_dtype                                  |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                | test_chain_matmul_out_rejects_wrong_dtype                            |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized                                        |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_optimized.py                    | test_choose_qparams_optimized_constant_input                         |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                   | test_clamp_min                                                       |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                   | test_clamp_min_                                                      |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                  | test_coalesced_                                                      |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                  | test_coalesced__toggle                                               |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                  | test_coalesced__invalid_layout                                       |      1 |      0 |       0 |        1 |
| tests/test_concat_and_cache_mla.py                        | test_concat_and_cache_mla                                            |      1 |      0 |       0 |        1 |
| tests/test_contiguous.py                                  | test_accuracy_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                    | test_conv_tbc                                                        |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                    | test_conv_tbc_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution                                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_empty_batch                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_noncontiguous_input                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_noncontiguous_weight                                |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_spatial_rank                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_depthwise                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_transposed                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_bias_is_optional                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_non_positive_groups                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_input_channel_mismatch                              |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_groups_do_not_divide_channels                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_empty_weight                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_bias_shape_mismatch                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_rank_mismatch                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_non_positive_stride                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_non_positive_dilation                               |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_negative_padding                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_output_padding_too_large                            |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_kernel_larger_than_padded_input                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_dilated_kernel_larger_than_input                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_rejects_complex                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                 | test_convolution_autograd_input_is_detached                          |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_same_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_singleton_nonunit_stride                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_flat_grid_cap_stays_in_bounds                              |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_dtype_fallback                                     |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_float8_e8m0fnu                                     |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_float8_e8m0fnu_to_float32                          |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_inplace_mixed_dtype_triton                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_functional_same_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                        | test_copy_functional_broadcast                                       |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                        | test_cosh                                                            |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                        | test_cosh_                                                           |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                        | test_cosh_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                        | test_cosh_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                        | test_cosh_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                        | test_cosh_even_property                                              |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                        | test_cosh_noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                | test_crow_indices                                                    |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                | test_crow_indices_bsr                                                |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                | test_crow_indices_batched                                            |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                | test_crow_indices_int32_buffer                                       |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                | test_crow_indices_alias_and_mutation                                 |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                | test_crow_indices_dispatch_stability                                 |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                | test_crow_indices_dispatch_sentinel                                  |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                | test_crow_indices_unsupported_layout_raises                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_layout                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_fp64_inference_variance                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_out                                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_constant_running_var                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_adversarial                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_invalid                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_autograd_after_registration                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_singleton                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_parameter_shape                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_fused_boundary                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_out_invalid                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_out_registered                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_singleton_stride                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_out_inference_placeholders                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_fast_path_boundaries                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                            | test_cudnn_batch_norm_out_fast_path                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_forward                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_varying_lengths                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_padded_steps                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_empty_target                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_autograd                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_weighted_grad                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_tensor_lengths                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_validation_on_both_paths                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_invalid_target_layout                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_invalid_blank                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_dispatch_overloads                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_out_reuses_registered_default                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_native_autograd_scales_by_batch                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_zero_infinity                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_infeasible_alignment                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_empty_input                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_empty_axis_rejected                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_invalid_targets                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                              | test_cudnn_ctc_loss_deterministic                                    |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                               | test_cummin_helper                                                   |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                               | test_cummin_helper_with_nan                                          |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                               | test_cummin_helper_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                   | test_dense_dim_strided                                               |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                   | test_dense_dim_sparse_coo                                            |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                   | test_dense_dim_sparse_compressed                                     |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                   | test_dense_dim_matches_reference_table                               |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                   | test_dense_dim_disjoint_from_native_neighbors                        |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                         | test_diag_embed_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                         | test_diag_embed_backward_bridge                                      |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                         | test_diag_embed_backward_use_gems_entry                              |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                            | test_digamma_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                            | test_digamma_backward_functional                                     |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                            | test_digamma_backward_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                            | test_digamma_backward_negative_input                                 |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                            | test_digamma_backward_igamma_precision                               |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                            | test_digamma_backward_use_gems_entry                                 |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_true_divide_inplace_strided_storage                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_tensor_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_tensor_tensor_                                              |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_tensor_mode_float                                           |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_tensor_mode_int                                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_tensor_mode_float_                                          |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_tensor_mode_int_                                            |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_scalar_mode_float                                           |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_scalar_mode_int                                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_scalar_mode_float_                                          |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_scalar_mode_int_                                            |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_tensor_scalar                                               |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_tensor_scalar_                                              |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_scalar_                                                     |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_scalar_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_scalar_scalar                                               |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_complex_complex                                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_complex_float_tensor                                        |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_tensor_int                                                  |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_complex_int_scalar                                          |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_out_tensor_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_out_tensor_scalar                                           |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_out_scalar_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_mode_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_mode_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_mode_tensor_                                                |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_mode_scalar_                                                |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_tensor_low_precision                                        |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_scalar_low_precision                                        |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_scalar_value_ranges                                         |      1 |      0 |       0 |        1 |
| tests/test_div.py                                         | test_div_scalar_low_precision_value_ranges                           |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack                                                          |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack_int_bool                                                 |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack_zero_sized                                               |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack_element_order                                            |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack_nan_inf                                                  |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack_mixed_dtype_promotion                                    |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack_mixed_real_complex                                       |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack_rejects_mismatched_shapes                                |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack_rejects_empty_list                                       |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack_rejects_non_tensor                                       |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                      | test_dstack_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_elu_backward_out.py                            | test_elu_backward_out                                                |      1 |      0 |       0 |        1 |
| tests/test_elu_backward_out.py                            | test_elu_backward_out_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                   | test_embedding_renorm_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                   | test_embedding_renorm_backward_use_gems_entry                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                   | test_embedding_renorm_backward_general_p_and_duplicates              |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                   | test_embedding_renorm_backward_renorm_bridge                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                   | test_embedding_renorm_backward_fused_threshold_and_noncontiguous     |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                   | test_embedding_renorm_backward_autograd_bridge_threshold             |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq                                                              |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_integer_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar_integer_precision                                     |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar_float_scalar                                          |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_range                                                        |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar_wrapped_number                                        |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward_broadcast                               |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward_empty                                   |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward_non_contiguous                          |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward_zero_distance                           |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward_batched                                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine                      |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine_grad_factor          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine                        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_tensor_qparams         |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_half_to_even           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_noncontiguous          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_empty                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_fake_quantize_per_tensor_affine_invalid_qparams                 |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward_dtype_sweep                                    |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward_matches_irfft_autograd                         |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward_tensor_dim                                     |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward_odd_n                                          |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward_rejects_complex_input                          |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward_rejects_bad_norm                               |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward_rejects_bad_dim                                |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward_large_n_int64                                  |      1 |      0 |       0 |        1 |
| tests/test_fft_c2r_backward.py                            | test_fft_c2r_backward_quick                                          |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                        | test_fix_                                                            |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                        | test_fix__byte                                                       |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                        | test_fix__range                                                      |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                        | test_fix__integer_identity                                           |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                        | test_fix__special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                        | test_fix__infinite_values                                            |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                        | test_fix__noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                        | test_fix__empty_and_zero_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor                                       |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor_noncontiguous_and_special_values      |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_scalar                                       |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_scalar_tensor                                       |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor_out                                   |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_scalar_out                                   |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_scalar_tensor_out                                   |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor_out_noncontiguous                     |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_out_rejects_non_double_output                       |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod_                                                           |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod__byte                                                      |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod__byte_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod__range_tt                                                  |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod__range_scalar                                              |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod__scalar_params                                             |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod__int_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod__int_scalar_params                                         |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod__broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod__noncontig                                                 |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod__zero_size                                                 |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod_tensor__range                                              |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod_tensor__int_range                                          |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod_tensor__noncontig                                          |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod_tensor__broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod_tensor__int_zero_size                                      |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                       | test_fmod_tensor__bool_rejects                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_operator_markers_are_declared                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_float                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_int                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_bool                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_complex                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_rejects_unsupported_dtype                |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_list_lengths                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_mixed_shapes                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_empty_and_zero_dim                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_mixed_dtypes                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_layouts                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_inplace                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_inplace_writes_through_views             |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_inplace_rejects_overlap                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_inplace_rejects_promotion                |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_error_parity                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_out_overload                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_foreach_unary_registration_is_live                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_foreach_unary_launch_count_is_independent_of_list_length        |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_foreach_unary_launch_count_scales_with_dtype_groups             |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_foreach_unary_launch_count_with_heterogeneous_numel             |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_unary_complex_large                            |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                               | test_accuracy_foreach_abs_complex_large                              |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                              | test_frobenius_norm                                                  |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                              | test_frobenius_norm_zero_size                                        |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                              | test_frobenius_norm_duplicate_dim                                    |      1 |      0 |       0 |        1 |
| tests/test_fused_add_rms_norm.py                          | test_fused_add_rms_norm                                              |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy                                                  |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy_int                                              |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy_noncontiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy_out                                              |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy_high_rank                                        |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy_out_high_rank                                    |      1 |      0 |       0 |        1 |
| tests/test_geglu.py                                       | test_geglu                                                           |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                                     | test_glu_jvp                                                         |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                                     | test_glu_jvp_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_grid_sampler_2d_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_accuracy_grid_sampler_2d_backward_grad_input_only               |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_accuracy_grid_sampler_2d_backward_grad_grid_only                |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_grid_sampler_2d_backward_out_of_range_grid                      |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_grid_sampler_2d_backward_bicubic_raises                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_grid_sampler_2d_backward_reflection_boundaries                  |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                         | test_gru                                                             |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                         | test_gru_data                                                        |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                  | test_hardshrink                                                      |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                  | test_hardshrink_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_backward.py                           | test_hardtanh_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_histc_backward.py                              | test_histc_nondifferentiable                                         |      1 |      0 |       0 |        1 |
| tests/test_igamma.py                                      | test_igamma                                                          |      1 |      0 |       0 |        1 |
| tests/test_im2col_backward.py                             | test_im2col_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_functional                              |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_multi_index                             |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_none_slot                               |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_bool_mask                               |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_negative_index                          |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_matches_autograd_grad                   |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_no_index_identity                       |      1 |      0 |       0 |        1 |
| tests/test_inplace_fused_experts.py                       | test_inplace_fused_experts_accuracy                                  |      1 |      0 |       0 |        1 |
| tests/test_inplace_fused_experts.py                       | test_inplace_fused_experts_matches_outplace                          |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                 | test_is_all_true                                                     |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                 | test_accuracy_is_all_true_empty                                      |      1 |      0 |       0 |        1 |
| tests/test_isnan.py                                       | test_isnan                                                           |      1 |      0 |       0 |        1 |
| tests/test_isnan.py                                       | test_isnan_backward_non_differentiable                               |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_copy_logical_layout                                             |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_copy_dtype_and_invalid_reshape                                  |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_prepared_launch_uses_public_api_and_fresh_arguments             |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_prepared_launch_reuses_code_on_current_stream                   |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_shared_index_modes                                              |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_shared_index_clamps_before_negative_wrap                        |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_saved_tensor_packing_keeps_tensor_identity                      |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_shared_index_accepts_boolean_and_integer_masks                  |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_integral_exponent_boundaries                              |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_cpu_scalar_operand                                        |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_real_operands_complex_out                                 |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_lazy_conjugation                                          |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp                                                           |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_dtype_promotion                                           |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_zero_dim_promotion                                        |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_broadcast_noncontiguous_and_empty                         |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_complex                                                   |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_alias_resize_and_stride                               |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_dtype_casting                                         |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_aliasing                                              |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_rejects_partial_overlap                               |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_rejects_device_mismatch                               |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_out_rejects_invalid_dtype                                 |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_backward_int_exponent                                     |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_ldexp_backward_float_exponent                                   |      1 |      0 |       0 |        1 |
| tests/test_ldexp.py                                       | test_autograd_fallthrough_dispatch_registration                      |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                       | test_less_                                                           |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                       | test_less_scalar_                                                    |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                       | test_less__low_precision                                             |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                       | test_less_scalar__low_precision                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_dtype_and_public_api                             |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_integer_input_with_float_dtype                   |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_complex                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_noncontiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_scalar                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_special_values                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg__powsum.py                              | test_linalg__powsum_invalid_dim                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                               | test_linalg_inv_ex                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                               | test_linalg_inv_ex_singular                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                               | test_linalg_inv_ex_check_errors                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                          | test_linalg_lu_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                          | test_linalg_lu_backward_matches_native                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                          | test_linalg_lu_backward_single_factor                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                          | test_linalg_lu_backward_noncontiguous                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                          | test_linalg_lu_backward_forward_unchanged                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                  | test_linalg_matrix_exp_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                  | test_linalg_matrix_exp_backward_batched                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                  | test_linalg_matrix_exp_backward_noncontiguous                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                  | test_linalg_matrix_exp_backward_zero_grad_output                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp_backward.py                  | test_linalg_matrix_exp_backward_no_grad_input                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_batched                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_large                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_large_batched                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_rejects_complex                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_out_resizes_and_warns                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_out_rejects_unsafe_cast                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                 | test_linalg_pinv_out_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test_linalg_solve_ex                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test_linalg_solve_ex_batched                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_batched                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_left_false                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_vector_rhs                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_broadcast_batches                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_row_pivoting                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_singular                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_complex                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_dtype_mismatch                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_aux_outputs_usable                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_directions                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_vector_rhs                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_broadcast                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_formula                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_only_one_input                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_aux_not_differentiable                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_singular_input                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_grad_fn                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_non_contiguous                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_right_solve_two_swaps                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                             | test__linalg_solve_ex_backward_rank4_broadcast                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_vecdot.py                               | test_linalg_vecdot                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_vecdot.py                               | test_linalg_vecdot_out                                               |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2                                                            |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_value_ranges                                               |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_                                                           |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2__value_ranges                                              |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_complex                                                    |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2__complex                                                   |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_forward_requires_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_backward_special_values                                    |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_backward_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_log2.py                                        | test_log2_backward_permuted_3d                                       |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                         | test_log_sigmoid_forward                                             |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                         | test_log_sigmoid_forward_known_values                                |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                 | test_logical_not                                                     |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                 | test_logical_not_                                                    |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                 | test_logical_not__value_ranges                                       |      1 |      0 |       0 |        1 |
| tests/test_long_kthvalue.py                               | test_long_kthvalue_architecture_fallback                             |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info                                                    |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_singular                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_singular_positions                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_info_shape                                         |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_info_ignores_nonfinite_pivots                                |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_info_reports_nan_only_as_nonzero_when_zero_absent            |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_empty_batch_dimensions                             |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_exact_zero_pivot_position                          |      1 |      0 |       0 |        1 |
| tests/test_masked_scale.py                                | test_masked_scale                                                    |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                             | test_matmul_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                             | test_matmul_backward_self_only                                       |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                             | test_matmul_backward_other_only                                      |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                  | test_max_pool1d                                                      |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                  | test_max_pool1d_default_stride                                       |      1 |      0 |       0 |        1 |
| tests/test_max_unpool3d.py                                | test_max_unpool3d                                                    |      1 |      0 |       0 |        1 |
| tests/test_max_unpool3d.py                                | test_max_unpool3d_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_mixed_dtypes_linear.py                         | test_mixed_dtypes_linear                                             |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_moe_load_balance_loss_matches_reference                         |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_bitset_histogram_path                                           |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_repeated_logits_ties_resolve_to_lowest_index                    |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_tle_path_with_irregular_large_shape                             |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_noncontiguous_logits_and_mask                                   |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_all_masked_tokens_return_zero                                   |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_default_top_k_is_two                                            |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                       | test_moe_load_balance_loss_validation                                |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss                                          |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_target_patterns                          |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_default_reduction                        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_extra_reduction_values                   |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_out                                      |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_noncontiguous                            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_backward                                 |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_backward_duplicate_targets               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_backward_strided_grad_out                |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_backward_large_class_count               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_empty_batch                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_class_count                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_class_split_path                         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_special_values                           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_out_of_range_target                      |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_out_dtype                                |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_out_invalid                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_invalid_input_dtype                      |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_invalid_target_dtype                     |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_invalid_target_shape                     |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_invalid_reduction                        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py                      | test_multilabel_margin_loss_invalid_rank                             |      1 |      0 |       0 |        1 |
| tests/test_mvlgamma_.py                                   | test_special_multigammaln                                            |      1 |      0 |       0 |        1 |
| tests/test_mvlgamma_.py                                   | test_mvlgamma_                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                  | test_linalg_eig                                                      |      0 |      1 |       0 |        1 |
| tests/test_linalg_eig.py                                  | test_linalg_eig_batched                                              |      0 |      1 |       0 |        1 |
| TOTAL                                                     |                                                                      |    629 |      2 |      82 |      713 |
|                       filepath                       |                                 function                                 | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_nansum.py                                 | test_nansum                                                              |      1 |       0 |        1 |
| tests/test_nansum.py                                 | test_nansum_dim                                                          |      1 |       0 |        1 |
| tests/test_nansum.py                                 | test_nansum_dim_out                                                      |      1 |       0 |        1 |
| tests/test_nansum.py                                 | test_nansum_out                                                          |      1 |       0 |        1 |
| tests/test_nansum.py                                 | test_nansum_edge                                                         |      1 |       0 |        1 |
| tests/test_native_channel_shuffle.py                 | test_native_channel_shuffle                                              |      1 |       0 |        1 |
| tests/test_neg.py                                    | test_neg                                                                 |      1 |       0 |        1 |
| tests/test_neg.py                                    | test_neg_                                                                |      1 |       0 |        1 |
| tests/test_neg.py                                    | test_neg_bf16_small_tensor                                               |      1 |       0 |        1 |
| tests/test_neg.py                                    | test_neg__bf16_small_tensor                                              |      1 |       0 |        1 |
| tests/test_neg.py                                    | test_neg_bf16_preserves_signed_zero                                      |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_3d                                        |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_2d                                        |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_sum_s                                     |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_cache_invalidation                        |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_ragged_idx                                |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_backward_3d                               |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_backward_zero_length                      |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_backward_ragged_idx                       |      1 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_backward_needs_input_grad                 |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                  | test_accuracy_nested_tensor_strides                                      |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                  | test_nested_tensor_strides_stored_noncontiguous                          |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                  | test_nested_tensor_strides_stored_transposed                             |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                  | test_nested_tensor_strides_empty_nested                                  |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                  | test_nested_tensor_strides_scalar_nesting                                |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                  | test_nested_tensor_strides_cpu_nested                                    |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                  | test_nested_tensor_strides_non_nested_error                              |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                  | test_nested_tensor_strides_dispatch_stability                            |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                  | test_nested_tensor_strides_registered_on_autograd_key                    |      1 |       0 |        1 |
| tests/test_new_ones.py                               | test_new_ones                                                            |      1 |       0 |        1 |
| tests/test_new_ones.py                               | test_new_ones_different_size                                             |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py            | test_backward                                                            |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py            | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py            | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py            | test_nondefault_stream                                                   |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py            | test_nll_saved_weight_version_check                                      |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py            | test_nll_loss2d_forward_preserves_weight_version_check                   |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py            | test_nll_loss2d_forward_zero_weight_mean_nan_contract                    |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py            | test_nll_loss2d_forward_all_ignored_index_contract                       |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py            | test_out_of_range_target_rejected_in_isolated_process                    |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py            | test_undefined_loss_gradient_and_contiguous_copy_fastpath                |      1 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py            | test_byte_target                                                         |      1 |       0 |        1 |
| tests/test_nonzero_numpy.py                          | test_nonzero_numpy                                                       |      1 |       0 |        1 |
| tests/test_nonzero_numpy.py                          | test_nonzero_numpy_low_precision                                         |      1 |       0 |        1 |
| tests/test_normal_functional.py                      | test_normal_functional                                                   |      1 |       0 |        1 |
| tests/test_ones.py                                   | test_ones                                                                |      1 |       0 |        1 |
| tests/test_ones.py                                   | test_ones_empty                                                          |      1 |       0 |        1 |
| tests/test_outer.py                                  | test_outer                                                               |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_single                               |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_multi                                |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_infers_terminal_total_L              |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_empty_output                         |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_noncontiguous_dense                  |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_float64_preserves_bits               |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_float16_preserves_bits               |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_validation                           |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_revalidates_mutated_offsets          |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_                                                      |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_default_params                                        |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_mean_std                                              |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_inplace_semantics                                     |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_empty                                                 |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_batched_key                                           |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_stream_continuity                                     |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_large_offset                                          |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_statistics                                            |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_default                                              |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_no_opmath                                            |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_int_to_float                                         |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_always_bool                                          |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_complex_to_long                                      |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_bool_to_long                                         |      1 |       0 |        1 |
| tests/test_polygamma_backward_.py                    | test_backward                                                            |      1 |       0 |        1 |
| tests/test_polygamma_backward_.py                    | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_polygamma_backward_.py                    | test_leaf_not_modified                                                   |      1 |       0 |        1 |
| tests/test_polygamma_backward_.py                    | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_polygamma_backward_.py                    | test_nondefault_stream                                                   |      1 |       0 |        1 |
| tests/test_polygamma_backward_.py                    | test_negative_order_autograd_error_and_no_mutation                       |      1 |       0 |        1 |
| tests/test_polygamma_backward_.py                    | test_successful_inplace_version_and_nonleaf_view                         |      1 |       0 |        1 |
| tests/test_polygamma_backward_.py                    | test_chained_view_of_leaf_rejected_before_write                          |      1 |       0 |        1 |
| tests/test_polygamma_backward_.py                    | test_registered_no_grad_version                                          |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put                                                                 |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_dtypes                                                          |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_backward                                                        |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_backward_selective_gradient                                     |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_backward_registered_dispatch                                    |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_backward_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_backward_complex                                                |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_backward_across_index_chunks                                    |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_backward_single_kernel                                          |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_accumulate_duplicates                                           |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_negative_index                                                  |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_index_bounds                                                    |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_index_out_of_range                                              |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_non_contiguous                                                  |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_non_contiguous_high_rank                                        |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_storage_offset                                                  |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_non_contiguous_index_and_source                                 |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_empty_index                                                     |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_zero_sized_self                                                 |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_does_not_mutate_self                                            |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_device_mismatch                                                 |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_invalid_dtypes                                                  |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_index_source_diff_shapes                                        |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_out                                                             |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_out_non_contiguous_out                                          |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_out_invalid                                                     |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_out_error_leaves_out_untouched                                  |      1 |       0 |        1 |
| tests/test_put.py                                    | test_put_complex32_rejected                                              |      1 |       0 |        1 |
| tests/test_quantized_gru.py                          | test_quantized_gru                                                       |      1 |       0 |        1 |
| tests/test_quantized_gru.py                          | test_quantized_gru_packed_data                                           |      1 |       0 |        1 |
| tests/test_randint.py                                | test_randint                                                             |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel                                                               |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_contiguous_view_path                                          |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_copy_path                                                     |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_copy_path_ranks                                               |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_complex                                                       |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_complex_strided_copy_path                                     |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_lazy_conj_bit_kept_on_view_path                               |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_neg_materialized_value                                        |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_autograd                                                      |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_rejects_non_tensor                                            |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_rejects_sparse_layout                                         |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d                                                    |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_list_padding                                       |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_empty_padding                                      |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_4d_input                                           |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_out                                                |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm                                                              |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_                                                             |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward                                                     |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_bfloat16_dot_rounding                               |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_unclipped                                           |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_single_kernel                                       |      1 |       0 |        1 |
| tests/test_replication_pad3d.py                      | test_replication_pad3d                                                   |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_grow                                          |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_identity                                      |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_empty_to_dense_dims                           |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_empty_change_dims                             |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_nonempty_dense_template_raises                |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_shrink_raises                                 |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__unsupported_layouts                               |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__storage_alias                                     |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__hybrid                                            |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell                                              |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_non_contiguous                               |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_zero_sized                                   |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_invalid_input                                |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_complex_rejected                             |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_autograd_graph                               |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_keyword_arguments                            |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack                                                           |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_zero_sized_trailing_dims                                  |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_memory_format                                             |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_mixed_dtype_promotion                                     |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out                                                       |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_memory_format                                         |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_resize                                                |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_dtype_cast                                            |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_non_castable_dtype_raises                             |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_device_mismatch_raises                                |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_overlapping_input_raises                              |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_shape_mismatch_raises                                     |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_empty_list_raises                                         |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt                                                               |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_                                                              |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward                                                      |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward_single_kernel                                        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_flash_attention                                  |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_legacy                                 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_legacy_backward                        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_square_qk_even_mn                      |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_nonsquare_qk                           |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_lengths                                              |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_offsets                                              |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_lengths                                     |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_lengths_out                                          |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_offsets_out                                          |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_lengths_out                                 |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_offsets_out                                 |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_offsets                                     |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_indices_unsupported                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_c_contiguous_stride_normal                                          |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_c_contiguous_stride_with_zero_size                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_f_contiguous_stride_normal                                          |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_f_contiguous_stride_with_zero_size                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_ordered_stride_normal                                               |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_ordered_stride_with_zero_size                                       |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_stride_order                                                        |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape_empty                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape1                                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape2                                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride_empty                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride1                                                |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride2                                                |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_c_contiguous_empty                                              |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_c_contiguous1                                                   |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_heuristics_for_tile_size                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_heuristics_for_num_warps                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_contiguous                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_transposed_is_not_viewable                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_keeps_transposed_layout                              |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_unit_dims_any_stride                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_scalar_and_empty                                     |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_matches_torch_view                                   |      1 |       0 |        1 |
| tests/test_sin_backward.py                           | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_sin_backward.py                           | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_sin_backward.py                           | test_pointwise_autograd                                                  |      1 |       0 |        1 |
| tests/test_sin_backward.py                           | test_prepared_fresh_gradients                                            |      1 |       0 |        1 |
| tests/test_sin_backward.py                           | test_prepared_current_stream_and_hooks                                   |      1 |       0 |        1 |
| tests/test_sin_backward.py                           | test_prepared_saved_tensor_hook_layout                                   |      1 |       0 |        1 |
| tests/test_sin_backward.py                           | test_sin_supplied_gradient                                               |      1 |       0 |        1 |
| tests/test_sin_backward.py                           | test_prepared_rejects_incompatible_gradient_metadata                     |      1 |       0 |        1 |
| tests/test_sin_backward.py                           | test_native_low_precision_cos_rounding                                   |      1 |       0 |        1 |
| tests/test_sin_backward.py                           | test_recursive_higher_derivatives_match_native                           |      1 |       0 |        1 |
| tests/test_sin_backward.py                           | test_mixed_layout_rounding                                               |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet                                                             |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_complex                                                     |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_near_singular_scaled                                        |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_scaled_identity                                             |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_singular                                                    |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_1x1                                                         |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_empty_matrix                                                |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_empty_batch                                                 |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_multi_dim_batch                                             |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_nan_inf                                                     |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_large                                                       |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_large_1025                                                  |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_invalid_inputs                                              |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_backward                                                    |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_batched_backward                                            |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_identity                                                    |      1 |       0 |        1 |
| tests/test_slow_conv_transpose2d_backward.py         | test_slow_conv_transpose2d_backward                                      |      1 |       0 |        1 |
| tests/test_soft_margin_loss_backward.py              | test_soft_margin_loss_backward                                           |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm                                                        |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_broadcast                                              |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_out                                                    |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_rejects_shape_mismatch                                 |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_dense_mat1_fallback                                    |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_dense_mat1_uses_gems_addmm                             |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_out_resize                                             |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_dispatch_reaches_gems_impl                                          |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_sparse_addmm_out_dense_mat1                                         |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                           | test_out_overload_dispatch_reaches_gems_impl                             |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py               | test_sparse_compressed_tensor_explicit_size                              |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py               | test_sparse_compressed_tensor_infer_size                                 |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py               | test_sparse_compressed_tensor_rejects_bad_layout                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py               | test_sparse_compressed_tensor_infer_size_scans_past_the_grid_cap         |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod                                                     |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_ignores_unstored_zeros                              |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_stored_zero_wins                                    |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_empty_input                                         |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_dtype                                               |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_unsorted_columns                                    |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_empty_rows_and_columns                              |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_out                                                 |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_rejects_bad_request                                 |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl                                               |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_selector                                      |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_dense_noncontiguous                           |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_strided_self                          |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_shape_mismatch                        |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_unknown_reduce                        |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_prod                                  |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_mm.py              | test_sparse_semi_structured_mm                                           |      1 |       0 |        1 |
| tests/test_special_bessel_j0.py                      | test_special_bessel_j0                                                   |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_large                                               |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_small_positive                                      |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_negative                                            |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_mid                                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln                                                     |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_out                                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_edge_cases                                          |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py          | test_special_legendre_polynomial_p                                       |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py          | test_special_legendre_polynomial_p_various_n                             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k0.py             | test_special_modified_bessel_k0                                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k0.py             | test_special_modified_bessel_k0_out                                      |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t                              |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t_scalar_n                     |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward                                            |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_edge                                       |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_non_contiguous                             |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_scalar                                     |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_needs_input_grad                           |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                   | test_config_round_trip                                                   |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                   | test_benchmark_round_trip                                                |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                   | test_reload_existing_db_via_automap                                      |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                   | test_blob_mode_round_trip                                                |      1 |       0 |        1 |
| tests/test_stack_backward.py                         | test_stack_backward                                                      |      1 |       0 |        1 |
| tests/test_stack_backward.py                         | test_stack_backward_nonuniform_requires_grad                             |      1 |       0 |        1 |
| tests/test_stack_backward.py                         | test_torch_stack_dispatches_to_gems                                      |      1 |       0 |        1 |
| tests/test_stack_backward.py                         | test_torch_stack_cpu_autograd_isolated                                   |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_unsupported_shell_input_dtype                                  |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_finite_extremes                                                |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_window_promotes_low_precision_input                            |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft                                                                |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center                                                         |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_torch_dispatch                                                 |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_real_output_and_complex_window_promotion                       |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_gradients                                                      |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_padding_and_promotion_gradients                                |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_empty_signal_gradients                                         |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_lazy_views                                                     |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_chunked_forward_and_backward                                   |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_nonfinite                                                      |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_nonfinite_window_support                                       |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_empty_batch_or_signal_follows_native                           |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_invalid_inputs                                                 |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center_rejects_explicit_align                                  |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_default_align_odd_window_native_boundary                       |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_fused_complex_window_gradients                                 |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center_fused_complex_window_gradients                          |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_empty_batch_gradients                                          |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center_empty_batch_gradients                                   |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes                                                            |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_negative_dims                                              |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_scalar_and_empty                                           |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_storage_offset_preserved                                   |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_shares_storage                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_autograd                                                   |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_invalid_axes                                               |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_dispatch_reaches_gems_impl                                 |      1 |       0 |        1 |
| tests/test_take_along_dim.py                         | test_take_along_dim                                                      |      1 |       0 |        1 |
| tests/test_take_along_dim.py                         | test_take_along_dim_dtypes                                               |      1 |       0 |        1 |
| tests/test_take_along_dim.py                         | test_take_along_dim_none                                                 |      1 |       0 |        1 |
| tests/test_take_along_dim.py                         | test_take_along_dim_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_take_along_dim.py                         | test_take_along_dim_out                                                  |      1 |       0 |        1 |
| tests/test_threshold.py                              | test_threshold                                                           |      1 |       0 |        1 |
| tests/test_threshold.py                              | test_threshold_backward                                                  |      1 |       0 |        1 |
| tests/test_topk.py                                   | test_topk                                                                |      1 |       0 |        1 |
| tests/test_topk.py                                   | test_topk_3d_lastdim                                                     |      1 |       0 |        1 |
| tests/test_topk.py                                   | test_topk_non_contiguous_input                                           |      1 |       0 |        1 |
| tests/test_topk.py                                   | test_topk_radix_tle_config_uses_large_fp32_shape_heuristic               |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_1d                                                      |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_same_shape                                              |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_dim                                                     |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_fp64                                                    |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_broadcasting                                            |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_mismatched_length                                       |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_invalid_dim                                             |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_empty_dim_skips_length_check                            |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_zero_size                                               |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_mixed_dtype                                             |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_complex                                                 |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_complex_mixed                                           |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_y_broadcasting                                          |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_pair_broadcasting                                       |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward                                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward_single_point                                   |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward_empty                                          |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_registered                                              |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_registered_complex                                      |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss                                                 |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_p1_eps                                          |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_extremal_p                                      |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_empty_feature_dim                               |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_broadcast_and_promotion                         |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_value_ranges                                            |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_negative_dim                                            |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_zero_numel_dim                                          |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_one_dim_to_zero_dim                                     |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_zero_dim_raises                                         |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_out_of_range_dim_raises                                 |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_result_independence                                     |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_dim_meaningful_shape                                    |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy                                                         |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_low_precision                                           |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_default_dim                                             |      1 |       0 |        1 |
| tests/test_unique.py                                 | test_unique2                                                             |      1 |       0 |        1 |
| tests/test_unsafe_masked_index.py                    | test_unsafe_masked_index                                                 |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d.py                    | test_upsample_bilinear2d                                                 |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward                                         |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_with_scale                              |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_half_scale                              |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_empty                                   |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_uint8                                   |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_invalid_size                            |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_grad_input                              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py      | test_upsample_nearest_exact2d_backward                                   |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py      | test_upsample_nearest_exact2d_backward_with_scales                       |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args                              |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_invalid_indices              |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_invalid_metadata             |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_empty_nonunit_stride         |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_batch_compressed_stride |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_nonempty_plain_stride        |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_dispatch                     |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_compressed_axis         |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_axis_metadata           |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_axis_invalid_indices    |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_large_batch                  |      1 |       0 |        1 |
| tests/test_var.py                                    | test_accuracy_var                                                        |      1 |       0 |        1 |
| tests/test_var.py                                    | test_accuracy_var_dim                                                    |      1 |       0 |        1 |
| tests/test_var.py                                    | test_accuracy_var_correction                                             |      1 |       0 |        1 |
| tests/test_view_copy.py                              | test_view_copy                                                           |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_broadcast                                            |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_large_reduction                                      |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward                                                      |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_closed_form                                          |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_all_true_or_false                                    |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_stride_zero_grad                                     |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_zero_grad                                            |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_empty                                                |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_rejects_non_bool_condition                           |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_inplace_operand                                      |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_forward_backward_reaches_gems                                 |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_forward_only_condition_has_no_grad                            |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_keeps_cpu_autograd                                   |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_same_shape_stride_zero_operand_values                |      1 |       0 |        1 |
| tests/test_where_backward.py                         | test_where_backward_transposed_operand_values                            |      1 |       0 |        1 |
| tests/test_zero.py                                   | test_zero                                                                |      1 |       0 |        1 |
| tests/test_zero.py                                   | test_zero_                                                               |      1 |       0 |        1 |
| tests/test_zero.py                                   | test_zero_out                                                            |      1 |       0 |        1 |
| tests/test_zero.py                                   | test_zero__non_contiguous_view                                           |      1 |       0 |        1 |
| tests/test_zero.py                                   | test_zero_is_functional                                                  |      1 |       0 |        1 |
| tests/test_zero.py                                   | test_zero_out_resizes_and_preserves_strided_storage                      |      1 |       0 |        1 |
| tests/test_zero.py                                   | test_zero__int64_column_slice                                            |      1 |       0 |        1 |
| tests/test_zero.py                                   | test_zero__float32_multi_column_slice                                    |      1 |       0 |        1 |
| tests/test_randint.py                                | test_evas_randint_word_boundary                                          |      0 |       1 |        1 |
| tests/test_ravel.py                                  | test_ravel_strided_offset_lazy_bits                                      |      0 |       1 |        1 |
| tests/test_ravel.py                                  | test_ravel_bfloat16_lazy_neg_copy                                        |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_ascend_layout_and_crop                             |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_ascend_writes_out                                  |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_ascend_interleaved                                 |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_ascend_out_alias                                   |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_ascend_wide                                        |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_ascend_large_strided                               |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_flash_attention_ascend_dispatch                  |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_ascend_d256_gradients                  |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_ascend_d256_cached_gradients           |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2                                                |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_tensor_wise                                    |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_out_dtype_default                              |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_use_fast_accum                                 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_rejects_bias                                   |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_matches_native                                 |      0 |       1 |        1 |
| tests/test_sin_backward.py                           | test_backward_input_device_guard                                         |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_uncoalesced_coo                               |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_duplicate_columns                             |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_unsorted_columns                              |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_nonfinite_other                               |      0 |       1 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_block_layouts                         |      0 |       1 |        1 |
| tests/test_stft.py                                   | test_stft_ascend_complex_half_promotion                                  |      0 |       1 |        1 |
| tests/test_take_along_dim.py                         | test_take_along_dim_large                                                |      0 |       1 |        1 |
| tests/test_take_along_dim.py                         | test_take_along_dim_large_transposed                                     |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_required_tle_covers_every_primitive_the_ops_call                    |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_required_tle_keywords_exist_in_this_build                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_reports_only_absent_names                          |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_accepts_var_keyword                                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_unreadable_signature_defers                        |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_unwraps_triton_builtins                            |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_honours_the_environment_opt_out                               |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_env_disabled_spellings                                              |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_env_not_disabled_by_other_values                                    |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_reports_a_reason_when_unavailable                             |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_handles_runtime_error_from_tle_getattr                        |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_compile_error_is_recognised_by_module_and_name                      |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_unrelated_errors_are_not_compile_errors                             |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_compile_error_recognised_through_a_subclass                         |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_raised_inside_triton_distinguishes_the_deepest_frame                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_raised_inside_triton_ignores_unrelated_exception_types              |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_degrades_on_compile_error_and_memoizes                         |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_propagates_a_real_bug                                          |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_strict_mode_raises_instead_of_degrading                             |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_passes_arguments_through_and_returns_the_fast_result           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_helpers_agree_with_each_other                                  |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_is_a_power_of_two_within_bounds                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_never_returns_zero_for_an_overwide_row                    |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_shrinks_as_live_tiles_grow                                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_next_pow2_matches_triton_above_zero                                 |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_next_pow2_documented_difference_at_zero                             |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_has_no_duplicates                                                   |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_has_no_duplicates_on_an_empty_index                                 |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_radix_tle_large_fp32_k256_correctness                          |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_ascend_dsa                                                     |      0 |       1 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_wide_window                             |      0 |       1 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_scale_gap                               |      0 |       1 |        1 |
| TOTAL                                                |                                                                          |    429 |      59 |      488 |
