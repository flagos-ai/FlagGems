|                         filepath                          |                                function                                 | passed | failed | skipped | xfailed | SUBTOTAL |
| --------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | -----: | ------: | ------: | -------: |
| tests/core/test_benchmark_recording.py                    | test_supported_timings_survive_partial_skips                            |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_later_parameter_cannot_hide_failure                                |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_teardown_failure_overrides_successful_call                         |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_all_skipped_parameters_remain_skipped                              |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_reference_only_reporting_is_unchanged                              |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_recording_disabled_leaves_results_untouched                        |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_preserves_values_and_metadata                           |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_observes_view_values_without_mutation                   |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_changed_values                                  |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_shape                                     |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_dtype                                     |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_device                                    |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_allows_host_only_contracts                              |      1 |      0 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_replay_uses_fixed_retry_count                      |      1 |      0 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_vendor_backend_uses_graph_replay                   |      1 |      0 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_unsupported_replay_falls_back_to_event             |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_alias                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_level                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_non_float_dtypes                               |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_no_active_level                                |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_shape_mismatch                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_non_contiguous                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_double_dual_rejected                           |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_dispatch_stability                             |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_requires_grad_primal                           |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_reentry_guard_requires_inference_mode          |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_inference_mode                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override         |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_registration_wiring                            |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_non_dual                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_level_ignored_for_non_dual                   |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_non_contiguous                               |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_offset_and_expanded                          |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_transposed                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_level0                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_invalid_level_for_dual                       |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_level_is_scoped                         |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_strided                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_requires_grad                                |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_no_grad_mode                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_inference_tensor                             |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_mutation_through_view                        |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_mutation_through_tangent                     |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dispatch_stability                           |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_return_structure                             |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_vf_binding                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_dtype_behavior                          |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_empty_and_size_one                           |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_registry_wiring                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_forward                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_forward_no_indices                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_int_output_size                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_nan                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_ties                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_all_negative                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_mixed_sign                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_all_zero                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_out                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_registered_dispatch                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_broadcast                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_single_input                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_addr_.py                                       | test_addr_                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_backward                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_backward_ties                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_backward_registered_dispatch                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_backward_noncontiguous_and_nan                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange_start_dtype_inference                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange_start_float_args_follow_default_dtype                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_non_inner_padding                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_assert_async.py                                | test_assert_async                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                    | test_attention_mask_broadcast_gqa                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_batch_norm_elemt.py                            | test_batch_norm_elemt                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_backward_real_dispatch                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_backward_uses_gems_compute                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_bernoulli_tensor_real_dispatch                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_bernoulli_backward_                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_bernoulli_backward__leaf_error_preserves_input                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_bernoulli_backward_strided_storage                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_zero_backward_results_are_independent                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_zero_backward_accumulates_into_existing_leaf_grad                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_bernoulli_tensor_backward_                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_registered_bernoulli__gradient                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_and_scalar_tensor.py                   | test_bitwise_and_scalar_tensor                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                         | test_bitwise_right_shift                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                         | test_bitwise_right_shift_                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_empty                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_aligned                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_einsum_shapes                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_rejects_non_int8                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_output_arguments                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_cast_Long.py                                   | test_cast_Long                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_cast_Long.py                                   | test_cast_Long_strided                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_celu.py                                        | test_celu                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_celu.py                                        | test_celu_                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_chunk_backward.py                              | test_chunk_backward                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_chunk_backward.py                              | test_chunk_backward_expanded_grad                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_chunk_backward.py                              | test_chunk_backward_strided_grad                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_chunk_backward.py                              | test_chunk_backward_unused_chunk                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_chunk_backward.py                              | test_chunk_backward_empty_dim                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_chunk_backward.py                              | test_chunk_backward_more_chunks_than_elems                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_chunk_backward.py                              | test_chunk_backward_accumulates                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_chunk_backward.py                              | test_chunk_forward_is_a_view                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_chunk_backward.py                              | test_chunk_through_dispatch                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_noncontiguous_grad                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_noncontiguous_input                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_memory_format                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_dtype_mismatched_grad                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_backward_accumulates_into_grad                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_empty                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_is_an_identity_pass_through                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_concatenate.py                                 | test_concatenate                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_concatenate.py                                 | test_concatenate_empty_tensor                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_conv3d.py                                      | test_conv3d                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_conv3d.py                                      | test_conv3d_padding                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_bias                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_dilation                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_groups                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_output_padding                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                        | test_copy_from_and_resize                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                        | test_copy_from_and_resize_int                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                        | test_copy_from_and_resize_out                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                        | test_copy_from_and_resize_identity_and_metadata                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                        | test_copy_from_and_resize_same_tensor_noop                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                        | test_copy_from_and_resize_cast                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                        | test_copy_from_and_resize_strides                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                        | test_copy_from_and_resize_out_alias                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                        | test_copy_from_and_resize_out_options                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_cosine_similarity.py                           | test_cosine_similarity_accuracy                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_cosine_similarity.py                           | test_cosine_similarity_broadcast                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_cosine_similarity.py                           | test_cosine_similarity_eps_clamp                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_cummin_helper.py                               | test_cummin_helper                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_cummin_helper.py                               | test_cummin_helper_with_nan                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_cummin_helper.py                               | test_cummin_helper_dim                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_det.py                                         | test_det_random                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_det.py                                         | test_det_random_batch                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_det.py                                         | test_det_positive_definite                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_det.py                                         | test_det_negative_determinant                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_det.py                                         | test_det_diagonal                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_det.py                                         | test_det_singular                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_det.py                                         | test_det_empty                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_det.py                                         | test_det_non_contiguous                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_det.py                                         | test_det_errors                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_3d                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_prepend_append                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_slow_path_bounds                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_fast_path_tail                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_strided_input                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_second_order_rounding                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_empty_boundaries                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_zero_order_copy                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_large_second_order                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_graph_replay                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_launch_boundaries                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_byte                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_zero_dim_error                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_value_ranges                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_int_value_ranges                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_n_boundaries                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_dim_all                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_prepend_append_value_ranges                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_high_dim_shapes                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_diff.py                                        | test_diff_sentinels                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                        | test_dist_accuracy                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                        | test_dist_broadcast                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                        | test_dist_non_contiguous                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                        | test_dist_negative_p                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                        | test_dist_fractional_p                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                        | test_dist_empty                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                        | test_dist_empty_raises                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_dswiglu.py                                     | test_dswiglu                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_weighted_empty_mapping                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_zero_dimension                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_sparse_chunk_boundaries                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_sparse_mean_rounding                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_empty                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_sparse_frequency_error                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_invalid                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_deterministic                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_empty_table                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_enable_api.py                                  | test_enable                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_enable_api.py                                  | test_enable_with_exclude                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_enable_api.py                                  | test_only_enable                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_enable_api.py                                  | test_only_enable_with_yaml                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_enable_api.py                                  | test_only_enable_default                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward_empty                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine_grad_factor             |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_boundaries      |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_out             |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_noncontiguous   |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_empty           |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_fake_quantize_per_tensor_affine_cachemask_invalid_qparams          |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal_                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__wrap                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__noncontiguous                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__wrap_rejects_out_of_bounds_strided_view             |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__non_float                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__rejects_tensors_with_fewer_than_two_dims            |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__rejects_unequal_higher_dimensions                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_non_float                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_low_precision                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_autograd                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_flipud.py                                      | test_flipud_rejects_zero_dimensional_input                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_range                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_identity_layout                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_range_noncontiguous                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_foreach_sign_special_values.py                 | test_sign_special_values                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_full.py                                        | test_full                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_q_path                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_kv_path                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_combined                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_float                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_duplicate                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_int                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_edge                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_negative_dim                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_scalar                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_scalar_paths                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar_byte                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__byte                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__byte_scalar                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar_                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar__byte                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__float_range                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__int_range                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__float_scalar_params                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__int_scalar_params                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__same_value_extremes                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar__float_range                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar__int_range                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__int_scalar_float_wrap                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_gru.py                                         | test_gru                                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_gru.py                                         | test_gru_data                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid_                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid__non_contiguous                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid__special_values                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid_out                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_same_tensors                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_different_tensors_same_shape               |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_view_of_same_storage                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_as_strided_views                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_different_dtypes                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_different_shapes_different_storages        |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_empty_tensors                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_non_contiguous                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_chunk_views                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_dtype_sweep                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_dispatch_stability                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_weighted                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density_weighted                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_non_uniform_bins                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_many_bins                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_many_bins_multidim                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_many_bins_density_weighted            |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_higher_dim_input                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_outliers                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_boundary_edges                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_dims                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_weighted                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_weight_dtype_mismatch                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_resize                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_dtype_mismatch                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_non_contiguous                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_iand.py                                        | test_iand                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_iand.py                                        | test_iand_scalar_int                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_iand.py                                        | test_iand_scalar_bool                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_im2col.py                                      | test_im2col                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_im2col.py                                      | test_im2col_ascend_dynamic                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_im2col.py                                      | test_im2col_ascend_invalid_geometry                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_im2col.py                                      | test_im2col_ascend_defaults                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_im2col.py                                      | test_im2col_ascend_payloads                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_im2col.py                                      | test_im2col_ascend_gradient                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_im2col.py                                      | test_im2col_ascend_negative_views                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_index_select.py                                | test_index_select                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_index_select.py                                | test_index_select_non_contiguous_index                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_index_select.py                                | test_index_select_empty_index_and_empty_input                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_ior_scalar.py                                  | test_ior_scalar                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_isin.py                                        | test_accuracy_isin                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_isin.py                                        | test_accuracy_isin_scalar_tensor                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_isin.py                                        | test_accuracy_isin_tensor_scalar                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_copy_logical_layout                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_copy_dtype_and_invalid_reshape                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_prepared_launch_uses_public_api_and_fresh_arguments                |      1 |      0 |       0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_shared_index_modes                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_shared_index_clamps_before_negative_wrap                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_saved_tensor_packing_keeps_tensor_identity                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_shared_index_accepts_boolean_and_integer_masks                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_leaky_relu_backward_.py                        | test_leaky_relu_backward_                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_generic_and_cached_binding_agree                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_current_tensors_and_unspecialized_values_are_not_frozen            |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_defaults_and_explicit_keyword_values_share_correct_plan            |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_unspecialized_integer_width_matches_generic                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry               |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_cached_binding_preserves_backend_tensor_specialization             |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_custom_constexpr_uses_generic_fallback                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_hooks_receive_current_arguments                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_replaced_kernel_cache_entry_refreshes_launch_constants             |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_launch_plan_does_not_retain_input_tensors                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_offline_benchmark_clear_also_releases_launch_plans                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_cached_binding_requires_explicit_opt_in                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_unsupported_triton_uses_generic_binding                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_disabled_binding_does_not_enter_fast_path                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_cold_launch_uses_generic_path                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_cached_binding_preserves_custom_specialization_key                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_binding_plans_are_scoped_to_device                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_mode_change_clears_cached_binding_plans                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_det.py                                  | test_linalg_det_random                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_det.py                                  | test_linalg_det_random_batch                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_det.py                                  | test_linalg_det_positive_definite                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_det.py                                  | test_linalg_det_negative_determinant                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_det.py                                  | test_linalg_det_diagonal                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_det.py                                  | test_linalg_det_singular                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_det.py                                  | test_linalg_det_empty                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_det.py                                  | test_linalg_det_non_contiguous                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_det.py                                  | test_linalg_det_errors                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_det.py                                  | test_linalg_det_out                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_det.py                                  | test_linalg_det_out_errors                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_gems_path_active                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_vector                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_matrix                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_batched                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_underdetermined                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_underdetermined_blocked                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_underdetermined_matrix                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_broadcast                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_tall_monolithic_edge                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_tall_blocked                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_rank_deficient                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_near_singular                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_driver_rejected                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_degenerate                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_square_wy                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_underdetermined_wy                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_2d                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_3d                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_broadcast                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_zero_sized                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_mixed_dtype                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_grad                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_double_grad                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr_out                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr_out_invalid                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr_non_contiguous                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr_invalid_mode                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr_input_not_mutated                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr_zero_column                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr_rank_deficient                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr_empty                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr_transposed_input                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr_unsupported_dtype                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_qr.py                                   | test_linalg_qr_dim_lt_2                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                 | test_linalg_vector_norm_backward                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                 | test_linalg_vector_norm_backward_extreme_values                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                 | test_linalg_vector_norm_backward_noncontiguous                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_large_inplace                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_special_values                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_noncontiguous                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_empty                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_.py                                        | test_log_unsupported_dtype_raises                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_noncontiguous                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_special_values                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_outputs                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                | test_log_sigmoid_forward_backward_reused_graph_unaligned_gradient       |      1 |      0 |       0 |       0 |        1 |
| tests/test_logical_xor.py                                 | test_logical_xor                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_lt_.py                                         | test_lt_                                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_lt_.py                                         | test_lt_scalar_                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_lt_.py                                         | test_lt__value_ranges                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_lt_.py                                         | test_lt_scalar__value_ranges                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_masked_scatter_backward.py                     | test_accuracy_masked_scatter_backward                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_masked_scatter_backward.py                     | test_accuracy_masked_scatter_backward_persistent                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_matrix_exp.py                                  | test_linalg_matrix_exp                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_matrix_exp.py                                  | test_linalg_matrix_exp_batch                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_matrix_exp.py                                  | test_linalg_matrix_exp_identity                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_matrix_exp.py                                  | test_linalg_matrix_exp_zero                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_mse_loss.py                                    | test_mse_loss                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_mvlgamma_.py                                   | test_special_multigammaln                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_mvlgamma_.py                                   | test_mvlgamma_                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_native_dropout_backward.py                     | test_backward                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_native_dropout_backward.py                     | test_dispatch_and_compute                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_native_dropout_backward.py                     | test_saved_hooks_and_fresh_data                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_native_dropout_backward.py                     | test_constant_mask_scale_boundaries                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_negative_.py                                   | test_negative_                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_negative_.py                                   | test_negative__low_precision                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py            | test_nested_tensor_softmax_with_shape                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py            | test_nested_tensor_softmax_with_shape_full_length                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_nll_loss2d.py                                  | test_nll_loss2d                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_nll_loss2d.py                                  | test_nll_loss2d_backward                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_nonzero_numpy.py                               | test_nonzero_numpy                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_nonzero_numpy.py                               | test_nonzero_numpy_low_precision                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_normed_cumsum.py                               | test_normed_cumsum                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_normed_cumsum.py                               | test_normed_cumsum_output_is_normalized                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_ones_like.py                                   | test_ones_like                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_ones_like.py                                   | test_ones_like_empty                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_pixel_shuffle.py                               | test_pixel_shuffle                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_polygamma.py                                   | test_polygamma                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_polygamma.py                                   | test_polygamma_wide_domain                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_polygamma.py                                   | test_polygamma_out                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_polygamma.py                                   | test_polygamma_                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_randn.py                                       | test_randn                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_reflection_pad1d_backward.py                   | test_reflection_pad1d_backward                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_relu6_.py                                      | test_relu6_                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                  | test_replication_pad3d_backward                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                  | test_replication_pad3d_backward_rejects_mismatched_leading_shape        |      1 |      0 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_core_dim_boundary                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_core_dim_capped                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_small_shapes                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_review_empty                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_review_weight_gradient                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_spec_grid                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_dims_high_rank                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_dims_general                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise_functional.py                 | test_rrelu_with_noise_functional                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_scalar_tensor.py                               | test_scalar_tensor                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_select_backward.py                             | test_select_backward                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_select_backward.py                             | test_select_backward_non_contiguous                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_select_backward.py                             | test_select_backward_small_and_edge                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign_out                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign_                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__noncontiguous                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__preserves_view_storage                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__all_16bit_values                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__fp32_wave_storage                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__sparse_matrix_window                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__small_bf16_encodings                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__leaf_rejected_before_write                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__protected_view                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__nonleaf_view_gradient                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__direct_autograd                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__direct_boundaries                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__inference_guard                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__persistent_offset                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__aligned_pipeline_tail                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign_special_values                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign_noncontiguous                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign_out_noncontiguous                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign_out_resizes_empty_tensor                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign_out_rejects_mismatched_dtype                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign_empty                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign_rejects_complex                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_slice_scatter.py                               | test_slice_scatter                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_slice_scatter.py                               | testslice_scatter_with_self_overlapping_input                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_bias                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_strided_bias                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_output_padding_dilation                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_scalar_stride                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_sort.py                                        | test_sort                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_sort.py                                        | test_sort_stable                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_sort.py                                        | test_sort_stable_odd_hiddensize                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py             | test_sparse_compressed_tensor_unsafe                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py             | test_sparse_compressed_tensor_unsafe_requires_layout                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py             | test_sparse_compressed_tensor_unsafe_skips_index_validation             |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_nonempty                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_empty                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_hybrid_input                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_uncoalesced_input                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_keeps_old_buffers_intact                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_size_mismatch_raises                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_non_coo_rejected                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_leaf_requires_grad_rejected                |      1 |      0 |       0 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_dense_transpose_detection_matches_torch                            |      0 |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_fp16_router_gemm_uses_ppu                                          |      0 |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_fp16_nt_router_gemm_without_aiu                                    |      0 |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_mm_reuses_column_major_gemv                                        |      0 |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_addmm_column_major_gemv_split_k                                    |      0 |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_split_reducer_uses_this_launch_metadata_without_rebuilding_configs |      0 |      0 |       1 |       0 |        1 |
| tests/test_act_quant.py                                   | test_act_quant_triton                                                   |      0 |      0 |       1 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_fused_kernel_count                                |      0 |      0 |       1 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_fp64_denominator                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_fp8_full_reduction                                            |      0 |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                        | test_amin__fp8_full_reduction                                           |      0 |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_backward_single_kernel                                        |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_all_nan_full_vocab                                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_all_nan_mid_vocab                                           |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_partial_nan_is_in_range                                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_small_n_all_nan_is_in_range                                 |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_metax_wide_last_dim                                         |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_metax_wide_fallback                                         |      0 |      0 |       1 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                    | test_attention_mask_broadcast                                           |      0 |      0 |       1 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                    | test_attention_mask_broadcast_graph                                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_zero_backward_cached_launch_uses_forward_stream                    |      0 |      0 |       1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_bernoulli_tensor_backward_cached_stream                            |      0 |      0 |       1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_tensor_probability_double                                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8                                                           |      0 |      0 |       1 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_graph_replay                                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_einsum_graph_full_range                                   |      0 |      0 |       1 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_mthreads_bmm_w8a8_channel_dispatch                                 |      0 |      0 |       1 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_rejects_mixed_fp8_int8                                    |      0 |      0 |       1 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_keyword_config                                    |      0 |      0 |       1 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_input_contract                                    |      0 |      0 |       1 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_fp16_input_weight_same_shape                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_conv_transpose3d.py                            | test_conv_transpose3d_fp16_unaligned_input                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_cosine_similarity.py                           | test_cosine_similarity_fp64                                             |      0 |      0 |       1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                    | test_cudnn_attention_backward                                           |      0 |      0 |       1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                    | test_cudnn_attention_backward_dropout_pos_rejected                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                    | test_cudnn_attention_backward_dropout_neg_degrades_to_zero              |      0 |      0 |       1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                    | test_cudnn_attention_backward_scale                                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                    | test_cudnn_attention_backward_attn_bias_shapes                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                    | test_cudnn_attention_backward_dual_dim_bias                             |      0 |      0 |       1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                    | test_cudnn_attention_backward_onesided_cumseq_rejected                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                    | test_cudnn_attention_backward_varlen_rejected                           |      0 |      0 |       1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                    | test_cudnn_attention_backward_value_head_dim                            |      0 |      0 |       1 |       0 |        1 |
| tests/test_dist.py                                        | test_dist_fp64                                                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_dist.py                                        | test_dist_fp64_fractional_p                                             |      0 |      0 |       1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_hygon_alignment                             |      0 |      0 |       1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_native                                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_legacy_ascend_empty_table_invalid           |      0 |      0 |       1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_legacy_ascend_sparse_zero_dim_prefix        |      0 |      0 |       1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_iluvatar_max                                |      0 |      0 |       1 |       0 |        1 |
| tests/test_embedding_bag_backward.py                      | test_embedding_bag_backward_iluvatar_masked_indices                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine_transposed              |      0 |      0 |       1 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_complex                                            |      0 |      0 |       1 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_noncontiguous                                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_full.py                                        | test_full_float64_preserves_scalar_bits                                 |      0 |      0 |       1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_bin_edge_precision                    |      0 |      0 |       1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density_zero_total                    |      0 |      0 |       1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density_signed_weights                |      0 |      0 |       1 |       0 |        1 |
| tests/test_kernel_utils.py                                | test_prepared_launch_reuses_code_on_current_stream                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_underdetermined_blocked_fp64                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_tall_blocked_fp64                                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_fp64                                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_complex_fallback                                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_lstsq.py                                | test_linalg_lstsq_square_wy_fp64                                        |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_complex                                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_lt_.py                                         | test_lt__float8                                                         |      0 |      0 |       1 |       0 |        1 |
| tests/test_lt_.py                                         | test_lt_scalar__float8                                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_lt_.py                                         | test_lt_float8_out_of_place_reference                                   |      0 |      0 |       1 |       0 |        1 |
| tests/test_metax_index_offset.py                          | test_metax_index_large_state_stride                                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                            | test_mkldnn_rnn_layer                                                   |      0 |      0 |       1 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                            | test_mkldnn_rnn_layer_direct_wrapper                                    |      0 |      0 |       1 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                            | test_mkldnn_rnn_layer_direct_backward                                   |      0 |      0 |       1 |       0 |        1 |
| tests/test_native_dropout_backward.py                     | test_nondefault_stream                                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_negative_.py                                   | test_negative__fp8                                                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_pad_packed_sequence.py                         | test_pad_packed_sequence                                                |      0 |      0 |       1 |       0 |        1 |
| tests/test_pad_packed_sequence.py                         | test_pad_packed_sequence_padding                                        |      0 |      0 |       1 |       0 |        1 |
| tests/test_randn.py                                       | test_randn_large_output_offsets                                         |      0 |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2                                               |      0 |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_tensor_wise                                   |      0 |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_out_dtype_default                             |      0 |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_use_fast_accum                                |      0 |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_rejects_bias                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_matches_native                                |      0 |      0 |       1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py             | test_sparse_compressed_tensor_unsafe_dtype                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_empty_output                          |      0 |      0 |       0 |       1 |        1 |
| tests/test_bernoulli_backward_.py                         | test_bernoulli_backward_tensor_probability                              |      0 |      1 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_bernoulli_tensor_backward_independent_outputs                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_bernoulli_tensor_forward_probability_statistics                    |      0 |      1 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_zero_backward_active_backend_stream                                |      0 |      1 |       0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                         | test_tensor_zero_backward_active_backend_stream                         |      0 |      1 |       0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward                                            |      0 |      1 |       0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward_broadcast                                  |      0 |      1 |       0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward_non_contiguous                             |      0 |      1 |       0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward_zero_distance                              |      0 |      1 |       0 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                     | test_euclidean_dist_backward_batched                                    |      0 |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                        | test_sign__dual_view                                                    |      0 |      1 |       0 |       0 |        1 |
| TOTAL                                                     |                                                                         |    487 |     11 |      83 |       1 |      582 |
|                  filepath                   |                          function                          | passed | skipped | SUBTOTAL |
| ------------------------------------------- | ---------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_special_bessel_y1.py             | test_special_bessel_y1                                     |      1 |       0 |        1 |
| tests/test_special_expm1.py                 | test_accuracy_special_expm1                                |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py | test_special_legendre_polynomial_p                         |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py | test_special_legendre_polynomial_p_various_n               |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_small_int                  |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1                            |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_out                        |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_out_rejects_integral_out   |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_zero_pole                  |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_value_ranges               |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_int_grid                   |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_positive_grids             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_scalar_params              |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_out_grid                   |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_out_zero_pole              |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_noncontiguous              |      1 |       0 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py                                       |      1 |       0 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py_small_int                             |      1 |       0 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py_x_zero                                |      1 |       0 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py_y_nan                                 |      1 |       0 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py_value_ranges                          |      1 |       0 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py_int_grid                              |      1 |       0 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py_y_boundary                            |      1 |       0 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py_inf_combos                            |      1 |       0 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py_params                                |      1 |       0 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py_broadcast                             |      1 |       0 |        1 |
| tests/test_square.py                        | test_square                                                |      1 |       0 |        1 |
| tests/test_square.py                        | test_square_                                               |      1 |       0 |        1 |
| tests/test_square.py                        | test_square_out                                            |      1 |       0 |        1 |
| tests/test_std.py                           | test_std                                                   |      1 |       0 |        1 |
| tests/test_sum_to_size.py                   | test_sum_to_size                                           |      1 |       0 |        1 |
| tests/test_sum_to_size.py                   | test_sum_to_size_extreme                                   |      1 |       0 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim                                        |      1 |       0 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_dtypes                                 |      1 |       0 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_none                                   |      1 |       0 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_noncontiguous                          |      1 |       0 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_out                                    |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d                                           |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_kernel_padding_stride                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_without_bias                              |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_default_bias                              |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_int_kernel_and_defaults                   |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_empty                                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_noncontiguous_input                       |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_does_not_mutate_operands                  |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_rejects_unsupported_dtype                 |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_rejects_non_tensor_weight                 |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_rejects_rank3_weight                      |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_rejects_cin_mismatch                      |      1 |       0 |        1 |
| tests/test_topk.py                          | test_topk_radix_tle_config_uses_large_fp32_shape_heuristic |      1 |       0 |        1 |
| tests/test_topk.py                          | test_topk_ascend_dsa                                       |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_basic                                       |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_with_reduction                              |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_broadcast                                   |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_large_reduction                             |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_out                                         |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_regressions                        |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py  | test_accuracy_underscore_sobol_engine_draw                 |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py  | test_accuracy_underscore_sobol_engine_draw_with_offset     |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py  | test_accuracy_underscore_sobol_engine_draw_edge_cases      |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py  | test_accuracy_underscore_sobol_engine_draw_large           |      1 |       0 |        1 |
| tests/test_unique_consecutive.py            | test_accuracy_unique_consecutive                           |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d.py            | test_upsample_bicubic2d                                    |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py             | test_upsample_linear1d_boundaries                          |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py             | test_upsample_linear1d_backward                            |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py             | test_upsample_linear1d_backward_bfloat16_cancellation      |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py | test_upsample_trilinear3d_backward                         |      1 |       0 |        1 |
| tests/test_zeros_like.py                    | test_zeros_like                                            |      1 |       0 |        1 |
| tests/test_zeros_like.py                    | test_zeros_like_launch_core_dim_limit                      |      1 |       0 |        1 |
| tests/test_zeros_like.py                    | test_zeros_like_factory_capped_grid_exact                  |      1 |       0 |        1 |
| tests/test_zeros_like.py                    | test_zeros_like_ascend_review_options                      |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py    | test_special_modified_bessel_k1_float8                     |      0 |       1 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py_float8                                |      0 |       1 |        1 |
| tests/test_special_xlog1py.py               | test_special_xlog1py_fp8_grid                              |      0 |       1 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_large                                  |      0 |       1 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_large_transposed                       |      0 |       1 |        1 |
| tests/test_topk.py                          | test_topk                                                  |      0 |       1 |        1 |
| tests/test_topk.py                          | test_topk_3d_lastdim                                       |      0 |       1 |        1 |
| tests/test_topk.py                          | test_topk_non_contiguous_input                             |      0 |       1 |        1 |
| tests/test_topk.py                          | test_topk_radix_tle_large_fp32_k256_correctness            |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_basic                              |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_reduction                          |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_expand_broadcast                   |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_expand_rounding                    |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_noncontiguous_and_selective        |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_registered_dispatch                |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_fused_kernel_count                 |      0 |       1 |        1 |
| tests/test_upsample_linear1d.py             | test_upsample_linear1d                                     |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy                            |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_dtype_mapping              |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_values                     |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_noncontiguous              |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_transposed                 |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_high_rank_noncontiguous    |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_expanded                   |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_storage_offset             |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_1d_strided                 |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_independent_storage        |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_conj                       |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_empty                      |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_zero_dim                   |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_error_paths                |      0 |       1 |        1 |
| tests/test_zeros_like.py                    | test_zeros_like_capped_grid_covers_all_tiles               |      0 |       1 |        1 |
| TOTAL                                       |                                                            |     71 |      32 |      103 |
