|                             filepath                             |                                function                                 | passed | skipped | xfailed | SUBTOTAL |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | ------: | ------: | -------: |
| tests/core/test_benchmark_recording.py                           | test_supported_timings_survive_partial_skips                            |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                           | test_later_parameter_cannot_hide_failure                                |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                           | test_teardown_failure_overrides_successful_call                         |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                           | test_all_skipped_parameters_remain_skipped                              |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                           | test_reference_only_reporting_is_unchanged                              |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                           | test_recording_disabled_leaves_results_untouched                        |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_preserves_values_and_metadata                           |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_observes_view_values_without_mutation                   |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_rejects_changed_values                                  |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_rejects_wrong_shape                                     |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_rejects_wrong_dtype                                     |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_rejects_wrong_device                                    |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_allows_host_only_contracts                              |      1 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py        | test_official_triton_replay_uses_fixed_retry_count                      |      1 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py        | test_official_triton_vendor_backend_uses_graph_replay                   |      1 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py        | test_official_triton_unsupported_replay_falls_back_to_event             |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual                                                |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_alias                                          |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_level                                          |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_non_float_dtypes                               |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_no_active_level                                |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_shape_mismatch                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_non_contiguous                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_double_dual_rejected                           |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_dispatch_stability                             |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_requires_grad_primal                           |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_reentry_guard_requires_inference_mode          |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_inference_mode                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override         |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_registration_wiring                            |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_non_dual                                     |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_level_ignored_for_non_dual                   |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_non_contiguous                               |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_offset_and_expanded                          |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_transposed                                   |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_dual_level0                                  |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_invalid_level_for_dual                       |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_dual_level_is_scoped                         |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_dual_strided                                 |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_requires_grad                                |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_no_grad_mode                                 |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_inference_tensor                             |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_mutation_through_view                        |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_mutation_through_tangent                     |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_dispatch_stability                           |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_return_structure                             |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_vf_binding                                   |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_dual_dtype_behavior                          |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_empty_and_size_one                           |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                       | test_accuracy__unpack_dual_registry_wiring                              |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                | test_accuracy_adaptive_max_pool3d_forward                               |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                | test_accuracy_adaptive_max_pool3d_forward_no_indices                    |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                | test_accuracy_adaptive_max_pool3d_int_output_size                       |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                | test_accuracy_adaptive_max_pool3d_nan                                   |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                | test_accuracy_adaptive_max_pool3d_ties                                  |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                | test_accuracy_adaptive_max_pool3d_all_negative                          |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                | test_accuracy_adaptive_max_pool3d_mixed_sign                            |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                | test_accuracy_adaptive_max_pool3d_all_zero                              |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                            | test_addcdiv                                                            |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                            | test_addcdiv_out                                                        |      1 |       0 |       0 |        1 |
| tests/test_addr_.py                                              | test_addr_                                                              |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin                                                               |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_                                                              |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_backward                                                      |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_backward_ties                                                 |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_backward_registered_dispatch                                  |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_backward_noncontiguous_and_nan                                |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                       | test_arange                                                             |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                       | test_arange_start_dtype_inference                                       |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                       | test_arange_start_float_args_follow_default_dtype                       |      1 |       0 |       0 |        1 |
| tests/test_argmax.py                                             | test_argmax                                                             |      1 |       0 |       0 |        1 |
| tests/test_argmax.py                                             | test_argmax_non_inner_padding                                           |      1 |       0 |       0 |        1 |
| tests/test_atan2_.py                                             | test_atan2_                                                             |      1 |       0 |       0 |        1 |
| tests/test_avg_pool1d.py                                         | test_avg_pool1d                                                         |      1 |       0 |       0 |        1 |
| tests/test_avg_pool1d.py                                         | test_avg_pool1d_default_stride                                          |      1 |       0 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py                | test_batch_norm_gather_stats_with_counts                                |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                               | test_binary_cross_entropy                                               |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                               | test_binary_cross_entropy_weight                                        |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                               | test_binary_cross_entropy_out                                           |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                               | test_binary_cross_entropy_boundary                                      |      1 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                | test_bitwise_left_shift_                                                |      1 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                | test_bitwise_left_shift__shapes                                         |      1 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                | test_bitwise_left_shift__ranges                                         |      1 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                | test_bitwise_left_shift__counts                                         |      1 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                | test_bitwise_left_shift__broadcast                                      |      1 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                | test_bitwise_left_shift__bools                                          |      1 |       0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                          | test_bitwise_xor_scalar_tensor                                          |      1 |       0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                          | test_bitwise_xor_scalar_tensor_extremes                                 |      1 |       0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                          | test_bitwise_xor_scalar_tensor_bounds                                   |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod                                                     |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_int_bool                                            |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_sequence_form                                       |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_non_contiguous                                      |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_row_order                                           |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_backward                                            |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_nan_inf                                             |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_rejects_empty_list                                  |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_rejects_multidim_input                              |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_rejects_mixed_device                                |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_rejects_mixed_dtype                                 |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_rejects_non_tensor                                  |      1 |       0 |       0 |        1 |
| tests/test_cartesian_prod.py                                     | test_cartesian_prod_backward_mixed_requires_grad                        |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_csc                                     |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_csc_batched                             |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_bsc                                     |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_strided_ccol_1d                         |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_strided_ccol_multi_dim                  |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_empty                                   |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_zero_columns                            |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_input_not_mutated                       |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_rejects_non_column_compressed           |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_coo_falls_through_to_native             |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_dtype_of_index_storage                  |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_dispatch_stability                      |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_out_device_mismatch                     |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_out_writes_and_returns_out              |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_out_resizes                             |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_out_dtype_mismatch                      |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_out_rejects_non_column_compressed       |      1 |       0 |       0 |        1 |
| tests/test_channel_shuffle.py                                    | test_channel_shuffle                                                    |      1 |       0 |       0 |        1 |
| tests/test_clamp_tensor.py                                       | test_clamp_tensor                                                       |      1 |       0 |       0 |        1 |
| tests/test_clamp_tensor.py                                       | test_clamp_tensor_                                                      |      1 |       0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_column_stack                                                       |      1 |       0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_column_stack_out                                                   |      1 |       0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_exception_column_stack                                             |      1 |       0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_column_stack_rejects_mismatched_rank                               |      1 |       0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                           | test_constant_pad_nd_backward                                           |      1 |       0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                           | test_constant_pad_nd_backward_reference_grad_values                     |      1 |       0 |       0 |        1 |
| tests/test_conv_tbc_backward.py                                  | test_conv_tbc_backward                                                  |      1 |       0 |       0 |        1 |
| tests/test_cos.py                                                | test_cos                                                                |      1 |       0 |       0 |        1 |
| tests/test_cos.py                                                | test_cos_                                                               |      1 |       0 |       0 |        1 |
| tests/test_crow_indices.py                                       | test_crow_indices                                                       |      1 |       0 |       0 |        1 |
| tests/test_crow_indices.py                                       | test_crow_indices_bsr                                                   |      1 |       0 |       0 |        1 |
| tests/test_crow_indices.py                                       | test_crow_indices_batched                                               |      1 |       0 |       0 |        1 |
| tests/test_crow_indices.py                                       | test_crow_indices_int32_buffer                                          |      1 |       0 |       0 |        1 |
| tests/test_crow_indices.py                                       | test_crow_indices_alias_and_mutation                                    |      1 |       0 |       0 |        1 |
| tests/test_crow_indices.py                                       | test_crow_indices_dispatch_stability                                    |      1 |       0 |       0 |        1 |
| tests/test_crow_indices.py                                       | test_crow_indices_dispatch_sentinel                                     |      1 |       0 |       0 |        1 |
| tests/test_crow_indices.py                                       | test_crow_indices_unsupported_layout_raises                             |      1 |       0 |       0 |        1 |
| tests/test_cummax.py                                             | test_cummax                                                             |      1 |       0 |       0 |        1 |
| tests/test_cummax.py                                             | test_cummax_with_nan                                                    |      1 |       0 |       0 |        1 |
| tests/test_cummax.py                                             | test_cummaxmin_backward                                                 |      1 |       0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                               | test_cumulative_trapezoid                                               |      1 |       0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                               | test_cumulative_trapezoid_large                                         |      1 |       0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                               | test_cumulative_trapezoid_dim                                           |      1 |       0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                               | test_cumulative_trapezoid_dx                                            |      1 |       0 |       0 |        1 |
| tests/test_diagonal_backward.py                                  | test_diagonal_backward                                                  |      1 |       0 |       0 |        1 |
| tests/test_dimI.py                                               | test_dimI_coo_all_sparse                                                |      1 |       0 |       0 |        1 |
| tests/test_dimI.py                                               | test_dimI_coo_hybrid                                                    |      1 |       0 |       0 |        1 |
| tests/test_dimI.py                                               | test_dimI_matches_indices_formula                                       |      1 |       0 |       0 |        1 |
| tests/test_dimI.py                                               | test_dimI_empty                                                         |      1 |       0 |       0 |        1 |
| tests/test_dimI.py                                               | test_dimI_single_entry                                                  |      1 |       0 |       0 |        1 |
| tests/test_dimI.py                                               | test_dimI_uncoalesced                                                   |      1 |       0 |       0 |        1 |
| tests/test_dimI.py                                               | test_dimI_nan_inf_values_ignored                                        |      1 |       0 |       0 |        1 |
| tests/test_dimI.py                                               | test_dimI_dense_raises                                                  |      1 |       0 |       0 |        1 |
| tests/test_dimI.py                                               | test_dimI_compressed_layouts_raise                                      |      1 |       0 |       0 |        1 |
| tests/test_dimI.py                                               | test_dimI_dispatch_stability                                            |      1 |       0 |       0 |        1 |
| tests/test_dreglu.py                                             | test_dreglu                                                             |      1 |       0 |       0 |        1 |
| tests/test_elu_backward_out.py                                   | test_elu_backward_out                                                   |      1 |       0 |       0 |        1 |
| tests/test_elu_backward_out.py                                   | test_elu_backward_out_noncontiguous                                     |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                               | test_embedding_spmdm_grad_matches_reference                             |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                               | test_embedding_spmdm_grad_noncontiguous_inputs                          |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                               | test_embedding_spmdm_grad_validation                                    |      1 |       0 |       0 |        1 |
| tests/test_euclidean_dist.py                                     | test_euclidean_dist                                                     |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py         | test_fake_quantize_learnable_per_channel_affine                         |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py         | test_fake_quantize_learnable_per_channel_affine_grad_factor             |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward                 |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward_mask_semantics  |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward_noncontiguous   |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward_empty           |      1 |       0 |       0 |        1 |
| tests/test_fix.py                                                | test_fix                                                                |      1 |       0 |       0 |        1 |
| tests/test_fix.py                                                | test_fix_byte                                                           |      1 |       0 |       0 |        1 |
| tests/test_fix.py                                                | test_fix_range                                                          |      1 |       0 |       0 |        1 |
| tests/test_fix.py                                                | test_fix_integer_identity                                               |      1 |       0 |       0 |        1 |
| tests/test_fix.py                                                | test_fix_special_values                                                 |      1 |       0 |       0 |        1 |
| tests/test_fix.py                                                | test_fix_infinite_values                                                |      1 |       0 |       0 |        1 |
| tests/test_fix.py                                                | test_fix_noncontiguous                                                  |      1 |       0 |       0 |        1 |
| tests/test_fix.py                                                | test_fix_empty_and_zero_dim                                             |      1 |       0 |       0 |        1 |
| tests/test_float_power_.py                                       | test_float_power_                                                       |      1 |       0 |       0 |        1 |
| tests/test_float_power_.py                                       | test_float_power_scalar                                                 |      1 |       0 |       0 |        1 |
| tests/test_frac_.py                                              | test_frac_                                                              |      1 |       0 |       0 |        1 |
| tests/test_functional_sym_constrain_range.py                     | test_functional_sym_constrain_range                                     |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                             | test_fused_dropout_backward_forward_autograd_bridge                     |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                             | test_fused_dropout_backward_rejects_invalid_inputs                      |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                             | test_fused_dropout_backward_mask_semantics                              |      1 |       0 |       0 |        1 |
| tests/test_ge.py                                                 | test_ge                                                                 |      1 |       0 |       0 |        1 |
| tests/test_ge.py                                                 | test_ge_scalar                                                          |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                    | test_grid_sampler_2d                                                    |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                    | test_grid_sampler_2d_oh_ne_iw                                           |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                    | test_grid_sampler_2d_nearest_half_integer                               |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                    | test_grid_sampler_2d_dim_one_reflection                                 |      1 |       0 |       0 |        1 |
| tests/test_gt.py                                                 | test_gt                                                                 |      1 |       0 |       0 |        1 |
| tests/test_gt.py                                                 | test_gt_scalar                                                          |      1 |       0 |       0 |        1 |
| tests/test_hardswish.py                                          | test_hardswish_                                                         |      1 |       0 |       0 |        1 |
| tests/test_hardswish.py                                          | test_hardswish                                                          |      1 |       0 |       0 |        1 |
| tests/test_hardswish.py                                          | test_hardswish_out                                                      |      1 |       0 |       0 |        1 |
| tests/test_hardswish.py                                          | test_hardswish_special_values                                           |      1 |       0 |       0 |        1 |
| tests/test_heaviside_.py                                         | test_heaviside_                                                         |      1 |       0 |       0 |        1 |
| tests/test_hstack.py                                             | test_accuracy_hstack                                                    |      1 |       0 |       0 |        1 |
| tests/test_hstack.py                                             | test_exception_hstack                                                   |      1 |       0 |       0 |        1 |
| tests/test_igamma_.py                                            | test_igamma_                                                            |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add                                                          |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_contiguous_suffix                                        |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_                                                         |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_inplace_contiguous_suffix                                |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_invalid_index                                            |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_empty_index                                              |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_repeated_indices                                         |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_graph_replay                                             |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_short_invalid_preserves_input                            |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_multiblock_bounds                                        |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_backward                                                 |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test_indices_copy                                                       |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test_indices_copy_empty                                                 |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test_indices_copy_out                                                   |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test__indices_copy                                                      |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test__indices_copy_empty                                                |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test__indices_copy_out                                                  |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test__indices_copy_out_noncontiguous_out                                |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test__indices_copy_noncoo_layout_raises_not_implemented                 |      1 |       0 |       0 |        1 |
| tests/test_irshift.py                                            | test_irshift                                                            |      1 |       0 |       0 |        1 |
| tests/test_irshift.py                                            | test_irshift_edge_cases                                                 |      1 |       0 |       0 |        1 |
| tests/test_isnan.py                                              | test_isnan                                                              |      1 |       0 |       0 |        1 |
| tests/test_isnan.py                                              | test_isnan_backward_non_differentiable                                  |      1 |       0 |       0 |        1 |
| tests/test_kron.py                                               | test_kron                                                               |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                              | test_less_                                                              |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                              | test_less_scalar_                                                       |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                              | test_less__low_precision                                                |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                              | test_less_scalar__low_precision                                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_householder_product.py                         | test_linalg_householder_product                                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_householder_product.py                         | test_linalg_householder_product_batched                                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_lu.py                                          | test_linalg_lu                                                          |      1 |       0 |       0 |        1 |
| tests/test_linalg_lu.py                                          | test_linalg_lu_out                                                      |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                 | test_edge                                                               |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                 | test_1d_rejected                                                        |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                 | test_same_dim_rejected                                                  |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                 | test_unsupported_ord_rejected                                           |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                 | test_out                                                                |      1 |       0 |       0 |        1 |
| tests/test_linalg_slogdet.py                                     | test_linalg_slogdet                                                     |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward                                                    |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward_grad_input_only                                    |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward_grad_weight_only                                   |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward_grad_bias_only                                     |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal                                                         |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_params                                                  |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_moments                                                 |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_moments_large_std                                       |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_large_shapes                                            |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                          | test_logaddexp                                                          |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                          | test_logaddexp_out                                                      |      1 |       0 |       0 |        1 |
| tests/test_logit.py                                              | test_logit                                                              |      1 |       0 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_                                                             |      1 |       0 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_out                                                          |      1 |       0 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_out_non_contiguous_out                                       |      1 |       0 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH                                                                 |      1 |       0 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH_non_contiguous                                                  |      1 |       0 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH_write_through_view                                              |      1 |       0 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH_1d_raises                                                       |      1 |       0 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_mask_type_2                                         |      1 |       0 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_mask_type_1                                         |      1 |       0 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_mask_type_0                                         |      1 |       0 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_dispatch                                            |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power                                                       |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power_negative                                              |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power_out                                                   |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_tensor                                                  |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar                                                  |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_tensor                                                  |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_scalar                                                  |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_int                                              |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_int_float_scalar                                 |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_bool                                             |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_scalar_float                                            |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_tensor_                                                 |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_                                                 |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_inplace_tuning                                   |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_broadcast_shape                                                |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar                                            |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar_dtypes                                     |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar_inplace                                    |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_grid_meta_review                                       |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_grid_stride_review                                     |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_noncontiguous_scalar_allocates_one_output                      |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_runtime_layouts_and_strided_output                             |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_inplace_strided_broadcast_once                                 |      1 |       0 |       0 |        1 |
| tests/test_nan_to_num_.py                                        | test_nan_to_num_                                                        |      1 |       0 |       0 |        1 |
| tests/test_nan_to_num_.py                                        | test_nan_to_num__low_precision                                          |      1 |       0 |       0 |        1 |
| tests/test_ne_.py                                                | test_ne_                                                                |      1 |       0 |       0 |        1 |
| tests/test_ne_.py                                                | test_ne__low_precision                                                  |      1 |       0 |       0 |        1 |
| tests/test_ne_.py                                                | test_ne_scalar_                                                         |      1 |       0 |       0 |        1 |
| tests/test_ne_.py                                                | test_ne_scalar__low_precision                                           |      1 |       0 |       0 |        1 |
| tests/test_nested_sum_backward.py                                | test_nested_sum_backward                                                |      1 |       0 |       0 |        1 |
| tests/test_nested_sum_backward.py                                | test_nested_sum_backward_edge                                           |      1 |       0 |       0 |        1 |
| tests/test_nested_sum_backward.py                                | test_nested_sum_backward_non_contiguous                                 |      1 |       0 |       0 |        1 |
| tests/test_new_full.py                                           | test_new_full                                                           |      1 |       0 |       0 |        1 |
| tests/test_nll_loss_nd.py                                        | test_nll_loss_nd_forward                                                |      1 |       0 |       0 |        1 |
| tests/test_nll_loss_nd.py                                        | test_nll_loss_nd_backward                                               |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                             | test_normal_                                                            |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                             | test_normal_float_float_                                                |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                             | test_normal_float_tensor                                                |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                             | test_normal_tensor_float                                                |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                             | test_normal_honors_generator                                            |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                             | test_normal_tensor_tensor                                               |      1 |       0 |       0 |        1 |
| tests/test_one_hot.py                                            | test_one_hot                                                            |      1 |       0 |       0 |        1 |
| tests/test_one_hot.py                                            | test_one_hot_inference_mode                                             |      1 |       0 |       0 |        1 |
| tests/test_pad_enum.py                                           | test__pad_enum_constant                                                 |      1 |       0 |       0 |        1 |
| tests/test_pad_enum.py                                           | test__pad_enum_reflect                                                  |      1 |       0 |       0 |        1 |
| tests/test_pad_enum.py                                           | test__pad_enum_replicate                                                |      1 |       0 |       0 |        1 |
| tests/test_pad_enum.py                                           | test__pad_enum_circular                                                 |      1 |       0 |       0 |        1 |
| tests/test_pin_memory.py                                         | test_pin_memory                                                         |      1 |       0 |       0 |        1 |
| tests/test_pin_memory.py                                         | test_pin_memory_registered_on_composite_key                             |      1 |       0 |       0 |        1 |
| tests/test_pin_memory.py                                         | test_pin_memory_preserves_already_pinned_storage                        |      1 |       0 |       0 |        1 |
| tests/test_polygamma.py                                          | test_polygamma                                                          |      1 |       0 |       0 |        1 |
| tests/test_polygamma.py                                          | test_polygamma_wide_domain                                              |      1 |       0 |       0 |        1 |
| tests/test_polygamma.py                                          | test_polygamma_out                                                      |      1 |       0 |       0 |        1 |
| tests/test_polygamma.py                                          | test_polygamma_                                                         |      1 |       0 |       0 |        1 |
| tests/test_randn.py                                              | test_randn                                                              |      1 |       0 |       0 |        1 |
| tests/test_reflection_pad1d_backward.py                          | test_reflection_pad1d_backward                                          |      1 |       0 |       0 |        1 |
| tests/test_relu6_.py                                             | test_relu6_                                                             |      1 |       0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                         | test_replication_pad3d_backward                                         |      1 |       0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                         | test_replication_pad3d_backward_rejects_mismatched_leading_shape        |      1 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                           | test_rms_norm                                                           |      1 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                           | test_rms_norm_ascend_core_dim_boundary                                  |      1 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                           | test_rms_norm_ascend_core_dim_capped                                    |      1 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                           | test_rms_norm_ascend_small_shapes                                       |      1 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                           | test_rms_norm_ascend_review_empty                                       |      1 |       0 |       0 |        1 |
| tests/test_rms_norm.py                                           | test_rms_norm_ascend_review_weight_gradient                             |      1 |       0 |       0 |        1 |
| tests/test_rot90.py                                              | test_rot90                                                              |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise_functional.py                        | test_rrelu_with_noise_functional                                        |      1 |       0 |       0 |        1 |
| tests/test_scalar_tensor.py                                      | test_scalar_tensor                                                      |      1 |       0 |       0 |        1 |
| tests/test_select_backward.py                                    | test_select_backward                                                    |      1 |       0 |       0 |        1 |
| tests/test_select_backward.py                                    | test_select_backward_non_contiguous                                     |      1 |       0 |       0 |        1 |
| tests/test_select_backward.py                                    | test_select_backward_small_and_edge                                     |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                               | test_sign                                                               |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                               | test_sign_out                                                           |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                               | test_sign_                                                              |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                               | test_sign__noncontiguous                                                |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                               | test_sign_special_values                                                |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                               | test_sign_noncontiguous                                                 |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                               | test_sign_out_noncontiguous                                             |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                               | test_sign_out_resizes_empty_tensor                                      |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                               | test_sign_out_rejects_mismatched_dtype                                  |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                               | test_sign_empty                                                         |      1 |       0 |       0 |        1 |
| tests/test_sign.py                                               | test_sign_rejects_complex                                               |      1 |       0 |       0 |        1 |
| tests/test_slice_scatter.py                                      | test_slice_scatter                                                      |      1 |       0 |       0 |        1 |
| tests/test_slice_scatter.py                                      | testslice_scatter_with_self_overlapping_input                           |      1 |       0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                              | test_slow_conv_transpose3d                                              |      1 |       0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                              | test_slow_conv_transpose3d_bias                                         |      1 |       0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                              | test_slow_conv_transpose3d_strided_bias                                 |      1 |       0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                              | test_slow_conv_transpose3d_output_padding_dilation                      |      1 |       0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                              | test_slow_conv_transpose3d_scalar_stride                                |      1 |       0 |       0 |        1 |
| tests/test_sort.py                                               | test_sort                                                               |      1 |       0 |       0 |        1 |
| tests/test_sort.py                                               | test_sort_stable                                                        |      1 |       0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py                 | test_sparse_compressed_tensor_with_dims                                 |      1 |       0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py                 | test_sparse_compressed_tensor_with_dims_zero_nnz                        |      1 |       0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py                 | test_sparse_compressed_tensor_with_dims_fill_matches_validated          |      1 |       0 |       0 |        1 |
| tests/test_spdiags.py                                            | test_spdiags_single_diagonal                                            |      1 |       0 |       0 |        1 |
| tests/test_spdiags.py                                            | test_spdiags_multiple_diagonals                                         |      1 |       0 |       0 |        1 |
| tests/test_spdiags.py                                            | test_spdiags_various_offsets                                            |      1 |       0 |       0 |        1 |
| tests/test_spdiags.py                                            | test_spdiags_non_square                                                 |      1 |       0 |       0 |        1 |
| tests/test_spdiags.py                                            | test_spdiags_empty                                                      |      1 |       0 |       0 |        1 |
| tests/test_spdiags.py                                            | test_spdiags_layouts                                                    |      1 |       0 |       0 |        1 |
| tests/test_spdiags.py                                            | test_spdiags_1d_scalar_promotion                                        |      1 |       0 |       0 |        1 |
| tests/test_spdiags.py                                            | test_spdiags_offsets_dtype                                              |      1 |       0 |       0 |        1 |
| tests/test_spdiags.py                                            | test_spdiags_duplicate_offsets                                          |      1 |       0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                     | test_special_chebyshev_polynomial_w                                     |      1 |       0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                     | test_special_chebyshev_polynomial_w_out_of_domain                       |      1 |       0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                     | test_special_chebyshev_polynomial_w_out                                 |      1 |       0 |       0 |        1 |
| tests/test_special_i0.py                                         | test_special_i0                                                         |      1 |       0 |       0 |        1 |
| tests/test_special_i0.py                                         | test_special_i0_out                                                     |      1 |       0 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                    | test_dense_transpose_detection_matches_torch                            |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                    | test_fp16_router_gemm_uses_ppu                                          |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                    | test_fp16_nt_router_gemm_without_aiu                                    |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                    | test_mm_reuses_column_major_gemv                                        |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                    | test_addmm_column_major_gemv_split_k                                    |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                    | test_split_reducer_uses_this_launch_metadata_without_rebuilding_configs |      0 |       1 |       0 |        1 |
| tests/test_act_quant.py                                          | test_act_quant_triton                                                   |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_fp8_full_reduction                                            |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                               | test_amin__fp8_full_reduction                                           |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_backward_single_kernel                                        |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                             | test_argmax_all_nan_full_vocab                                          |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                             | test_argmax_all_nan_mid_vocab                                           |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                             | test_argmax_partial_nan_is_in_range                                     |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                             | test_argmax_small_n_all_nan_is_in_range                                 |      0 |       1 |       0 |        1 |
| tests/test_convolution_double_backward.py                        | test_convolution_double_backward                                        |      0 |       1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py         | test_fake_quantize_learnable_per_channel_affine_transposed              |      0 |       1 |       0 |        1 |
| tests/test_fused_dropout_backward.py                             | test_fused_dropout_backward_flat                                        |      0 |       1 |       0 |        1 |
| tests/test_fused_dropout_backward.py                             | test_fused_dropout_backward_shapes                                      |      0 |       1 |       0 |        1 |
| tests/test_fused_dropout_backward.py                             | test_fused_dropout_backward_non_contiguous                              |      0 |       1 |       0 |        1 |
| tests/test_heaviside_.py                                         | test_heaviside__unsupported_dtype                                       |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_int32_wide_bound                                         |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_inplace_rejects_expanded_destination                     |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_bf16_repeated_exact_sum                                  |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_bf16_high_precision_reference                            |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_alias_byte_ranges                                        |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_empty_validates_alpha                                    |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_layout_contract                                          |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_empty_contract                                           |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_rejects_invalid_metadata                                 |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_scalar_contract                                          |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_alias_contract                                           |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_lazy_negative_values                                     |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_lazy_negative_index                                      |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_inplace_alias_views                                      |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_revalidates_mutated_index                                |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_rejects_device_mismatch                                  |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_large_source_address                                     |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_bf16_preserves_fp32_alpha                                |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_fp16_rejects_finite_alpha_overflow                       |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_fp16_accepts_explicit_nonfinite_alpha_empty              |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_singleton_noncanonical_stride                            |      0 |       1 |       0 |        1 |
| tests/test_less_.py                                              | test_less__fp8_rejected                                                 |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                     | test_linalg__powsum                                                     |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                     | test_linalg__powsum_dtype_and_public_api                                |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                     | test_linalg__powsum_integer_input_with_float_dtype                      |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                     | test_linalg__powsum_complex                                             |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                     | test_linalg__powsum_empty                                               |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                     | test_linalg__powsum_noncontiguous                                       |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                     | test_linalg__powsum_scalar                                              |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                     | test_linalg__powsum_special_values                                      |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                     | test_linalg__powsum_invalid_dim                                         |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                 | test_2d                                                                 |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                 | test_2d_keepdim                                                         |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                 | test_batch                                                              |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                 | test_batch_nondefault_dim                                               |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                 | test_dtype_param                                                        |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                 | test_large                                                              |      0 |       1 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH_complex                                                         |      0 |       1 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH_0d_warns_and_conjugates                                         |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_rejects_mismatched_k_before_launch                   |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_valid_dimensions_match_reference                     |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_matches_fp64_and_keeps_default_configs               |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_registered_aten_path                                 |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                       | test_tuned_linear_capture_and_two_replays                               |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                       | test_parameter_metadata_and_values_preserved                            |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                       | test_public_selection_exclusion_branches                                |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                       | test_selection_metadata_rejections                                      |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                       | test_tuned_numerical_boundaries                                         |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                       | test_tuned_nonfinite_inputs                                             |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8                                                        |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_repeated_outputs                              |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_prequantized                                  |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_large_k_scales                                |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_skinny_epilogue                               |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_dense_reuse                                   |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_graph_updates                                          |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_scalar_graph_updates                          |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_empty                                                  |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_output_dtype                                           |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_independent_and_invalid_out                            |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_broadcast                                     |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_invalid_inputs_and_scales                              |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_scalar_shapes                                          |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_scaled_mm_interface                           |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_default_dtype                                 |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_invalid_epilogue                              |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_strided_epilogue                              |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_hopper_external_scales                                 |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_hopper_torch_interface                                 |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_hopper_torch_rowwise                                   |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_fp8                                                            |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_mthreads_fp8_overflow                                          |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_fp8_                                                           |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_contiguous_alias_expanded                                      |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_complex                                                |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_float_tensor                                           |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_int_tensor                                             |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_int_scalar                                             |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_hopper_broadcast_survives_monkeypatched_next_power_of_2        |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_metax_fp8_broadcast_signed_zero                                |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_metax_fp8_scalar_signed_zero                                   |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_metax_e5m2_overflow_rounding                                   |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_outer_broadcast_survives_int_only_next_power_of_2              |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_basic                                                 |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_broadcast                                             |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_noncontiguous_and_selective                           |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_mixed_dtype                                           |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_complex                                               |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_registered_dispatch                                   |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_fused_kernel_count                                    |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_small_numel_wide_storage_span                                  |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_wide_nd_stride_after_narrow_layout                             |      0 |       1 |       0 |        1 |
| tests/test_pin_memory.py                                         | test_pin_memory_musa_input_ids                                          |      0 |       1 |       0 |        1 |
| tests/test_randn.py                                              | test_randn_large_output_offsets                                         |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                               | test_scaled_grouped_mm_v2                                               |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                               | test_scaled_grouped_mm_v2_tensor_wise                                   |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                               | test_scaled_grouped_mm_v2_out_dtype_default                             |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                               | test_scaled_grouped_mm_v2_use_fast_accum                                |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                               | test_scaled_grouped_mm_v2_rejects_bias                                  |      0 |       1 |       0 |        1 |
| tests/test_scaled_grouped_mm_v2.py                               | test_scaled_grouped_mm_v2_matches_native                                |      0 |       1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                | test_accuracy_adaptive_max_pool3d_empty_output                          |      0 |       0 |       1 |        1 |
| TOTAL                                                            |                                                                         |    370 |     120 |       1 |      491 |
|                    filepath                     |                                function                                | passed | skipped | SUBTOTAL |
| ----------------------------------------------- | ---------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_special_log_softmax.py               | test_special_log_softmax                                               |      1 |       0 |        1 |
| tests/test_special_log_softmax.py               | test_special_log_softmax_large_n                                       |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py | test_special_scaled_modified_bessel_k1                                 |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py | test_special_scaled_modified_bessel_k1_out                             |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py | test_special_scaled_modified_bessel_k1_edge_cases                      |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_broadcast                                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_out                                                  |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_tensor_scalar                                        |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_tensor_scalar_out                                    |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_scalar_tensor                                        |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_scalar_tensor_out                                    |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_special_values                                       |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_numerical_regimes                                    |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_negative_noninteger_q                                |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_integer_promotion                                    |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_half_bfloat16_promotion                              |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_rejects_native_low_precision                         |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_out_exact_alias                                      |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_out_partial_overlap_rejected                         |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_out_casts_after_float_compute                        |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_q_gradient                                           |      1 |       0 |        1 |
| tests/test_special_zeta.py                      | test_special_zeta_x_gradient_is_not_implemented                        |      1 |       0 |        1 |
| tests/test_swapaxes.py                          | test_swapaxes                                                          |      1 |       0 |        1 |
| tests/test_swapaxes.py                          | test_swapaxes_negative_dims                                            |      1 |       0 |        1 |
| tests/test_swapaxes.py                          | test_swapaxes_non_contiguous                                           |      1 |       0 |        1 |
| tests/test_swapaxes.py                          | test_swapaxes_scalar_and_empty                                         |      1 |       0 |        1 |
| tests/test_swapaxes.py                          | test_swapaxes_storage_offset_preserved                                 |      1 |       0 |        1 |
| tests/test_swapaxes.py                          | test_swapaxes_shares_storage                                           |      1 |       0 |        1 |
| tests/test_swapaxes.py                          | test_swapaxes_autograd                                                 |      1 |       0 |        1 |
| tests/test_swapaxes.py                          | test_swapaxes_invalid_axes                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                          | test_swapaxes_dispatch_reaches_gems_impl                               |      1 |       0 |        1 |
| tests/test_tan.py                               | test_tan                                                               |      1 |       0 |        1 |
| tests/test_tan.py                               | test_tan_                                                              |      1 |       0 |        1 |
| tests/test_threshold.py                         | test_threshold                                                         |      1 |       0 |        1 |
| tests/test_threshold.py                         | test_threshold_backward                                                |      1 |       0 |        1 |
| tests/test_transpose_.py                        | test_transpose_                                                        |      1 |       0 |        1 |
| tests/test_transpose_.py                        | test_transpose__non_contiguous                                         |      1 |       0 |        1 |
| tests/test_transpose_.py                        | test_transpose__permuted                                               |      1 |       0 |        1 |
| tests/test_transpose_.py                        | test_transpose__same_dim                                               |      1 |       0 |        1 |
| tests/test_transpose_.py                        | test_transpose__int_and_bool                                           |      1 |       0 |        1 |
| tests/test_transpose_.py                        | test_transpose__invalid_dims                                           |      1 |       0 |        1 |
| tests/test_true_divide.py                       | test_true_divide                                                       |      1 |       0 |        1 |
| tests/test_true_divide.py                       | test_true_divide_broadcast_singleton_axis                              |      1 |       0 |        1 |
| tests/test_true_divide.py                       | test_true_divide_inplace_router_normalization                          |      1 |       0 |        1 |
| tests/test_true_divide.py                       | test_true_divide_                                                      |      1 |       0 |        1 |
| tests/test_true_divide.py                       | test_true_divide_out                                                   |      1 |       0 |        1 |
| tests/test_true_divide.py                       | test_true_divide_tensor_scalar                                         |      1 |       0 |        1 |
| tests/test_true_divide.py                       | test_true_divide_tensor_scalar_                                        |      1 |       0 |        1 |
| tests/test_true_divide.py                       | test_true_divide_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_true_divide.py                       | test_true_divide_tensor_dispatch                                       |      1 |       0 |        1 |
| tests/test_true_divide.py                       | test_true_divide_tensor_inplace_dispatch                               |      1 |       0 |        1 |
| tests/test_uniform.py                           | test_uniform_                                                          |      1 |       0 |        1 |
| tests/test_uniform.py                           | test_uniform                                                           |      1 |       0 |        1 |
| tests/test_uniform.py                           | test_uniform_rejects_inverted_interval                                 |      1 |       0 |        1 |
| tests/test_uniform.py                           | test_uniform_upper_bound_zero                                          |      1 |       0 |        1 |
| tests/test_unsafe_masked_index.py               | test_unsafe_masked_index                                               |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward                                      |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_grad_input                           |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_edges                                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_grad_input_resize                    |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_grad_input_errors                    |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_invalid                              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_scale_contract                       |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_deterministic                        |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_clamped_scale_cpu_reference          |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_grad_input_channels_last             |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_channels_last_cache_reuse            |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_grad_input_channels_last_cache_reuse |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_nonfinite_cpu_reference              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_extreme_positive_scales              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py | test_upsample_nearest_exact3d_backward                                 |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py | test_upsample_nearest_exact3d_backward_noncontiguous                   |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py | test_upsample_nearest_exact3d_backward_grad_input                      |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_fresh_tensor                                              |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_bumps_on_inplace_ops                                      |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_inplace_under_no_grad                                     |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_views_share_base_counter                                  |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_noncontiguous_and_strided_views                           |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_dtype_sweep                                               |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_sparse_layouts                                            |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_inference_mode_raises                                     |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_meta_tensor                                               |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_matches_reference_table                                   |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_dispatch_sentinel_composite_key                           |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_disjoint_from_native_neighbors                            |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_non_tensor_input                                          |      1 |       0 |        1 |
| tests/test_version.py                           | test_version_bump_sequence_matches_native                              |      1 |       0 |        1 |
| tests/test_xor.py                               | test_xor                                                               |      1 |       0 |        1 |
| tests/test_xor.py                               | test_xor_scalar                                                        |      1 |       0 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py | test_stage_deepseek_v4_mega_moe_inputs_accuracy                        |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py | test_stage_deepseek_v4_mega_moe_inputs_rejects_bad_hidden_size         |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_fp64_opmath                          |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py      | test_upsample_bilinear2d_backward_unsupported_fp64                     |      0 |       1 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py | test_upsample_nearest_exact3d_backward_uint8                           |      0 |       1 |        1 |
| TOTAL                                           |                                                                        |     89 |       5 |       94 |
