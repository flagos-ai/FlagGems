|                                filepath                                |                                function                                | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_benchmark_recording.py                                 | test_supported_timings_survive_partial_skips                           |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                                 | test_later_parameter_cannot_hide_failure                               |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                                 | test_teardown_failure_overrides_successful_call                        |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                                 | test_all_skipped_parameters_remain_skipped                             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                                 | test_reference_only_reporting_is_unchanged                             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                                 | test_recording_disabled_leaves_results_untouched                       |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_preserves_values_and_metadata                          |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_observes_view_values_without_mutation                  |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_rejects_changed_values                                 |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_rejects_wrong_shape                                    |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_rejects_wrong_dtype                                    |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_rejects_wrong_device                                   |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_allows_host_only_contracts                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py              | test_official_triton_replay_uses_fixed_retry_count                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py              | test_official_triton_vendor_backend_uses_graph_replay                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py              | test_official_triton_unsupported_replay_falls_back_to_event            |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d                                               |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public                                        |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_out                                           |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_4d_input                                      |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_dispatch_kernels                              |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_out_4d_input                                  |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public_out_overload                           |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public_out_overload_4d_input                  |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public_backward                               |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                              | test__pin_memory                                                       |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                              | test__pin_memory_registered_on_cpu_key                                 |      1 |      0 |       0 |        1 |
| tests/test__weight_norm.py                                             | test_underscore_weight_norm                                            |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool1d.py                                      | test_accuracy_adaptive_avg_pool1d_forward                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d_backward.py                             | test_adaptive_max_pool3d_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_addcdiv_.py                                                 | test_addcdiv_                                                          |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_real_dtypes                                               |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_0d                                                        |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_1d_matches_native_error                                   |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_mutation_through_view                                     |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_matches_native_view_table                                 |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_diagnostics_parity                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax                                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_accuracy_aminmax_no_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax                                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_zero                                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_inf                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_int                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_nan                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_out_resizes_and_aliases                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_out_rejects_mismatch                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_empty_matches_aten                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_coordinate_view                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_no_dim_strided                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_strided_nan                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_empty_axis                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_wide_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_strided_out                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_sampled_rows                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_out_alias                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_out_contract                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_negative_output                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_validate_both_outputs_before_write                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_inference_output_guard                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_shared_output_version                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_private_output_version                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_grid_stride                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_column_tail                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_overlapping_tail                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_odd_row_pairs                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_same_out                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_legacy_double_nan                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_ties                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_zero_ties_in_tail                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_selective_gradient                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_registered_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_negative_views                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_rounded_ties                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_noncontiguous_and_nan                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_single_kernel                                    |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos                                                            |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_                                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_byte_promote                                               |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos__integer_rejects                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_range                                                      |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_int_promote                                                |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_noncontig                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_zero_size                                                  |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                                   | test_argmin                                                            |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh                                                             |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_various_sizes                                               |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_edge_cases                                                  |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_empty_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_accuracy_asinh_out                                                |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_                                                            |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh__empty_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_complex                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_zero_dim                                      |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_one_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_two_dim_identity                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_high_rank_identity                            |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_alias_semantics                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_dtype_neutrality                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_zero_sized                                    |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_dispatch_stability                            |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py                                | test_batch_norm_backward_elemt                                         |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits                                  |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_mean                             |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_sum                              |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_weight                           |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_pos_weight                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                                        | test_bitwise_or_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                                          | test_blackman_window                                                   |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                                          | test_blackman_window_periodic                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_cpu                                                   |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                                                    | test_cdist                                                             |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                                                    | test_cdist_batched_mm                                                  |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_channel_shuffle_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_real_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_uses_gems_compute                                        |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_keeps_first_order_contract                               |      1 |      0 |       0 |        1 |
| tests/test_clamp_nan.py                                                | test_clamp_scalar_nonfinite_contract                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_nan.py                                                | test_clamp_tensor_bound_nonfinite_contract                             |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_index_layouts                                    |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_index_layouts                                |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy                                                  |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out                                              |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_spec_shapes                                      |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_spec_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_value_ranges                                     |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_value_ranges                                 |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_empty_bsr                                        |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_empty_bsr                                    |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_unchecked_uncoalesced                            |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_unchecked_uncoalesced                        |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_nan_inf_values                                   |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_negative_dense                                   |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_negative_csc                                     |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_negative_coo                                     |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_negative_non_tensor                              |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_negative_dense                               |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_negative_coo                                 |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_negative_wrong_dtype                         |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_noncontiguous_source                             |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_noncontiguous_out                            |      1 |      0 |       0 |        1 |
| tests/test_conj_physical_.py                                           | test_conj_physical_                                                    |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d.py                                         | test_conv_depthwise3d                                                  |      1 |      0 |       0 |        1 |
| tests/test_convert_weight_to_int4pack.py                               | test_convert_weight_to_int4pack                                        |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize                                              |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_int                                          |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_out                                          |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_identity_and_metadata                        |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_same_tensor_noop                             |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_cast                                         |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_strides                                      |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_out_alias                                    |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_out_options                                  |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_broadcast                                       |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_eps_clamp                                       |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                                   | test_cummin                                                            |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                                   | test_cummin_with_nan                                                   |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_sparse_coo                                              |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_sparse_compressed                                       |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_matches_reference_table                                 |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_disjoint_from_native_neighbors                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward_autograd                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward_misaligned_storage_offset               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward_identical_dims_raise                    |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward_empty_diagonal                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward_use_gems_entry                          |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                               | test_accuracy_dim_arange                                               |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                               | test_accuracy_dim_arange_multi_dim                                     |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                               | test_accuracy_dim_arange_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                               | test_accuracy__dim_arange_error_behavior                               |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack                                                            |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_int_bool                                                   |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_zero_sized                                                 |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_element_order                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_nan_inf                                                    |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_mixed_dtype_promotion                                      |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_rejects_mismatched_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_rejects_empty_list                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_rejects_non_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag                                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_forward_only                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_single_bag                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_single_index                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_strided_weighted                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_mixed_indices_negative_padding                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_native_abi                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_ascend_short_bags                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_nonfinite_and_ties                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_empty_table                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_invalid_values                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_invalid_after_warmup                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_invalid_metadata                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_default                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_default_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty_permuted                                                    |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty                                                             |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty_default_dtype                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp                                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp_                                                              |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py      | test_fake_quantize_learnable_per_channel_affine_backward               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py      | test_fake_quantize_learnable_per_channel_affine_backward_extreme       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py       | test_fake_quantize_per_tensor_affine_cachemask_backward                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py       | test_fake_quantize_per_tensor_affine_cachemask_backward_mask_semantics |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py       | test_fake_quantize_per_tensor_affine_cachemask_backward_noncontiguous  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py       | test_fake_quantize_per_tensor_affine_cachemask_backward_empty          |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix                                                               |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_byte                                                          |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_range                                                         |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_integer_identity                                              |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_infinite_values                                               |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_noncontiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_empty_and_zero_dim                                            |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                             | test_float_power_                                                      |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                             | test_float_power_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_list                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_zero_tensor                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_inf_tie                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_inf_tie_large                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_nan                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_mixed_dtypes                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_ord0_raises                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_length_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_int_rejected                                |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp                                                             |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_special_values                                     |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_expanded_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_dispatch_registration                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw__tensor_lr                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_amp                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_mixed_state                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_channels_last                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_many_tensors                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_invalid                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_invalid_hyperparameter                                |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_optimizer                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_graph                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_launch_boundaries                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_bias_correction                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_invalid_lr_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_bulk_validation                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_storage_offsets                                       |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                                   | test_gather                                                            |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                                   | test_gather_strided_index                                              |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                                   | test_gather_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8                                                 |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_native                      |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_int8_extremes               |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_pipeline                    |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_changing_expert_rows        |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                               | test_hardshrink                                                        |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                               | test_hardshrink_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_backward.py                                        | test_hardtanh_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct                                         |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct_with_range                              |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct_with_weight                             |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct_with_density                            |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bins_tensor                                    |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bins_tensor_nonuniform                         |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac                                                           |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_boundary_x_zero                                           |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_boundary_a_one                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_boundary_large_x                                          |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_extreme_asym                                              |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_extreme_asym_large                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_inf_nan                                                   |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_extreme_ratios                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_large_a_small_x                                           |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_series_cf_boundary                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_asym_threshold                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_large_a_moderate_x                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_log_uniform                                               |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_composed_baseline_matches_torch                           |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_                                                       |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_strides                                                |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_strided_graph                                          |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_out_of_range_leaves_input_unchanged                    |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_int32_dim0_views                                       |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner                                                             |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_1d_dot                                                      |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_matvec                                                      |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_empty_contraction                                           |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_2d                                                          |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_dtype_mismatch                                              |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_contraction_mismatch                                        |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                               | test_is_nonzero                                                        |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                               | test_is_nonzero_exception                                              |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                                 | test_isposinf                                                          |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                                 | test_isposinf_int                                                      |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm                                                 |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm                                                        |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_fp32_affine                                            |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_statistics                                      |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_large_m                                       |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_output_mask                                   |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_from_forward                                  |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_direct_empty_statistics                                |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_operator_contract_layer_norm_empty_statistics                     |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_operator_contract_layer_norm_fp32_forward_backward                |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_operator_contract_layer_norm_narrow_fp32_rows                     |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_empty_affine_contract                         |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_negative_view                                          |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal                                                        |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_byte                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_byte                                            |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_float_range                                            |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_int_range                                              |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_same_value_extremes                                    |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_float_range                                     |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_int_range                                       |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_float_params                                    |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_int_params                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                          | test_linalg_cholesky                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                          | test_linalg_cholesky_upper                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                          | test_linalg_cholesky_batch                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_batched                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_partial_grads                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_fewer_reflectors              |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_noncontiguous                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_single_reflector              |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_empty                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                       | test_linalg_lu_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                       | test_linalg_lu_backward_matches_native                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                       | test_linalg_lu_backward_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                       | test_linalg_lu_backward_forward_unchanged                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_common                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_large                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_out_parameter                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_linalg_matrix_power_out                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_out_missing_raises                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_invalid_shape_rejected                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_lower_left                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_upper_left                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_right                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_unitriangular                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_batched                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_batched_multiblock                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_grid_above_core_count                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_linalg_solve_triangular_out                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_empty                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_large_n_f64                                                       |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                                 | test_linspace                                                          |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                              | test_log_normal_                                                       |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                              | test_log_normal__empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_positive_definite                                          |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_batch                                                      |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_negative_and_singular                                      |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_tiny_nonzero_pivots                                        |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_noncontiguous_and_exported_api                             |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_ascend_pivot_signs                                         |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_rejects_autograd                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_errors                                                     |      1 |      0 |       0 |        1 |
| tests/test_logspace.py                                                 | test_logspace                                                          |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy                                                    |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_int                                                |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_noncontiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_out                                                |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_2d                                                         |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_3d                                                         |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_rank_cases                                                 |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_large_k                                                    |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_mismatched_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_incompatible_shapes                                        |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_scalar_operand                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_integral_input                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_registered_dispatch                                        |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_grad                                                       |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_out_resizes_buffer                                         |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_out_rank_cases                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_out_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_out_wrong_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                               | test_max_pool1d                                                        |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                               | test_max_pool1d_default_stride                                         |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                                        | test_mse_loss_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                                        | test_mse_loss_backward_scalar_grad                                     |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num                                                        |      1 |      0 |       0 |        1 |
| tests/test_native_channel_shuffle.py                                   | test_native_channel_shuffle                                            |      1 |      0 |       0 |        1 |
| tests/test_negative.py                                                 | test_negative                                                          |      1 |      0 |       0 |        1 |
| tests/test_negative.py                                                 | test_negative_low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_accuracy_nested_tensor_size                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_dispatch_stability                             |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_from_strided_buffer                            |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_empty_nested                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_scalar_nesting                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_cpu_nested                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_non_nested_error                               |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_registered_on_autograd_key                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter                                                         |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_                                                        |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_out_none                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_inplace_is_self                                         |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_rejects_out                                             |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_edge_values                                             |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_nan                                                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_infinity                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_small_values                                            |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero                                                           |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_exact_storage_and_tuple_axes                              |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_uses_aten_output_strides                                  |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_dynamic_tile_boundaries                                   |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_matrix_all_and_one_missing                                |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_dispatch_and_compute                                              |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_leaf_not_modified                                                 |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_saved_hooks_and_fresh_data                                        |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_zero_gradient_ownership                                           |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_normal_inplace_generator_dense_grad_and_version                   |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_normal_inplace_zero_backward_active_stream                        |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot                                                           |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_inference_mode                                            |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_wide                                                      |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_offset_and_reuse                                          |      1 |      0 |       0 |        1 |
| tests/test_pad.py                                                      | test_pad                                                               |      1 |      0 |       0 |        1 |
| tests/test_patch_util.py                                               | test_vllm_extension_legacy_and_stable_abi_fallback                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition                                           |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_rejects_nonpositive_tiles                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_rejects_nonpositive_max_grid              |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_codegen_config_balance_grid_defaults_off                          |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_codegen_config_accepts_balance_grid_opt_in                        |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_covers_each_tile_once                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_generated_wrapper_source_and_runtime_partition      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_cache_isolation                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_real_kernel_covers_non_power_of_two_tail            |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_tensor_                                                |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_scalar_                                                |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_scalar                                                        |      1 |      0 |       0 |        1 |
| tests/test_randn.py                                                    | test_randn                                                             |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_dispatch_and_autograd                                  |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal                                                        |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_                                                       |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_functional                                    |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_noncontiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_fp64_division_keeps_input_precision                               |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_fp64_pointwise_backward_and_strided_upstream_gradient             |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu                                                              |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_                                                             |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_boundary                                            |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_registered_fallthrough                              |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_nan_result                                          |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                               | test_replication_pad2d_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                               | test_replication_pad2d_backward_grad_input                             |      1 |      0 |       0 |        1 |
| tests/test_resolve_conj.py                                             | test_resolve_conj                                                      |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell                                            |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_non_contiguous                             |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_zero_sized                                 |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_invalid_input                              |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_autograd_graph                             |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_keyword_arguments                          |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval                                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval                                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_sampling                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_sampling                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_generator                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_generator                                |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval_is_side_effect_free                         |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_is_side_effect_free                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_aliasing                                         |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_aliasing                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_invalid_args                                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_invalid_args                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_ascend                                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_ascend                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides_ascend                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides_ascend                    |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_stream_advances_ascend             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_high_seed_ascend                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_replay_consistent_ascend            |      1 |      0 |       0 |        1 |
| tests/test_rwkv_mm_sparsity.py                                         | test_rwkv_mmsparsity                                                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward          |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward_mask     |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_add                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_multiply                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_add_                                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_multiply_                                          |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_vjp                                                               |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_registered_forward_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_index_autograd                                                    |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_fresh_gradients                                          |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_saved_tensor_hook_layout                                 |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_supplied_gradient                                          |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_scatter_preserves_native_layout                            |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_forward_preserves_storage_layout                                  |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_output_inplace_mutation_then_backward                             |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_dense_fused_forward_with_strided_source                           |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_plan_cache_is_bounded                                      |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu                                                              |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_edge_cases                                                   |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_forward_backward_edge                                        |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_                                                             |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_backward                                                     |      1 |      0 |       0 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_wide_integer_columns                                    |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_strided_out_dispatch                                    |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_column_batches                                          |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_complex_dtypes                                            |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_conjugate_bit_input                                       |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_dispatch_stability                                        |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                                   | test_arccos_range_fp8                                                  |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                                   | test_arccos_special_values_fp8                                         |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_tail_masks                                                 |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_nan_across_tiles                                           |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_noncontiguous                                              |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_scalar_empty_outer                                         |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_invalid                                                    |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_int64_nonlast                                              |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_flat_nan_precedes_neg_inf                                  |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_fp16_nonlast_dimension                                     |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                        | test_beam_search_score                                                 |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                        | test_beam_search_score_                                                |      0 |      0 |       1 |        1 |
| tests/test_bitwise_or_scalar.py                                        | test_bitwise_or_scalar_                                                |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double                                                       |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_strided                                               |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_special_values                                        |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_integer_limits                                        |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_autograd                                              |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_complex                                               |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_negative_view                                         |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_sparse                                                |      0 |      0 |       1 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_cached_launch_stream_and_fresh_values                    |      0 |      0 |       1 |        1 |
| tests/test_clamp_nan.py                                                | test_hygon_clamp_contiguous_tensor_nan                                 |      0 |      0 |       1 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_fp64                                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward                                          |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_dropout_pos_rejected                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_dropout_neg_degrades_to_zero             |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_scale                                    |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_attn_bias_shapes                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_dual_dim_bias                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_onesided_cumseq_rejected                 |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_varlen_rejected                          |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_value_head_dim                           |      0 |      0 |       1 |        1 |
| tests/test_dstack.py                                                   | test_dstack_mixed_real_complex                                         |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_hygon_alignment                                     |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_large_float64                                       |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_mthreads_launch                                     |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_iluvatar_max                                        |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_iluvatar_masked_indices                             |      0 |      0 |       1 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_ords                                        |      0 |      0 |       1 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_float64_unsupported                                |      0 |      0 |       1 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_native                                                |      0 |      0 |       1 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_alignment_classes                                     |      0 |      0 |       1 |        1 |
| tests/test_glu_jvp.py                                                  | test_glu_jvp                                                           |      0 |      0 |       1 |        1 |
| tests/test_glu_jvp.py                                                  | test_glu_jvp_non_contiguous                                            |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_dtypes_tails                                    |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_changing_expert_rows                            |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_fp8_partial_n_tile                              |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_fp8_single_row_tail_expert                      |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_async                       |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_gemv_cache_tail             |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes              |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_fp8_encodings              |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation          |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups     |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes              |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_pipeline                   |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation          |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups     |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_changing_expert_rows       |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_specialized_paths          |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_gemv_long_runs             |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_rejects_bad_input          |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_split_k_fallback           |      0 |      0 |       1 |        1 |
| tests/test_hygon_remainder_signed_divisors.py                          | test_hygon_remainder_signed_divisors                                   |      0 |      0 |       1 |        1 |
| tests/test_isposinf.py                                                 | test_isposinf_fp8                                                      |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_mthreads_outlier_mean                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_mthreads_vendor_dispatch                      |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_statistics_dtype_matches_aten                          |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_contract                                                |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_strides                                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_special_values                                          |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_real_shape                                              |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_errors                                                  |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_exact_segments                                          |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_core_shapes                                             |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_large_normalized_extents                                |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_saved_statistics_backward                              |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_fp32_statistics                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_nvidia_paths                                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_fp32_affine_noncontiguous                              |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_empty_rows                                             |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_operator_contract_layer_norm_fp64                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_operator_contract_layer_norm_fp64_backward                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_residual_f64                                                      |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_no_tle_fallback                                                   |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_dtype_and_endpoints                      |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_cpu_allocation_options                   |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_default_and_meta_device                  |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_invalid_zero_endpoints                   |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_existing_step_rejection                  |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_no_fill_launch_and_fresh_output          |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_meta_endpoints                           |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_meta_endpoint_rank_validation            |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_meta_allocation_options                  |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_meta_sparse_layout_rejected              |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                                   | test_logdet_fp64_large_batch_4x4                                       |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                                   | test_logdet_fp64_large_batch_4x4_nonfinite                             |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                                   | test_logdet_fp64_large_batch_4x4_stable_lu                             |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                                   | test_logdet_fp64_large_batch_4x4_pathological                          |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                                   | test_logdet_rejects_complex                                            |      0 |      0 |       1 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_complex                                            |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_rejects_mismatched_k_before_launch                  |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_valid_dimensions_match_reference                    |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_matches_fp64_and_keeps_default_configs              |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_registered_aten_path                                |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_tuned_linear_capture_and_two_replays                              |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_parameter_metadata_and_values_preserved                           |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_selection_exclusion_branches                               |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_selection_metadata_rejections                                     |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_tuned_numerical_boundaries                                        |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_tuned_nonfinite_inputs                                            |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8.py                                                  | test_mm_w8a8_mthreads_long_k_tail                                      |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8.py                                                  | test_mm_w8a8_mthreads_long_k_fp32                                      |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_special_values                                   |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_storage_offset                                   |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_fallback                                         |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_scalar_delegates                                 |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_metadata_delegates                               |      0 |      0 |       1 |        1 |
| tests/test_negative.py                                                 | test_negative_fp8                                                      |      0 |      0 |       1 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_complex_strided_predicate                                 |      0 |      0 |       1 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_musa_compact_provider                                     |      0 |      0 |       1 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_wide_column_offsets                                       |      0 |      0 |       1 |        1 |
| tests/test_normal_backward_.py                                         | test_nondefault_stream                                                 |      0 |      0 |       1 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_c588_dispatch                                             |      0 |      0 |       1 |        1 |
| tests/test_randn.py                                                    | test_randn_large_output_offsets                                        |      0 |      0 |       1 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_single_kernel                                 |      0 |      0 |       1 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_single_kernel                                       |      0 |      0 |       1 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_complex_rejected                           |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train                                            |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train                                    |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides                                   |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides                           |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_multi_device_ascend                |      0 |      0 |       1 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_current_stream_and_hooks                                 |      0 |      0 |       1 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_scatter_operand_device_guard                               |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_forward_contract                                       |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_grid_balance_shapes                                    |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_empty                                                  |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_special_values                                         |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_noncontiguous_uses_common_fallback                     |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_public_path_record                                     |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_inplace_keeps_alias                                    |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_direct_backward_stays_common                           |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_registrar_scope                                        |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_supported_contiguous_uses_single_route                 |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_large_noncontiguous_uses_generic_fallback              |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_fake_tensor_dispatch                                         |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_fake_dynamic_shape                                           |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_functional_fake_tensor                                       |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_meta_tensor                                                  |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_under_torch_compile                                          |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_under_torch_compile_no_grad_modes                            |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_fake_tensor_noncontiguous                                    |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_under_torch_compile_noncontiguous                            |      0 |      0 |       1 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_conjugate_view                                            |      0 |      1 |       0 |        1 |
| tests/test_pad.py                                                      | test_circular_padding_uses_cropped_region                              |      0 |      1 |       0 |        1 |
| tests/test_pad.py                                                      | test_circular_padding_negative_crop_on_strided_view                    |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                        |    531 |      3 |     161 |      695 |
|                       filepath                       |                                 function                                 | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_slice_scatter.py                          | test_slice_scatter                                                       |      1 |       0 |        1 |
| tests/test_slice_scatter.py                          | testslice_scatter_with_self_overlapping_input                            |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d                                               |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_bias                                          |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_strided_bias                                  |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_output_padding_dilation                       |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_scalar_stride                                 |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort                                                                |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_packed_merge_reuses_int64_index_buffer                              |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort_stable                                                         |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort_stable_odd_hiddensize                                          |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py     | test_sparse_compressed_tensor_with_dims                                  |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py     | test_sparse_compressed_tensor_with_dims_zero_nnz                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py     | test_sparse_compressed_tensor_with_dims_fill_matches_validated           |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_single_diagonal                                             |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_multiple_diagonals                                          |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_various_offsets                                             |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_non_square                                                  |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_empty                                                       |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_layouts                                                     |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_1d_scalar_promotion                                         |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_offsets_dtype                                               |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_duplicate_offsets                                           |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln                                                     |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_out                                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_edge_cases                                          |      1 |       0 |        1 |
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
| tests/test_std.py                                    | test_std_leading_axis_uneven_partials                                    |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std                                                                 |      1 |       0 |        1 |
| tests/test_std.py                                    | test_operator_contract_std_cancellation_and_correction                   |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_constant_non_power_of_two_count                                 |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_welford_empty_partial_identity                                  |      1 |       0 |        1 |
| tests/test_std.py                                    | test_operator_contract_std_empty_and_scalar                              |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_normalizes_dims                                                 |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_host_rejects_invalid_dims                                       |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_host_rejects_unsupported_dtype                                  |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_preserves_nonfinite_variance_for_dim_correction                 |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_scalar_explicit_dim                                             |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_backward_scalar_explicit_dim                                    |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_backward_real_degenerate_dof                                    |      1 |       0 |        1 |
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
| tests/test_topk.py                                   | test_topk_radix_tle_config_uses_large_fp32_shape_heuristic               |      1 |       0 |        1 |
| tests/test_topk.py                                   | test_topk_ascend_dsa                                                     |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_basic                                                     |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_with_reduction                                            |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_broadcast                                                 |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_large_reduction                                           |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_out                                                       |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_regressions                                      |      1 |       0 |        1 |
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
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa                                              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa_downsampling                                 |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa_non_contiguous                               |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa_empty_and_singleton                          |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py            | test_upsample_nearest3d_backward                                         |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py            | test_upsample_nearest3d_backward_with_scales                             |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py            | test_upsample_nearest3d_backward_grad_input                              |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander                                                              |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_non_contiguous                                               |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_int                                                          |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_int64_large                                                  |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_negative_values                                              |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_zero_n                                                       |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_negative_n                                                   |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_invalid_rank                                                 |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_output_dtype                                                 |      1 |       0 |        1 |
| tests/test_xor.py                                    | test_xor                                                                 |      1 |       0 |        1 |
| tests/test_xor.py                                    | test_xor_scalar                                                          |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort_scalar                                                         |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_empty                                                          |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_invalid_dim                                                    |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_singleton_does_not_alias_input                                 |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_singleton_noncontiguous_input                                  |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_rejects_oversized_logical_extent                               |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_preserves_signed_zero_bits                                     |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_mthreads_fp32_merge_matches_native_nan_and_signed_zero              |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_nan_ordering_is_path_independent                               |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_hygon_radix32_preserves_nan_and_signed_zero                         |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_metax_radix_preserves_nan_and_signed_zero                           |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_metax_dense_int64_merge_large_row_ties                              |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_hygon_long_wide_int64_key_path                                      |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w                                      |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out_of_domain                        |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out                                  |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_small_int                            |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_rejects_fp8                          |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out_small_int                        |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out_rejects_fp8                      |      0 |       1 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_scalar_float64_precision              |      0 |       1 |        1 |
| tests/test_std.py                                    | test_operator_contract_std_strided_fp64                                  |      0 |       1 |        1 |
| tests/test_std.py                                    | test_enflame_std_centered_native_paths                                   |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk                                                                |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_3d_lastdim                                                     |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_non_contiguous_input                                           |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_radix_tle_large_fp32_k256_correctness                          |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_thead_topk_runtime_width                                            |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_platform_topk                                                       |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_platform_topk_compiled_graph                                        |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_mthreads_topk_aten_registration                                     |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_gfx938_bf16_topk_graph                                              |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_basic                                            |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_reduction                                        |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_expand_broadcast                                 |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_expand_rounding                                  |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_noncontiguous_and_selective                      |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_registered_dispatch                              |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_fused_kernel_count                               |      0 |       1 |        1 |
| tests/test_vander.py                                 | test_vander_fp64                                                         |      0 |       1 |        1 |
| tests/test_vander.py                                 | test_vander_complex                                                      |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy                                          |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_dtype_mapping                            |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_values                                   |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_noncontiguous                            |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_transposed                               |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_high_rank_noncontiguous                  |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_expanded                                 |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_storage_offset                           |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_1d_strided                               |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_independent_storage                      |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_conj                                     |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_empty                                    |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_zero_dim                                 |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_error_paths                              |      0 |       1 |        1 |
| TOTAL                                                |                                                                          |    125 |      55 |      180 |
