|                         filepath                         |                                function                                | passed | failed | skipped | SUBTOTAL |
| -------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_prune_keywords.py                    | tests/ppu/test_gemm_prune_keywords.py                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                    | test_cuda_runtime_owns_visibility_and_tensor_operations                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                    | test_hip_runtime_uses_rocm_visibility_names_without_changing_torch_api |      0 |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                    | test_maca_runtime_uses_metax_visibility_without_changing_torch_api     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                    | test_musa_runtime_uses_mthreads_visibility_and_torch_api               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                    | test_runtime_rejects_missing_or_empty_device_api                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                    | test_runtime_metadata_keeps_architecture_separate_from_platform        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_device_runtime.py                    | test_runtime_resolves_benchmark_only_through_triton_boundary           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_published_regression.py              | test_published_regression                                              |      0 |      0 |       1 |        1 |
| tests/test_and_tensor.py                                 | test_and_tensor_non_contiguous                                         |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                              | test_w4a8_g128_matches_reference                                       |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                              | test_w4a8_g128_decode_is_repeatable                                    |      0 |      0 |       1 |        1 |
| tests/test_bernoulli_backward_.py                        | test_zero_backward_cached_launch_uses_forward_stream                   |      0 |      0 |       1 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_backward_cached_stream                           |      0 |      0 |       1 |        1 |
| tests/test_bernoulli_backward_.py                        | test_tensor_probability_double                                         |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                   | test_bmm_w8a8                                                          |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                   | test_bmm_w8a8_graph_replay                                             |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                   | test_bmm_w8a8_einsum_graph_full_range                                  |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                   | test_mthreads_bmm_w8a8_channel_dispatch                                |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                   | test_bmm_w8a8_rejects_mixed_fp8_int8                                   |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                   | test_channel_int8_bmm_keyword_config                                   |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                   | test_channel_int8_bmm_input_contract                                   |      0 |      0 |       1 |        1 |
| tests/test_clone.py                                      | test_clone_preserve_format_layout                                      |      0 |      0 |       1 |        1 |
| tests/test_clone.py                                      | test_clone_under_torch_compile                                         |      0 |      0 |       1 |        1 |
| tests/test_clone.py                                      | test_clone_wide_flat_offsets                                           |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                           | test_complex_backward_broadcast                                        |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                           | test_complex_backward                                                  |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                           | test_complex_backward_matches_parts                                    |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                           | test_complex_backward_reduces_parts                                    |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                           | test_complex_backward_noncontiguous_grad                               |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                           | test_complex_backward_permuted_3d                                      |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                           | test_complex_backward_empty                                            |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                           | test_complex_backward_no_shared_storage                                |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                           | test_complex_backward_conjugated_grad                                  |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                           | test_complex_backward_rejects_invalid_broadcast                        |      0 |      0 |       1 |        1 |
| tests/test_convolution_double_backward.py                | test_convolution_double_backward                                       |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                     | test_mthreads_cumsum_dense_transpose_output_layout                     |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                     | test_mthreads_cumsum_widened_loads                                     |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                     | test_mthreads_functional_row_scan_dtype_and_strided_view               |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                     | test_cumsum_view_rounding                                              |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                     | test_cumsum_scalar                                                     |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                     | test_cumsum_scalar_invalid_dim                                         |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                     | test_kunlunxin_cumsum_dtype_layout_contract                            |      0 |      0 |       1 |        1 |
| tests/test_embedding_renorm_.py                          | test_embedding_renorm_kunlunxin_requires_grad                          |      0 |      0 |       1 |        1 |
| tests/test_embedding_renorm_.py                          | test_embedding_renorm_kunlunxin_strided_indices                        |      0 |      0 |       1 |        1 |
| tests/test_embedding_renorm_.py                          | test_embedding_renorm_kunlunxin_index_bounds                           |      0 |      0 |       1 |        1 |
| tests/test_fp8_einsum.py                                 | test_accuracy_fp8_einsum                                               |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_reservations_interoperate_with_native_rand          |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_large_64bit_indexing                                |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_rejects_graph_capture_without_consuming_rng         |      0 |      0 |       1 |        1 |
| tests/test_gru_cell.py                                   | test_accuracy_gru_cell_complex_rejected                                |      0 |      0 |       1 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_conjugated_view                                      |      0 |      0 |       1 |        1 |
| tests/test_linalg_vander.py                              | test_linalg_vander_complex                                             |      0 |      0 |       1 |        1 |
| tests/test_linalg_vander.py                              | test_linalg_vander_with_N_complex                                      |      0 |      0 |       1 |        1 |
| tests/test_log1p.py                                      | test_log1p_float8                                                      |      0 |      0 |       1 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward_fused_kernel_count                                 |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                             | test_evas_masked_scatter_capture_bounds                                |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                             | test_masked_scatter_musa_short_source_preserves_destination            |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_strided_other                                           |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_strided_input                                           |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_backward.py                        | test_accuracy_max_pool3d_backward_channels_last_3d                     |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_backward.py                        | test_accuracy_max_pool3d_backward_float64                              |      0 |      0 |       1 |        1 |
| tests/test_mode.py                                       | test_mode_backward_large_tile_grid                                     |      0 |      0 |       1 |        1 |
| tests/test_multiply.py                                   | test_multiply_low_precision_fp8                                        |      0 |      0 |       1 |        1 |
| tests/test_not_equal.py                                  | test_not_equal_spec_fp8                                                |      0 |      0 |       1 |        1 |
| tests/test_pad_packed_sequence.py                        | test_pad_packed_sequence                                               |      0 |      0 |       1 |        1 |
| tests/test_pad_packed_sequence.py                        | test_pad_packed_sequence_padding                                       |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                         | test_rms_norm_w8a16_fp8_weight_updates                                 |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                         | test_rms_norm_w8a16_fp8_encodings                                      |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                         | test_rms_norm_w8a16_fp8                                                |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                         | test_rms_norm_w8a16_fp8_mthreads_shapes                                |      0 |      0 |       1 |        1 |
| tests/test_round.py                                      | test_round_fp8                                                         |      0 |      0 |       1 |        1 |
| tests/test_round.py                                      | test_round__fp8                                                        |      0 |      0 |       1 |        1 |
| tests/test_round.py                                      | test_round_out_fp8                                                     |      0 |      0 |       1 |        1 |
| tests/test_round.py                                      | test_round_decimals_half_scaled_tie                                    |      0 |      0 |       1 |        1 |
| tests/test_round.py                                      | test_round_backward_single_kernel                                      |      0 |      0 |       1 |        1 |
| tests/test_round.py                                      | test_round_decimals_aten_overload                                      |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                  | test_scaled_mm                                                         |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                  | test_scaled_mm_out                                                     |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                  | test_scaled_mm_empty                                                   |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                  | test_scaled_mm_schema                                                  |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                  | test_scaled_mm_fast_route                                              |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                  | test_scaled_mm_descriptor_dtype_switch                                 |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_tensor                                               |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_tensor_nan_inf                                       |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_tensor_sorter                                        |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_tensor_noncontiguous                                 |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_scalar                                               |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_tensor_out                                           |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_scalar_out                                           |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_byte_boundaries                                      |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_scalar_byte_boundaries                               |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_kunlunxin_staged_2d                                  |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_kunlunxin_staged_lengths                             |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_kunlunxin_staged_1d                                  |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_kunlunxin_staged_out                                 |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_kunlunxin_staged_noncontiguous_out                   |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_kunlunxin_staged_fallback                            |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                               | test_searchsorted_kunlunxin_mixed_dtype                                |      0 |      0 |       1 |        1 |
| tests/test_sin_backward.py                               | test_backward_input_device_guard                                       |      0 |      0 |       1 |        1 |
| tests/test_sin_backward.py                               | test_prepared_current_stream_and_hooks                                 |      0 |      0 |       1 |        1 |
| tests/core/test_override_name_mismatch.py                | test_unused_overrides_lists_injected_but_never_called                  |      1 |      0 |       0 |        1 |
| tests/core/test_override_name_mismatch.py                | test_unused_overrides_empty_once_the_candidate_runs                    |      1 |      0 |       0 |        1 |
| tests/core/test_override_name_mismatch.py                | test_unused_overrides_ignores_programmatic_overrides                   |      1 |      0 |       0 |        1 |
| tests/core/test_override_name_mismatch.py                | test_report_is_withheld_when_an_override_name_did_not_match            |      1 |      0 |       0 |        1 |
| tests/core/test_override_name_mismatch.py                | test_report_writer_is_untouched_when_every_override_matched            |      1 |      0 |       0 |        1 |
| tests/core/test_override_name_mismatch.py                | test_non_timing_modes_do_not_treat_overrides_as_mistakes               |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                   | test_fused_rms_norm_legal_tile_boundary_forward_backward               |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                   | test_fused_rms_norm_empty_forward_backward                             |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                   | test_ascend_fused_rms_norm_wide_bounded                                |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                   | test_fused_rms_norm_negative_view                                      |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16                                          |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_extreme_values                           |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_boundary                                 |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_nan                                      |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                             | test_gems_log_prefix                                                   |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                             | test_gems_log_logger                                                   |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool3d_backward.py               | test_adaptive_avg_pool3d_backward_grad_input                           |      1 |      0 |       0 |        1 |
| tests/test_add_relu_.py                                  | test_add_relu__tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_addmm_.py                                     | test_addmm_                                                            |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                 | test_alias_copy                                                        |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                 | test_alias_copy_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                 | test_alias_copy_out_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                 | test_alias_copy_out_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                 | test_alias_copy_low_precision                                          |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                 | test_and_tensor                                                        |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                 | test_and_tensor_bool                                                   |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                 | test_and_tensor_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                 | test_and_tensor_dtype_boundaries                                       |      1 |      0 |       0 |        1 |
| tests/test_archsinh.py                                   | test_arcsinh_                                                          |      1 |      0 |       0 |        1 |
| tests/test_arm_w4a8_g128.py                              | test_w4a8_g128_packer_rejects_invalid_contracts                        |      1 |      0 |       0 |        1 |
| tests/test_atan2_.py                                     | test_atan2_                                                            |      1 |      0 |       0 |        1 |
| tests/test_avg_pool1d.py                                 | test_avg_pool1d                                                        |      1 |      0 |       0 |        1 |
| tests/test_avg_pool1d.py                                 | test_avg_pool1d_default_stride                                         |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py        | test_batch_norm_gather_stats_with_counts                               |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_backward_real_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_backward_uses_gems_compute                                        |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_real_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_backward_                                               |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_backward__leaf_error_preserves_input                    |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_backward_strided_storage                                |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_zero_backward_results_are_independent                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_zero_backward_accumulates_into_existing_leaf_grad                 |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_backward_                                        |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_registered_bernoulli__gradient                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar_tensor.py                  | test_bitwise_and_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                        | test_bitwise_right_shift                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                        | test_bitwise_right_shift_                                              |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                   | test_channel_int8_bmm                                                  |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                   | test_channel_int8_bmm_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                   | test_bmm_w8a8_aligned                                                  |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                   | test_bmm_w8a8_einsum_shapes                                            |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                   | test_bmm_w8a8_rejects_non_int8                                         |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                   | test_channel_int8_bmm_output_arguments                                 |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                  | test_cast_Long                                                         |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                  | test_cast_Long_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                       | test_celu                                                              |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                       | test_celu_                                                             |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_expanded_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_strided_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_unused_chunk                                       |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_empty_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_more_chunks_than_elems                             |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_accumulates                                        |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_forward_is_a_view                                           |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_through_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone                                                             |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone_non_contiguous_values                                       |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone_autograd                                                    |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone_autograd_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone_capped_grid_unaligned_tail                                  |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone_ascend_large_shapes                                         |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                           | test_complex_backward_rejects_real_grad                                |      1 |      0 |       0 |        1 |
| tests/test_contiguous.py                                 | test_accuracy_contiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc_backward.py                          | test_conv_tbc_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_copysign_.py                                  | test_copysign_                                                         |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                            | test_cross_attention_matches_reference                                 |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                            | test_cross_attention_mask_contract                                     |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                            | test_fully_masked_rows_are_exact_zero                                  |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                            | test_noncontiguous_qkv_and_mask                                        |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                            | test_cross_attention_validation_contract                               |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                            | test_head_dimension_upper_bound                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                 | test_cudnn_convolution_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                 | test_cudnn_convolution_backward_shape_and_dtype                        |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_cumsum                                                            |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_cumsum_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_cumsum_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_ascend_cumsum_widened_block_carry                                 |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_ascend_cumsum_reuses_programs                                     |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_operator_contract_cumsum_column_grid                              |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_operator_contract_cumsum_out                                      |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_operator_contract_cumsum_empty_scalar_and_chunks                  |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_cumsum_out_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_cumsum_ascend_explicit_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_cumsum_ascend_scalar                                              |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                     | test_cumsum_ascend_scalar_invalid_dim                                  |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                     | test_keeps_declared_name_when_backend_is_available                     |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                     | test_uses_registered_privateuse1_name                                  |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                     | test_env_override_wins                                                 |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                     | test_falls_back_to_declared_name_without_privateuse1                   |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                     | test_torch_fl_ascend_binds_registered_runtime                          |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                     | test_native_ascend_uses_npu_before_torch_fl_registration               |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                     | test_explicit_vendor_keeps_existing_runtime_selection                  |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_functional                                       |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_negative_input                                   |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_igamma_precision                                 |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_use_gems_entry                                   |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                     | test_divide                                                            |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                     | test_divide_low_precision                                              |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                     | test_divide_value_ranges                                               |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                     | test_divide_low_precision_value_ranges                                 |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                     | test_divide_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                     | test_divide_sentinel_divisors                                          |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                     | test_divide_scalar_params                                              |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                     | test_divide_scalar_params_low_precision                                |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                      | test_dyn_quant_matmul_4bit_channelwise                                 |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                      | test_dyn_quant_matmul_4bit_groupwise                                   |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                      | test_dyn_quant_matmul_4bit_noncontiguous                               |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                      | test_dyn_quant_matmul_4bit_rounding_and_nibbles                        |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                      | test_dyn_quant_matmul_4bit_invalid                                     |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                      | test_dyn_quant_matmul_4bit_compile                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_.py                          | test_embedding_renorm_                                                 |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq_                                                               |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq_scalar_                                                        |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq__range                                                         |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq__self_compare                                                  |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq__broadcast                                                     |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq_scalar__range                                                  |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq_scalar__wrapped_number                                         |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                        | test_eq_scalar__special_scalars                                        |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                      | test_expm1                                                             |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                      | test_expm1_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                      | test_expm1_backward_expanded_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                      | test_expm1_                                                            |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                      | test_expm1_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_half_to_even  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_noncontiguous |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_empty         |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                            | test_feature_dropout                                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                            | test_feature_dropout_no_train                                          |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                            | test_feature_dropout_p_zero                                            |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                            | test_feature_dropout_p_one                                             |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                            | test_feature_dropout_inplace                                           |      1 |      0 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                     | test_flash_attn_varlen_func                                            |      1 |      0 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                     | test_flash_attn_varlen_func_noncontiguous_kv_cache                     |      1 |      0 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                     | test_flash_attn_varlen_func_swap_qg                                    |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                       | test_fmin                                                              |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                       | test_fmin_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                       | test_fmin_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                       | test_fmin_backward_nan_tie_and_strided                                 |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                       | test_fmin_backward_single_input_and_dispatch                           |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                       | test_fmin_nan_forward                                                  |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                  | test_full_like                                                         |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                  | test_full_like_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                  | test_full_like_transposed_memory_format                                |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                  | test_full_like_4d_memory_format                                        |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                  | test_full_like_bool_canonical_bytes                                    |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_rng_bridge_build_failure                            |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_python_reservation_matches_native                   |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_python_reservation_contract                         |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout                                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_layout                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_generator_replay_and_independence                   |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_generator_word_increment                            |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_generator_counter_carry                             |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_generator_offset_overflow_leaves_state_unchanged    |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_default_generator_replay                            |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_empty_default_rng                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_rejects_nonfloating_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_rejects_wrong_generator_device                      |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_concurrent_generator_reservations                   |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_aten_autograd_uses_gems                             |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_checkpoint_replays_default_rng                      |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_special_values                                      |      1 |      0 |       0 |        1 |
| tests/test_gcd_.py                                       | test_gcd_                                                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                               | test_grid_sampler                                                      |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                               | test_grid_sampler_oh_ne_iw                                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                               | test_grid_sampler_nearest_half_integer                                 |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                               | test_grid_sampler_dim_one_reflection                                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                               | test_grid_sampler_5d                                                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                               | test_grid_sampler_5d_varied_output                                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                               | test_grid_sampler_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                               | test_grid_sampler_out_of_range_grid                                    |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                               | test_grid_sampler_empty_output                                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                               | test_grid_sampler_error_paths                                          |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                   | test_accuracy_gru_cell                                                 |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                   | test_accuracy_gru_cell_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                   | test_accuracy_gru_cell_zero_sized                                      |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                   | test_accuracy_gru_cell_invalid_input                                   |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                   | test_accuracy_gru_cell_autograd_graph                                  |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                   | test_accuracy_gru_cell_keyword_arguments                               |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid_backward.py                       | test_hardsigmoid_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_heaviside.py                                  | test_heaviside_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_heaviside.py                                  | test_heaviside_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                      | test_hspmm_accuracy                                                    |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                      | test_hspmm_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                      | test_hspmm_uncoalesced_input                                           |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                         | test_i0                                                                |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                         | test_i0_                                                               |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                         | test_i0_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                         | test_i0_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                    | test_ilshift                                                           |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                    | test_ilshift_int8                                                      |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                    | test_ilshift_range                                                     |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                    | test_ilshift_broadcast_shift_counts                                    |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                    | test_ilshift_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                    | test_ilshift_scalar_shift                                              |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                    | test_ilshift_zero_count_range                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                   | test_index_put_impl_backward_functional                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                   | test_index_put_impl_backward_multi_index                               |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                   | test_index_put_impl_backward_none_slot                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                   | test_index_put_impl_backward_bool_mask                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                   | test_index_put_impl_backward_negative_index                            |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                   | test_index_put_impl_backward_matches_autograd_grad                     |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                   | test_index_put_impl_backward_no_index_identity                         |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                   | test_index_put_impl_backward_separated_axes                            |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse                                                           |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_batch                                                     |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_requires_pivoting                                         |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_identity_product                                          |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_empty                                                     |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_unsupported_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                   | test_isfinite                                                          |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                   | test_isfinite_ascend_large_shapes                                      |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py             | test_jagged_to_padded_dense_forward                                    |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py             | test_jagged_to_padded_dense_forward_padding                            |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                        | test_le_                                                               |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                        | test_le_scalar_                                                        |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_value_ranges                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma__value_ranges                                              |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_well_ranges                                                |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma__well_ranges                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_large_positive                                             |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma__large_positive                                            |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_negative_poles                                             |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma__special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_missing_lgamma_uses_fallback                                      |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_fallback_lgamma                                                   |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma                                                            |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_                                                           |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                    | test_lgamma_byte_                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_noncontiguous_input_and_out                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_rejects_different_input_ranks                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor.py                          | test_linalg_ldl_factor                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                            | test_linalg_lu_solve                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                            | test_linalg_lu_solve_batched                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                           | test_accuracy_linalg_multi_dot                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                           | test_accuracy_linalg_multi_dot_out                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                           | test_accuracy_linalg_multi_dot_out_noncontiguous                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                           | test_error_linalg_multi_dot_requires_two_tensors                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                              | test_linalg_vander                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                              | test_linalg_vander_with_N                                              |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p                                                             |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_value_ranges                                                |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_                                                            |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p__value_ranges                                               |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward_expanded_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward_special_values                                     |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward_matches_aten_rounding                              |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                      | test_log1p_backward_via_torch_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                        | test_log_sigmoid_forward                                               |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                        | test_log_sigmoid_forward_known_values                                  |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                 | test_logical_or                                                        |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                 | test_logical_or_                                                       |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                         | test_lt                                                                |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                         | test_lt_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_accuracy_masked_scatter                                           |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_accuracy_masked_scatter_                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_masked_scatter_broadcasts_input                                   |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_masked_scatter_strided_inplace                                    |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_masked_scatter_boolean_tail_public                                |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_accuracy_masked_scatter_empty                                     |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_accuracy_masked_scatter_empty_                                    |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_accuracy_masked_scatter_non_contiguous_                           |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_accuracy_masked_scatter_non_contiguous_empty_                     |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_masked_scatter_negative_views                                     |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_masked_scatter_strided_negative_views                             |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_masked_scatter_first_tile_and_tail                                |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_masked_scatter_preserves_cpu_negative_dispatch                    |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                             | test_masked_scatter_exact_source_pair                                  |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd                                                         |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_dynamic_shape                                           |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_bias_before_rounding                                    |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_transposed_product_exact_bias                           |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_panel_rounding                                          |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_bias_after_cross_panel_cancellation                     |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_empty_k_bias_zero_sign                                  |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_shared_storage                                          |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_large_grid_stride                                       |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_invalid_shapes                                          |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                  | test_matmuladd_negative_views                                          |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                        | test_accuracy_max_pool3d_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                        | test_accuracy_max_pool3d_backward_tied_maxima                          |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                        | test_accuracy_max_pool3d_backward_expanded_grad                        |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                        | test_accuracy_max_pool3d_with_indices_backward_entry                   |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                        | test_accuracy_max_pool3d_backward_large_half_scatter                   |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                        | test_accuracy_max_pool3d_backward_public_entry                         |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                        | test_accuracy_max_pool3d_backward_unbatched                            |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                       | test_mish                                                              |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                       | test_mish_                                                             |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                       | test_mish_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode                                                              |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_repeated_values                                              |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_byte_boundaries                                              |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_run_boundaries                                               |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_adjacent_values                                              |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_many_rows                                                    |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_histogram_launch_boundary                                    |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_byte_histogram_launch_boundary                               |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_small_rows_launch_boundary                                   |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_histogram16_batch_boundary                                   |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_large_radix_launch_boundary                                  |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_ascend_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_backward_autograd                                            |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_backward_matches_value_selecting_helper                      |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_backward_gradient_attribution                                |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_backward_repeated_values                                     |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_backward_expanded_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_backward_dim0_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                       | test_mode_backward_empty_rows                                          |      1 |      0 |       0 |        1 |
| tests/test_multiply.py                                   | test_multiply                                                          |      1 |      0 |       0 |        1 |
| tests/test_multiply.py                                   | test_multiply_low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian                                                         |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_large_flat                                              |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_hygon_flat_above_block_limit                            |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_dim                                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_large_radix_path                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_all_nan_rows                                            |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_dim_values                                              |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_dim_values_large_int                                    |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_dim_values_non_contiguous_out                           |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_out_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_dim_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_bool_unsupported                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_byte_boundaries                                         |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_out_byte_boundaries                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_dim_byte_boundaries                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                  | test_nanmedian_dim_values_byte_boundaries                              |      1 |      0 |       0 |        1 |
| tests/test_ne.py                                         | test_ne                                                                |      1 |      0 |       0 |        1 |
| tests/test_ne.py                                         | test_ne_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_3d                                      |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_2d                                      |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_sum_s                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_cache_invalidation                      |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_ragged_idx                              |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_backward_3d                             |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_backward_zero_length                    |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_backward_ragged_idx                     |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_backward_needs_input_grad               |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_basic                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_batch_sizes                               |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_with_lengths                              |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_minmax_seqlen                             |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_ragged_idx                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_int32_offsets                             |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward.py                         | test_nll_loss2d_forward                                                |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                       | test_norm                                                              |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                       | test_norm_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                       | test_norm_scalaropt_dim                                                |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                  | test_accuracy_not_equal                                                |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                  | test_not_equal_scalar_noncontiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                  | test_accuracy_not_equal_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                  | test_not_equal_spec_float                                              |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                  | test_not_equal_spec_int                                                |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                  | test_not_equal_spec_bool                                               |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                  | test_not_equal_spec_broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                  | test_not_equal_strided_tensor_and_scalar                               |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                  | test_not_equal_spec_identical                                          |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                  | test_not_equal_scalar_spec_float                                       |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                  | test_not_equal_scalar_spec_int                                         |      1 |      0 |       0 |        1 |
| tests/test_operator_discovery.py                         | test_benchmark_op_name_keeps_leading_underscore                        |      1 |      0 |       0 |        1 |
| tests/test_operator_discovery.py                         | test_operator_name_selects_tests                                       |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle.py                              | test_pixel_shuffle                                                     |      1 |      0 |       0 |        1 |
| tests/test_polar.py                                      | test_polar                                                             |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                       | test_prod                                                              |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                       | test_prod_dim_int                                                      |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                       | test_prod_dim_multi_tile                                               |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                       | test_reduction_integer_reductions                                      |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                       | test_integer_product_override_non_inner                                |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                           | test_random_backward_                                                  |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                           | test_random_backward_ignores_upstream                                  |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                           | test_random_backward_results_are_independent                           |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                           | test_random_backward_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                           | test_random_backward_rejects_leaf                                      |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                           | test_random_backward_rejects_leaf_view                                 |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                           | test_random_backward_overloads                                         |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                           | test_random_backward_multiple_inputs                                   |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                           | test_random_backward_uses_triton_kernel                                |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                           | test_random_backward_real_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_random_backward_.py                           | test_random_backward_graph_reuse                                       |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                           | test_reflection_pad2d                                                  |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                           | test_reflection_pad2d_list_padding                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                           | test_reflection_pad2d_empty_padding                                    |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                           | test_reflection_pad2d_3d_input                                         |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                           | test_reflection_pad2d_out                                              |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                           | test_reflection_pad2d_out_3d_input                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                           | test_reflection_pad2d_out_empty_padding                                |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                        | test_remainder_nonfinite_contract                                      |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                        | test_remainder_integer_controls                                        |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                        | test_remainder_empty_contract                                          |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                               | test_accuracy_reshape_copy                                             |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                               | test_accuracy_reshape_copy_noncontiguous_input                         |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                               | test_accuracy_reshape_copy_broadcast_input                             |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                               | test_accuracy_reshape_copy_storage_offset                              |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                               | test_accuracy_reshape_copy_independent_storage                         |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                               | test_accuracy_reshape_copy_zero_dim                                    |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                               | test_accuracy_reshape_copy_size_mismatch                               |      1 |      0 |       0 |        1 |
| tests/test_round.py                                      | test_round                                                             |      1 |      0 |       0 |        1 |
| tests/test_round.py                                      | test_round_                                                            |      1 |      0 |       0 |        1 |
| tests/test_round.py                                      | test_round_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_round.py                                      | test_round_low_precision                                               |      1 |      0 |       0 |        1 |
| tests/test_round.py                                      | test_round__low_precision                                              |      1 |      0 |       0 |        1 |
| tests/test_round.py                                      | test_round_out_low_precision                                           |      1 |      0 |       0 |        1 |
| tests/test_round.py                                      | test_round_decimals                                                    |      1 |      0 |       0 |        1 |
| tests/test_round.py                                      | test_round_half_to_even                                                |      1 |      0 |       0 |        1 |
| tests/test_round.py                                      | test_round_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_round.py                                      | test_round_backward_registered_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_round.py                                      | test_round_backward_noncontiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                     | test_rshift_tensor                                                     |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                     | test_rshift_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                     | test_rshift_output_overloads                                           |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py               | test_scaled_dot_product_flash_attention                                |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py               | test_scaled_dot_product_flash_attention_ascend_dispatch                |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py               | test_scaled_dot_product_attention_legacy                               |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py               | test_scaled_dot_product_attention_legacy_backward                      |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py               | test_scaled_dot_product_attention_square_qk_even_mn                    |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py               | test_scaled_dot_product_attention_nonsquare_qk                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py               | test_scaled_dot_product_attention_ascend_d256_gradients                |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py               | test_scaled_dot_product_attention_ascend_d256_cached_gradients         |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                  | test_import_enumerates_all_cases_without_device_calls                  |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                  | test_ascend_known_fnuz_conversion_is_unsupported                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                  | test_unrelated_compiler_errors_are_not_skipped                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                  | test_metax_known_native_rowwise_rejection                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                  | test_other_native_errors_are_not_skipped                               |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                  | test_resource_and_unknown_errors_propagate                             |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                  | test_unselected_tests_do_not_probe                                     |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_c_contiguous_stride_normal                                        |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_c_contiguous_stride_with_zero_size                                |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_f_contiguous_stride_normal                                        |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_f_contiguous_stride_with_zero_size                                |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_ordered_stride_normal                                             |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_ordered_stride_with_zero_size                                     |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_stride_order                                                      |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_all_the_same_shape_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_all_the_same_shape1                                               |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_all_the_same_shape2                                               |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_all_the_same_stride_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_all_the_same_stride1                                              |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_all_the_same_stride2                                              |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_all_c_contiguous_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_all_c_contiguous1                                                 |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_heuristics_for_tile_size                                          |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_heuristics_for_num_warps                                          |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_compute_stride_contiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_compute_stride_transposed_is_not_viewable                         |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_compute_stride_keeps_transposed_layout                            |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_compute_stride_unit_dims_any_stride                               |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_compute_stride_scalar_and_empty                                   |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                | test_compute_stride_matches_torch_view                                 |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                               | test_vjp                                                               |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                               | test_registered_forward_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                               | test_pointwise_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                               | test_prepared_fresh_gradients                                          |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                               | test_prepared_saved_tensor_hook_layout                                 |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                               | test_prepared_rejects_incompatible_gradient_metadata                   |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                               | test_native_low_precision_cos_rounding                                 |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                               | test_recursive_higher_derivatives_match_native                         |      1 |      0 |       0 |        1 |
| tests/test_sin_backward.py                               | test_mixed_layout_rounding                                             |      1 |      0 |       0 |        1 |
| tests/test_multiply.py                                   | test_multiply_scalar                                                   |      0 |      1 |       0 |        1 |
| tests/test_multiply.py                                   | test_multiply_scalar_low_precision                                     |      0 |      1 |       0 |        1 |
| tests/test_sin_backward.py                               | test_sin_supplied_gradient                                             |      0 |      1 |       0 |        1 |
| TOTAL                                                    |                                                                        |    479 |      3 |     101 |      583 |
|                     filepath                      |                           function                           | passed | skipped | SUBTOTAL |
| ------------------------------------------------- | ------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d                                     |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_projection                          |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_out                                 |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_dispatch                            |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_wide_tile_selection                 |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_unbatched                           |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_negative_padding                    |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_non_square_geometry                 |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_strided_input                       |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_channels_last                       |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_empty                               |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_symint_pair                         |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                 | test_slow_conv_dilated2d_error_message                       |      1 |       0 |        1 |
| tests/test_soft_margin_loss_backward.py           | test_soft_margin_loss_backward                               |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py            | test_sparse_bsc_tensor_unsafe                                |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py            | test_sparse_bsc_tensor_unsafe_dtype                          |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py            | test_sparse_bsc_tensor_unsafe_skips_index_validation         |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py            | test_sparse_csr_tensor_unsafe                                |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py            | test_sparse_csr_tensor_unsafe_hybrid                         |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py            | test_sparse_csr_tensor_unsafe_skips_index_validation         |      1 |       0 |        1 |
| tests/test_special_airy_ai_backward.py            | test_special_airy_ai_nondifferentiable                       |      1 |       0 |        1 |
| tests/test_special_entr_backward.py               | test_special_entr_backward                                   |      1 |       0 |        1 |
| tests/test_special_entr_backward.py               | test_special_entr_backward_strides                           |      1 |       0 |        1 |
| tests/test_special_entr_backward.py               | test_special_entr_backward_edges                             |      1 |       0 |        1 |
| tests/test_special_entr_backward.py               | test_special_entr_backward_negative_views                    |      1 |       0 |        1 |
| tests/test_special_entr_backward.py               | test_special_entr_double_backward                            |      1 |       0 |        1 |
| tests/test_special_entr_backward.py               | test_special_entr_forward_only_override                      |      1 |       0 |        1 |
| tests/test_special_i0e.py                         | test_special_i0e                                             |      1 |       0 |        1 |
| tests/test_special_i0e.py                         | test_special_i0e_out                                         |      1 |       0 |        1 |
| tests/test_special_log_ndtr.py                    | test_special_log_ndtr                                        |      1 |       0 |        1 |
| tests/test_special_ndtri.py                       | test_special_ndtri                                           |      1 |       0 |        1 |
| tests/test_special_ndtri.py                       | test_special_ndtri_edge_values                               |      1 |       0 |        1 |
| tests/test_special_ndtri.py                       | test_special_ndtri_non_contiguous                            |      1 |       0 |        1 |
| tests/test_special_ndtri.py                       | test_special_ndtri_unsupported_dtype                         |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward_dispatch.py   | test_special_xlog1py_torch_dispatch_and_cpu_isolation        |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze_                                                |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze__int_dtypes                                     |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze__non_contiguous                                 |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze__expanded_stride_zero                           |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze__storage_offset                                 |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze__rejects_out_of_range_dim                       |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze__rejects_out_of_range_dims                      |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze__rejects_duplicate_dims                         |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze__rejects_inplace_on_grad_leaf                   |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze__backward                                       |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze__dim                                            |      1 |       0 |        1 |
| tests/test_squeeze_.py                            | test_squeeze__dims                                           |      1 |       0 |        1 |
| tests/test_stft.py                                | test_stft_unsupported_shell_input_dtype                      |      1 |       0 |        1 |
| tests/test_stft.py                                | test_stft_finite_extremes                                    |      1 |       0 |        1 |
| tests/test_stft.py                                | test_stft_nonfinite_window_support                           |      1 |       0 |        1 |
| tests/test_stft.py                                | test_stft_empty_batch_or_signal_follows_native               |      1 |       0 |        1 |
| tests/test_stft.py                                | test_stft_invalid_inputs                                     |      1 |       0 |        1 |
| tests/test_stft.py                                | test_stft_center_rejects_explicit_align                      |      1 |       0 |        1 |
| tests/test_stft.py                                | test_stft_empty_batch_gradients                              |      1 |       0 |        1 |
| tests/test_stft.py                                | test_stft_center_empty_batch_gradients                       |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims_                                               |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__negative_dims                                 |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__non_contiguous                                |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__scalar_and_empty                              |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__aliasing                                      |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__version_counter                               |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__version_counter_identity                      |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__invalid_dims                                  |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__expanded_overlap                              |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__int_dtypes                                    |      1 |       0 |        1 |
| tests/test_tanh.py                                | test_tanh                                                    |      1 |       0 |        1 |
| tests/test_tanh.py                                | test_tanh_                                                   |      1 |       0 |        1 |
| tests/test_tanh.py                                | test_tanh_backward                                           |      1 |       0 |        1 |
| tests/test_tanh.py                                | test_tanh_backward_non_contiguous                            |      1 |       0 |        1 |
| tests/test_tanh.py                                | test_tanh_backward_standalone_op                             |      1 |       0 |        1 |
| tests/test_threshold_.py                          | test_threshold_                                              |      1 |       0 |        1 |
| tests/test_transpose_.py                          | test_transpose_                                              |      1 |       0 |        1 |
| tests/test_transpose_.py                          | test_transpose__non_contiguous                               |      1 |       0 |        1 |
| tests/test_transpose_.py                          | test_transpose__permuted                                     |      1 |       0 |        1 |
| tests/test_transpose_.py                          | test_transpose__same_dim                                     |      1 |       0 |        1 |
| tests/test_transpose_.py                          | test_transpose__int_and_bool                                 |      1 |       0 |        1 |
| tests/test_transpose_.py                          | test_transpose__invalid_dims                                 |      1 |       0 |        1 |
| tests/test_triu.py                                | test_triu                                                    |      1 |       0 |        1 |
| tests/test_triu.py                                | test_triu_noncontiguous                                      |      1 |       0 |        1 |
| tests/test_triu.py                                | test_triu_                                                   |      1 |       0 |        1 |
| tests/test_triu.py                                | test_triu_inplace_noncontiguous                              |      1 |       0 |        1 |
| tests/test_unfold_backward.py                     | test_unfold_backward                                         |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py              | test_unique_dim_consecutive_int                              |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py              | test_unique_dim_consecutive_float                            |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py              | test_unique_dim_consecutive_edge                             |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py              | test_unique_dim_consecutive_wide_rows                        |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                | test_view_stride_inference_matches_native                    |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                | test_vjp                                                     |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                | test_registered_forward_backward                             |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                | test_rank9_and_scalar_view                                   |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                | test_index_autograd                                          |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                | test_unsafe_view_inplace_alias_and_gradient                  |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                | test_logical_view_flags                                      |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                | test_noncontiguous_negative_gradient                         |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py      | test_upsample_lanczos2d_aa_backward                          |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py      | test_upsample_lanczos2d_aa_backward_dtypes                   |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py      | test_upsample_lanczos2d_aa_backward_precomputed_path         |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py      | test_upsample_lanczos2d_aa_backward_out                      |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py      | test_upsample_lanczos2d_aa_backward_noncontiguous_grad       |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d.py                | test_upsample_trilinear3d                                    |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward                                       |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_long_row                              |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_tile_boundary                         |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_grad_paths                            |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_noncontiguous                         |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_empty                                 |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_closed_form                           |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_default_correction_is_none            |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_noncontiguous_layouts                 |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_broadcast_gradients                   |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_e2e_partial_and_backward_shortcuts    |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_forward_only_override                 |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_degenerate_correction                 |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_reaches_triton_autograd               |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_keeps_cpu_autograd                    |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_scalar_and_empty_dim_contract         |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward                     |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_requires_contiguous |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_rejects_invalid_dim |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_empty_reduction     |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_special_norms       |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_double_backward     |      1 |       0 |        1 |
| tests/test_zeros_like.py                          | test_zeros_like                                              |      1 |       0 |        1 |
| tests/test_zeros_like.py                          | test_zeros_like_launch_core_dim_limit                        |      1 |       0 |        1 |
| tests/test_zeros_like.py                          | test_zeros_like_factory_capped_grid_exact                    |      1 |       0 |        1 |
| tests/test_zeros_like.py                          | test_zeros_like_ascend_review_options                        |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py            | test_sparse_csr_tensor_unsafe_dtype                          |      0 |       1 |        1 |
| tests/test_special_entr_backward.py               | test_special_entr_backward_fp64                              |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_window_promotes_low_precision_input                |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_ascend_complex_half_promotion                      |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft                                                    |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_center                                             |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_torch_dispatch                                     |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_real_output_and_complex_window_promotion           |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_gradients                                          |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_padding_and_promotion_gradients                    |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_empty_signal_gradients                             |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_lazy_views                                         |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_chunked_forward_and_backward                       |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_nonfinite                                          |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_default_align_odd_window_native_boundary           |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_fused_complex_window_gradients                     |      0 |       1 |        1 |
| tests/test_stft.py                                | test_stft_center_fused_complex_window_gradients              |      0 |       1 |        1 |
| tests/test_var_mean_backward.py                   | test_var_mean_backward_fp64_denominator                      |      0 |       1 |        1 |
| tests/test_zeros_like.py                          | test_zeros_like_capped_grid_covers_all_tiles                 |      0 |       1 |        1 |
| TOTAL                                             |                                                              |    126 |      19 |      145 |
