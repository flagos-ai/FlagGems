|                     filepath                      |                                function                                 | passed | skipped | SUBTOTAL |
| ------------------------------------------------- | ----------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/core/test_bool_out_benchmark.py             | test_bool_out_input_generation_and_case_identity                        |      1 |       0 |        1 |
| tests/core/test_bool_out_benchmark.py             | test_reference_only_uses_bool_out                                       |      1 |       0 |        1 |
| tests/test_Concat.py                              | test_Concat                                                             |      1 |       0 |        1 |
| tests/test__linalg_slogdet.py                     | test__linalg_slogdet                                                    |      1 |       0 |        1 |
| tests/test__resize_output_.py                     | test_resize_output_                                                     |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py | test__sparse_semi_structured_apply_dense                                |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py | test__sparse_semi_structured_apply_dense_special_values                 |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py | test__sparse_semi_structured_apply_dense_mask_layout                    |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py | test__sparse_semi_structured_apply_dense_offset_views                   |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py | test__sparse_semi_structured_apply_dense_unsupported_dtype              |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py | test__sparse_semi_structured_apply_dense_invalid_input_rank             |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py | test__sparse_semi_structured_apply_dense_invalid_input_layout           |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py | test__sparse_semi_structured_apply_dense_invalid_mask                   |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py | test_sparse_semi_structured_apply_dense_dispatch                        |      1 |       0 |        1 |
| tests/test_abs.py                                 | test_abs                                                                |      1 |       0 |        1 |
| tests/test_abs.py                                 | test_abs_                                                               |      1 |       0 |        1 |
| tests/test_abs.py                                 | test_abs_backward                                                       |      1 |       0 |        1 |
| tests/test_abs.py                                 | test_abs_backward_registered_dispatch                                   |      1 |       0 |        1 |
| tests/test_abs.py                                 | test_abs_backward_special_values                                        |      1 |       0 |        1 |
| tests/test_abs.py                                 | test_abs_backward_fused_kernel_count                                    |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                 | test_accuracy_adaptive_avg_pool2d_forward                               |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                 | test_accuracy_adaptive_avg_pool2d_boundary_layout                       |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                 | test_accuracy_adaptive_avg_pool2d_out                                   |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                 | test_accuracy_adaptive_avg_pool2d_out_layout                            |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                 | test_accuracy_adaptive_avg_pool2d_out_resizes                           |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add                                                                |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_complex                                                        |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_                                                               |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_tensor_scalar                                                  |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_tensor_scalar_                                                 |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_scalar_tensor                                                  |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_scalar_scalar                                                  |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_backward                                                       |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_backward_broadcast                                             |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_backward_registered_dispatch                                   |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_backward_complex                                               |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_backward_single_input                                          |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_backward_mixed_dtype                                           |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_backward_empty                                                 |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_backward_fused_kernel_count                                    |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_contract_rejects_integer_alpha_before_writes                   |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_contract_uses_result_dtype_for_alpha                           |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_contract_allows_only_cpu_scalars_across_devices                |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_integral_alpha_range_before_writes                             |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_integral_alpha_range_boundary                                  |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_integral_alpha_uses_promoted_dtype_for_inplace                 |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_integral_alpha_scalar_abi_before_dispatch                      |      1 |       0 |        1 |
| tests/test_add.py                                 | test_add_inplace_cpu_scalar_destination_stays_on_cpu                    |      1 |       0 |        1 |
| tests/test_addcmul.py                             | test_addcmul                                                            |      1 |       0 |        1 |
| tests/test_addcmul.py                             | test_addcmul_out_broadcast                                              |      1 |       0 |        1 |
| tests/test_addcmul.py                             | test_addcmul_backward                                                   |      1 |       0 |        1 |
| tests/test_addcmul.py                             | test_addcmul_backward_registered_dispatch                               |      1 |       0 |        1 |
| tests/test_addcmul.py                             | test_addcmul_backward_broadcast                                         |      1 |       0 |        1 |
| tests/test_addcmul.py                             | test_addcmul_backward_single_input                                      |      1 |       0 |        1 |
| tests/test_addcmul.py                             | test_addcmul_backward_noncontiguous                                     |      1 |       0 |        1 |
| tests/test_addcmul.py                             | test_addcmul_backward_fused_kernel_count                                |      1 |       0 |        1 |
| tests/test_adjoint.py                             | test_adjoint_real_dtypes                                                |      1 |       0 |        1 |
| tests/test_adjoint.py                             | test_adjoint_complex_dtypes                                             |      1 |       0 |        1 |
| tests/test_adjoint.py                             | test_adjoint_0d                                                         |      1 |       0 |        1 |
| tests/test_adjoint.py                             | test_adjoint_1d_matches_native_error                                    |      1 |       0 |        1 |
| tests/test_adjoint.py                             | test_adjoint_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_adjoint.py                             | test_adjoint_mutation_through_view                                      |      1 |       0 |        1 |
| tests/test_adjoint.py                             | test_adjoint_conjugate_bit_input                                        |      1 |       0 |        1 |
| tests/test_adjoint.py                             | test_adjoint_dispatch_stability                                         |      1 |       0 |        1 |
| tests/test_adjoint.py                             | test_adjoint_matches_native_view_table                                  |      1 |       0 |        1 |
| tests/test_adjoint.py                             | test_adjoint_diagnostics_parity                                         |      1 |       0 |        1 |
| tests/test_alpha_dropout_.py                      | test_alpha_dropout_                                                     |      1 |       0 |        1 |
| tests/test_angle.py                               | test_angle                                                              |      1 |       0 |        1 |
| tests/test_angle.py                               | test_angle_backward_complex                                             |      1 |       0 |        1 |
| tests/test_angle.py                               | test_angle_backward_real                                                |      1 |       0 |        1 |
| tests/test_angle.py                               | test_angle_backward_zero_and_axes                                       |      1 |       0 |        1 |
| tests/test_angle.py                               | test_angle_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_angle.py                               | test_angle_backward_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_angle.py                               | test_angle_backward_single_kernel                                       |      1 |       0 |        1 |
| tests/test_archsinh.py                            | test_arcsinh_                                                           |      1 |       0 |        1 |
| tests/test_argsort.py                             | test_argsort_many_short_rows                                            |      1 |       0 |        1 |
| tests/test_argsort.py                             | test_argsort_many_tiny_rows_extrema                                     |      1 |       0 |        1 |
| tests/test_argsort.py                             | test_accuracy_argsort                                                   |      1 |       0 |        1 |
| tests/test_argsort.py                             | test_argsort_byte_boundaries                                            |      1 |       0 |        1 |
| tests/test_argsort.py                             | test_argsort_stable_extrema                                             |      1 |       0 |        1 |
| tests/test_argsort.py                             | test_argsort_scalar_empty                                               |      1 |       0 |        1 |
| tests/test_argsort.py                             | test_argsort_invalid_dim                                                |      1 |       0 |        1 |
| tests/test_argsort.py                             | test_argsort_strided_3d                                                 |      1 |       0 |        1 |
| tests/test_argsort.py                             | test_argsort_large_tiled_launch_boundary                                |      1 |       0 |        1 |
| tests/test_argsort.py                             | test_argsort_merge_buffer_parity                                        |      1 |       0 |        1 |
| tests/test_atan.py                                | test_atan                                                               |      1 |       0 |        1 |
| tests/test_atan.py                                | test_atan_                                                              |      1 |       0 |        1 |
| tests/test_atanh_backward_.py                     | test_atanh_backward_                                                    |      1 |       0 |        1 |
| tests/test_atanh_backward_.py                     | test_atanh_backward__leaf_error_preserves_input                         |      1 |       0 |        1 |
| tests/test_avg_pool3d.py                          | test_avg_pool3d                                                         |      1 |       0 |        1 |
| tests/test_avg_pool3d.py                          | test_avg_pool3d_backward                                                |      1 |       0 |        1 |
| tests/test_avg_pool3d.py                          | test_avg_pool3d_unbatched                                               |      1 |       0 |        1 |
| tests/test_avg_pool3d.py                          | test_avg_pool3d_backward_unbatched                                      |      1 |       0 |        1 |
| tests/test_avg_pool3d.py                          | test_avg_pool3d_backward_rejects_batched_grad_for_unbatched_input       |      1 |       0 |        1 |
| tests/test_batch_norm_backward_reduce.py          | test_accuracy_batch_norm_backward_reduce                                |      1 |       0 |        1 |
| tests/test_batch_norm_update_stats.py             | test_batch_norm_update_stats                                            |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py       | test_binary_cross_entropy_backward                                      |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py       | test_binary_cross_entropy_backward_weighted                             |      1 |       0 |        1 |
| tests/test_bitwise_left_shift.py                  | test_bitwise_left_shift                                                 |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                  | test_bitwise_xor_scalar                                                 |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                  | test_bitwise_xor_scalar_extremes                                        |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                  | test_bitwise_xor_scalar_tensor_bounds                                   |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                  | test_bitwise_xor_scalar_                                                |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                  | test_bitwise_xor_scalar__tensor_bounds                                  |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                  | test_bitwise_xor_scalar__extremes                                       |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                  | test_bitwise_xor_scalar__bool_edge                                      |      1 |       0 |        1 |
| tests/test_bucketize.py                           | test_bucketize                                                          |      1 |       0 |        1 |
| tests/test_bucketize.py                           | test_bucketize_right                                                    |      1 |       0 |        1 |
| tests/test_bucketize.py                           | test_bucketize_int32                                                    |      1 |       0 |        1 |
| tests/test_bucketize.py                           | test_bucketize_boundary_cases                                           |      1 |       0 |        1 |
| tests/test_bucketize.py                           | test_bucketize_noncontiguous_input                                      |      1 |       0 |        1 |
| tests/test_cast_Int.py                            | test_cast_Int                                                           |      1 |       0 |        1 |
| tests/test_cast_Int.py                            | test_cast_Int_strided                                                   |      1 |       0 |        1 |
| tests/test_cast_Int.py                            | test_cast_Int_dense_extra                                               |      1 |       0 |        1 |
| tests/test_cast_Int.py                            | test_cast_Int_sparse_coo                                                |      1 |       0 |        1 |
| tests/test_cast_Int.py                            | test_cast_Int_sparse_empty                                              |      1 |       0 |        1 |
| tests/test_cdist.py                               | test_cdist                                                              |      1 |       0 |        1 |
| tests/test_cdist.py                               | test_cdist_batched_mm                                                   |      1 |       0 |        1 |
| tests/test_chalf.py                               | test_chalf_real                                                         |      1 |       0 |        1 |
| tests/test_chalf.py                               | test_chalf_complex                                                      |      1 |       0 |        1 |
| tests/test_chalf.py                               | test_chalf_real_low_precision                                           |      1 |       0 |        1 |
| tests/test_chunk_backward.py                      | test_chunk_backward                                                     |      1 |       0 |        1 |
| tests/test_chunk_backward.py                      | test_chunk_backward_expanded_grad                                       |      1 |       0 |        1 |
| tests/test_chunk_backward.py                      | test_chunk_backward_strided_grad                                        |      1 |       0 |        1 |
| tests/test_chunk_backward.py                      | test_chunk_backward_unused_chunk                                        |      1 |       0 |        1 |
| tests/test_chunk_backward.py                      | test_chunk_backward_empty_dim                                           |      1 |       0 |        1 |
| tests/test_chunk_backward.py                      | test_chunk_backward_more_chunks_than_elems                              |      1 |       0 |        1 |
| tests/test_chunk_backward.py                      | test_chunk_backward_accumulates                                         |      1 |       0 |        1 |
| tests/test_chunk_backward.py                      | test_chunk_forward_is_a_view                                            |      1 |       0 |        1 |
| tests/test_chunk_backward.py                      | test_chunk_through_dispatch                                             |      1 |       0 |        1 |
| tests/test_clip.py                                | test_accuracy_clip                                                      |      1 |       0 |        1 |
| tests/test_clip.py                                | test_accuracy_clip_                                                     |      1 |       0 |        1 |
| tests/test_clip.py                                | test_accuracy_clip_low_precision                                        |      1 |       0 |        1 |
| tests/test_clip.py                                | test_accuracy_clip__low_precision                                       |      1 |       0 |        1 |
| tests/test_column_stack.py                        | test_column_stack                                                       |      1 |       0 |        1 |
| tests/test_column_stack.py                        | test_column_stack_out                                                   |      1 |       0 |        1 |
| tests/test_column_stack.py                        | test_exception_column_stack                                             |      1 |       0 |        1 |
| tests/test_column_stack.py                        | test_column_stack_rejects_mismatched_rank                               |      1 |       0 |        1 |
| tests/test_conj_physical_.py                      | test_conj_physical_                                                     |      1 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py           | test_conv_depthwise2d_backward_fp32                                     |      1 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py           | test_conv_depthwise2d_backward_half                                     |      1 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py           | test_conv_depthwise2d_backward_non_contiguous                           |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo                                    |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo_flags                              |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo_empty                              |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo_strided_inputs                     |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo_out                                |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo_rejects_zero_dim                   |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo_rejects_rank_mismatch              |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo_rejects_batch_mismatch             |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo_rejects_unsupported_dtype          |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo_rejects_positional_flags           |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo_rejects_invalid_flag_type          |      1 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py     | test_convert_indices_from_csr_to_coo_rejects_out_dtype_mismatch         |      1 |       0 |        1 |
| tests/test_convolution_overrideable_backward.py   | test_convolution_overrideable_backward                                  |      1 |       0 |        1 |
| tests/test_cos.py                                 | test_cos                                                                |      1 |       0 |        1 |
| tests/test_cos.py                                 | test_cos_                                                               |      1 |       0 |        1 |
| tests/test_cross_entropy_loss.py                  | test_cross_entropy_loss_indices                                         |      1 |       0 |        1 |
| tests/test_cross_entropy_loss.py                  | test_cross_entropy_loss_probabilities                                   |      1 |       0 |        1 |
| tests/test_cudnn_attention_forward.py             | test_cudnn_attention_forward                                            |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_forward                                             |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_backward                                            |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_varying_lengths                                     |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_padded_steps                                        |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_empty_target                                        |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_autograd                                            |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_weighted_grad                                       |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_tensor_lengths                                      |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_validation_on_both_paths                            |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_invalid_target_layout                               |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_invalid_blank                                       |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_dispatch_overloads                                  |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_out_reuses_registered_default                       |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_native_autograd_scales_by_batch                     |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_zero_infinity                                       |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_infeasible_alignment                                |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_empty_input                                         |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_empty_axis_rejected                                 |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_invalid_targets                                     |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                      | test_cudnn_ctc_loss_deterministic                                       |      1 |       0 |        1 |
| tests/test_cummin_helper.py                       | test_cummin_helper                                                      |      1 |       0 |        1 |
| tests/test_cummin_helper.py                       | test_cummin_helper_with_nan                                             |      1 |       0 |        1 |
| tests/test_cummin_helper.py                       | test_cummin_helper_dim                                                  |      1 |       0 |        1 |
| tests/test_dense_dim.py                           | test_dense_dim_strided                                                  |      1 |       0 |        1 |
| tests/test_dense_dim.py                           | test_dense_dim_sparse_coo                                               |      1 |       0 |        1 |
| tests/test_dense_dim.py                           | test_dense_dim_sparse_compressed                                        |      1 |       0 |        1 |
| tests/test_dense_dim.py                           | test_dense_dim_matches_reference_table                                  |      1 |       0 |        1 |
| tests/test_dense_dim.py                           | test_dense_dim_disjoint_from_native_neighbors                           |      1 |       0 |        1 |
| tests/test_diag_embed_backward.py                 | test_diag_embed_backward                                                |      1 |       0 |        1 |
| tests/test_diag_embed_backward.py                 | test_diag_embed_backward_bridge                                         |      1 |       0 |        1 |
| tests/test_diag_embed_backward.py                 | test_diag_embed_backward_use_gems_entry                                 |      1 |       0 |        1 |
| tests/test_digmma.py                              | test_digamma_                                                           |      1 |       0 |        1 |
| tests/test_div_backward.py                        | test_div_backward                                                       |      1 |       0 |        1 |
| tests/test_div_backward.py                        | test_div_backward_functional                                            |      1 |       0 |        1 |
| tests/test_div_backward.py                        | test_div_backward_negative_denominator                                  |      1 |       0 |        1 |
| tests/test_div_backward.py                        | test_div_backward_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_div_backward.py                        | test_div_backward_broadcast                                             |      1 |       0 |        1 |
| tests/test_div_backward.py                        | test_div_backward_zero_denominator                                      |      1 |       0 |        1 |
| tests/test_div_backward.py                        | test_div_backward_use_gems_entry                                        |      1 |       0 |        1 |
| tests/test_dswiglu.py                             | test_dswiglu                                                            |      1 |       0 |        1 |
| tests/test_embedding.py                           | test_embedding                                                          |      1 |       0 |        1 |
| tests/test_embedding.py                           | test_embedding_backward                                                 |      1 |       0 |        1 |
| tests/test_embedding.py                           | test_embedding_dense_backward                                           |      1 |       0 |        1 |
| tests/test_embedding_spmdm.py                     | test_embedding_spmdm_matches_embedding_bag                              |      1 |       0 |        1 |
| tests/test_embedding_spmdm.py                     | test_embedding_spmdm_index_dtypes                                       |      1 |       0 |        1 |
| tests/test_embedding_spmdm.py                     | test_embedding_spmdm_noncontiguous_inputs                               |      1 |       0 |        1 |
| tests/test_embedding_spmdm.py                     | test_embedding_spmdm_validation                                         |      1 |       0 |        1 |
| tests/test_equal.py                               | test_equal                                                              |      1 |       0 |        1 |
| tests/test_equal.py                               | test_equal_integer_precision                                            |      1 |       0 |        1 |
| tests/test_expm1.py                               | test_expm1                                                              |      1 |       0 |        1 |
| tests/test_expm1.py                               | test_expm1_backward                                                     |      1 |       0 |        1 |
| tests/test_expm1.py                               | test_expm1_backward_expanded_grad                                       |      1 |       0 |        1 |
| tests/test_expm1.py                               | test_expm1_                                                             |      1 |       0 |        1 |
| tests/test_expm1.py                               | test_expm1_out                                                          |      1 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py    | test_accuracy_fake_quantize_per_channel_affine                          |      1 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py    | test_accuracy_fake_quantize_per_channel_affine_multi_dim                |      1 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py    | test_accuracy_fake_quantize_per_channel_affine_half_to_even             |      1 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py    | test_accuracy_fake_quantize_per_channel_affine_empty                    |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py              | test_feature_alpha_dropout_                                             |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py              | test_feature_alpha_dropout__identity                                    |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py              | test_feature_alpha_dropout__p_one_special_values                        |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py              | test_feature_alpha_dropout__empty_returns_input                         |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py              | test_feature_alpha_dropout__noncontiguous                               |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py              | test_feature_alpha_dropout__invalid_probability                         |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py              | test_feature_alpha_dropout__requires_two_dimensions                     |      1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py          | test_fill_mem_eff_dropout_mask_                                         |      1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py          | test_fill_mem_eff_dropout_mask__value_range                             |      1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py          | test_fill_mem_eff_dropout_mask__inplace                                 |      1 |       0 |        1 |
| tests/test_fliplr.py                              | test_accuracy_fliplr                                                    |      1 |       0 |        1 |
| tests/test_fliplr.py                              | test_accuracy_fliplr_non_float                                          |      1 |       0 |        1 |
| tests/test_fliplr.py                              | test_accuracy_fliplr_low_precision                                      |      1 |       0 |        1 |
| tests/test_fliplr.py                              | test_accuracy_fliplr_noncontiguous                                      |      1 |       0 |        1 |
| tests/test_fliplr.py                              | test_fliplr_rejects_inputs_with_fewer_than_two_dims                     |      1 |       0 |        1 |
| tests/test_fmin.py                                | test_fmin                                                               |      1 |       0 |        1 |
| tests/test_fmin.py                                | test_fmin_out                                                           |      1 |       0 |        1 |
| tests/test_foreach_reduction_large.py             | test_large_foreach_reduction_on_device                                  |      1 |       0 |        1 |
| tests/test_fractional_max_pool3d_backward.py      | test_accuracy_fractional_max_pool3d_backward                            |      1 |       0 |        1 |
| tests/test_fused_adam.py                          | test_fused_adam                                                         |      1 |       0 |        1 |
| tests/test_fused_adam.py                          | test_fused_adam_                                                        |      1 |       0 |        1 |
| tests/test_fused_adam.py                          | test_fused_adam_amsgrad_history                                         |      1 |       0 |        1 |
| tests/test_fused_adam.py                          | test_fused_adam_grad_scale                                              |      1 |       0 |        1 |
| tests/test_fused_adam.py                          | test_fused_adam_preserves_inputs_with_grad_scale                        |      1 |       0 |        1 |
| tests/test_fused_rms_norm.py                      | test_fused_rms_norm                                                     |      1 |       0 |        1 |
| tests/test_fused_rms_norm.py                      | test_fused_rms_norm_no_weight                                           |      1 |       0 |        1 |
| tests/test_fused_rms_norm.py                      | test_fused_rms_norm_aten_dispatch                                       |      1 |       0 |        1 |
| tests/test_fused_rms_norm.py                      | test_fused_rms_norm_backward                                            |      1 |       0 |        1 |
| tests/test_fused_rms_norm.py                      | test_fused_rms_norm_backward_multidim                                   |      1 |       0 |        1 |
| tests/test_fused_rms_norm.py                      | test_fused_rms_norm_multidim_autograd                                   |      1 |       0 |        1 |
| tests/test_fused_rms_norm.py                      | test_fused_rms_norm_backward_no_weight                                  |      1 |       0 |        1 |
| tests/test_ge.py                                  | test_ge                                                                 |      1 |       0 |        1 |
| tests/test_ge.py                                  | test_ge_scalar                                                          |      1 |       0 |        1 |
| tests/test_glu.py                                 | test_glu                                                                |      1 |       0 |        1 |
| tests/test_glu.py                                 | test_glu_backward                                                       |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler                                                       |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_oh_ne_iw                                              |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_nearest_half_integer                                  |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_dim_one_reflection                                    |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_5d                                                    |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_5d_varied_output                                      |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_out_of_range_grid                                     |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_empty_output                                          |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_error_paths                                           |      1 |       0 |        1 |
| tests/test_grouped_mm.py                          | test_grouped_mm                                                         |      1 |       0 |        1 |
| tests/test_hadamard_transform.py                  | test_hadamard_transform                                                 |      1 |       0 |        1 |
| tests/test_hadamard_transform.py                  | test_hadamard_transform_mn                                              |      1 |       0 |        1 |
| tests/test_hadamard_transform.py                  | test_hadamard_transform_mn_scale                                        |      1 |       0 |        1 |
| tests/test_hadamard_transform.py                  | test_hadamard_transform_mn_leading_dims                                 |      1 |       0 |        1 |
| tests/test_hardtanh.py                            | test_hardtanh                                                           |      1 |       0 |        1 |
| tests/test_hardtanh.py                            | test_hardtanh_explicit                                                  |      1 |       0 |        1 |
| tests/test_hardtanh.py                            | test_hardtanh_out                                                       |      1 |       0 |        1 |
| tests/test_hardtanh.py                            | test_hardtanh_out_explicit                                              |      1 |       0 |        1 |
| tests/test_hardtanh.py                            | test_hardtanh_special_values                                            |      1 |       0 |        1 |
| tests/test_hardtanh.py                            | test_hardtanh_out_special_values                                        |      1 |       0 |        1 |
| tests/test_hinge_embedding_loss.py                | test_hinge_embedding_loss                                               |      1 |       0 |        1 |
| tests/test_huber_loss.py                          | test_huber_loss                                                         |      1 |       0 |        1 |
| tests/test_huber_loss.py                          | test_huber_loss_out                                                     |      1 |       0 |        1 |
| tests/test_igamma_.py                             | test_igamma_                                                            |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add                                                          |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_contiguous_suffix                                        |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_                                                         |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_inplace_contiguous_suffix                                |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_invalid_index                                            |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_empty_index                                              |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_repeated_indices                                         |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_short_invalid_preserves_input                            |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_multiblock_bounds                                        |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_int32_wide_bound                                         |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_inplace_rejects_expanded_destination                     |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_bf16_repeated_exact_sum                                  |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_bf16_high_precision_reference                            |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_alias_byte_ranges                                        |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_empty_validates_alpha                                    |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_layout_contract                                          |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_empty_contract                                           |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_rejects_invalid_metadata                                 |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_scalar_contract                                          |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_alias_contract                                           |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_lazy_negative_values                                     |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_lazy_negative_index                                      |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_inplace_alias_views                                      |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_revalidates_mutated_index                                |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_rejects_device_mismatch                                  |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_large_source_address                                     |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_bf16_preserves_fp32_alpha                                |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_fp16_rejects_finite_alpha_overflow                       |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_fp16_accepts_explicit_nonfinite_alpha_empty              |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_singleton_noncanonical_stride                            |      1 |       0 |        1 |
| tests/test_index_add.py                           | test_index_add_backward                                                 |      1 |       0 |        1 |
| tests/test_index_select_backward.py               | test_index_select_backward                                              |      1 |       0 |        1 |
| tests/test_index_select_backward.py               | test_index_select_backward_1d                                           |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr                                                           |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_result_is_independent_of_input_storage                    |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_out                                                       |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_out_resizes_buffer                                        |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_out_writes_through_strided_buffer                         |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_reads_layout                                              |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_per_channel_quantization                                  |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_extreme_qparams                                           |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_storage_boundaries                                        |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_quantized_special_values                                  |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_degenerate_shape                                          |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_out_degenerate_shape                                      |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_rejects_non_quantized_dtype                               |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_rejects_non_tensor_argument                               |      1 |       0 |        1 |
| tests/test_int_repr.py                            | test_int_repr_out_rejects_mismatched_dtype                              |      1 |       0 |        1 |
| tests/test_is_same_size.py                        | test_is_same_size                                                       |      1 |       0 |        1 |
| tests/test_is_same_size.py                        | test_is_same_size_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_is_same_size.py                        | test_is_same_size_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_isreal.py                              | test_isreal                                                             |      1 |       0 |        1 |
| tests/test_isreal.py                              | test_isreal_special_values                                              |      1 |       0 |        1 |
| tests/test_isreal.py                              | test_isreal_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_isreal.py                              | test_isreal_empty                                                       |      1 |       0 |        1 |
| tests/test_isreal.py                              | test_isreal_conj_bit                                                    |      1 |       0 |        1 |
| tests/test_kthvalue.py                            | test_kthvalue                                                           |      1 |       0 |        1 |
| tests/test_kthvalue.py                            | test_kthvalue_default_dim                                               |      1 |       0 |        1 |
| tests/test_kthvalue.py                            | test_kthvalue_invalid_dim                                               |      1 |       0 |        1 |
| tests/test_kthvalue.py                            | test_kthvalue_empty_tensor                                              |      1 |       0 |        1 |
| tests/test_le_.py                                 | test_le_                                                                |      1 |       0 |        1 |
| tests/test_le_.py                                 | test_le_scalar_                                                         |      1 |       0 |        1 |
| tests/test_lgamma_.py                             | test_missing_lgamma_uses_fallback                                       |      1 |       0 |        1 |
| tests/test_lgamma_.py                             | test_fallback_lgamma                                                    |      1 |       0 |        1 |
| tests/test_lgamma_.py                             | test_lgamma                                                             |      1 |       0 |        1 |
| tests/test_lgamma_.py                             | test_lgamma_                                                            |      1 |       0 |        1 |
| tests/test_lgamma_.py                             | test_lgamma_byte_                                                       |      1 |       0 |        1 |
| tests/test_linalg_cross.py                        | test_linalg_cross                                                       |      1 |       0 |        1 |
| tests/test_linalg_cross.py                        | test_linalg_cross_noncontiguous_input_and_out                           |      1 |       0 |        1 |
| tests/test_linalg_cross.py                        | test_linalg_cross_rejects_different_input_ranks                         |      1 |       0 |        1 |
| tests/test_linalg_cross.py                        | test_linalg_cross_conjugated_view                                       |      1 |       0 |        1 |
| tests/test_linalg_inv_ex.py                       | test_linalg_inv_ex                                                      |      1 |       0 |        1 |
| tests/test_linalg_inv_ex.py                       | test_linalg_inv_ex_singular                                             |      1 |       0 |        1 |
| tests/test_linalg_inv_ex.py                       | test_linalg_inv_ex_check_errors                                         |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                 | test_linalg_lu_factor_ex                                                |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                 | test_linalg_lu_factor_ex_check_errors                                   |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                 | test_linalg_lu_factor_ex_singular                                       |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                 | test_linalg_lu_factor_ex_zero_pivot                                     |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                 | test_linalg_lu_factor_ex_check_errors_raises                            |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                 | test_linalg_lu_factor_ex_out                                            |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_default_identity                       |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_float64_preserves_small_singular_value |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_float64_tolerance_precision            |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_well_separated_spectrum                |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_rank_deficient                         |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_nonempty_zero_matrix                   |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_shapes                                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_matches_adjoint                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_aah_svd_matches_hermitian              |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_tolerance_combinations                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_scalar_tolerance_types                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_legacy_float_tolerance                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance                |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_per_batch_tolerance                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_broadcast_tolerance                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_hermitian_false                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_hermitian_true                         |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_hermitian_uses_lower_triangle          |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper         |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_hermitian_order_33                     |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_hermitian_shapes                       |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_general_large_shapes                   |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_general_dense_low_rank                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_hermitian_dense_low_rank               |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_empty                                  |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_out                                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_tensor_tolerance_out                   |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_legacy_float_tolerance_out             |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance_out            |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_out_wrong_dtype                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_out_wrong_device                       |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_out_wrong_shape_warns_and_resizes      |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_official_dtype_contract                |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_rejects_complex_tolerance              |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_nonsquare_tail_energy                  |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_nonsquare_lowrank                      |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_hermitian_strict_threshold             |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_negative_tolerances                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_hermitian_deflated_spectrum            |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_extreme_scales                         |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_mixed_magnitude_batch                  |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_tolerance_precision                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_fp64_critical_spectrum                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_large_hermitian_ignores_strict_upper   |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_large_hermitian_deflated               |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_large_hermitian_extreme_scales         |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_large_hermitian_critical_spectrum      |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_large_hermitian_batched                |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_large_hermitian_repeatable             |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_empty_validates_tolerances             |      1 |       0 |        1 |
| tests/test_linalg_solve.py                        | test_linalg_solve                                                       |      1 |       0 |        1 |
| tests/test_linalg_solve.py                        | test_linalg_solve_batched                                               |      1 |       0 |        1 |
| tests/test_linalg_vecdot.py                       | test_linalg_vecdot                                                      |      1 |       0 |        1 |
| tests/test_linalg_vecdot.py                       | test_linalg_vecdot_out                                                  |      1 |       0 |        1 |
| tests/test_log_.py                                | test_log_                                                               |      1 |       0 |        1 |
| tests/test_log_.py                                | test_log_large_inplace                                                  |      1 |       0 |        1 |
| tests/test_log_.py                                | test_log_special_values                                                 |      1 |       0 |        1 |
| tests/test_log_.py                                | test_log_noncontiguous                                                  |      1 |       0 |        1 |
| tests/test_log_.py                                | test_log_empty                                                          |      1 |       0 |        1 |
| tests/test_log_.py                                | test_log_unsupported_dtype_raises                                       |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2                                                         |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_out                                                     |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_non_finite                                              |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_backward                                                |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_backward_broadcast                                      |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_backward_single_sided                                   |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_backward_equals_and_steps                               |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_backward_non_finite                                     |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_backward_noncontiguous                                  |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_backward_registered_autograd_key                        |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_backward_functional                                     |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_backward_empty_and_scalar                               |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_backward_accuracy_matches_native                        |      1 |       0 |        1 |
| tests/test_logaddexp2.py                          | test_logaddexp2_backward_rejects_complex                                |      1 |       0 |        1 |
| tests/test_logit.py                               | test_logit                                                              |      1 |       0 |        1 |
| tests/test_logit.py                               | test_logit_                                                             |      1 |       0 |        1 |
| tests/test_logit.py                               | test_logit_out                                                          |      1 |       0 |        1 |
| tests/test_logit.py                               | test_logit_out_non_contiguous_out                                       |      1 |       0 |        1 |
| tests/test_lt_.py                                 | test_lt_                                                                |      1 |       0 |        1 |
| tests/test_lt_.py                                 | test_lt_scalar_                                                         |      1 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py    | test_make_per_tensor_quantized_tensor                                   |      1 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py    | test_make_per_tensor_quantized_tensor_noncontiguous                     |      1 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py    | test_make_per_tensor_quantized_tensor_empty                             |      1 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py    | test_make_per_tensor_quantized_tensor_out                               |      1 |       0 |        1 |
| tests/test_masked_softmax.py                      | test_masked_softmax_mask_type_2                                         |      1 |       0 |        1 |
| tests/test_masked_softmax.py                      | test_masked_softmax_mask_type_1                                         |      1 |       0 |        1 |
| tests/test_masked_softmax.py                      | test_masked_softmax_mask_type_0                                         |      1 |       0 |        1 |
| tests/test_masked_softmax.py                      | test_masked_softmax_dispatch                                            |      1 |       0 |        1 |
| tests/test_matrix_power.py                        | test_matrix_power                                                       |      1 |       0 |        1 |
| tests/test_matrix_power.py                        | test_matrix_power_negative                                              |      1 |       0 |        1 |
| tests/test_matrix_power.py                        | test_matrix_power_out                                                   |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d                                                       |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward                                              |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward_public_entry                                 |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward_unbatched                                    |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward_non_contiguous_grad_output                   |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward_conflicting_indices                          |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward_dispatch                                     |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_rejects_indices_shape_mismatch                        |      1 |       0 |        1 |
| tests/test_mish.py                                | test_mish                                                               |      1 |       0 |        1 |
| tests/test_mish.py                                | test_mish_                                                              |      1 |       0 |        1 |
| tests/test_mish.py                                | test_mish_backward                                                      |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py               | test_moe_load_balance_loss_matches_reference                            |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py               | test_tle_path_with_irregular_large_shape                                |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py               | test_noncontiguous_logits_and_mask                                      |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py               | test_all_masked_tokens_return_zero                                      |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py               | test_default_top_k_is_two                                               |      1 |       0 |        1 |
| tests/test_moe_load_balance_loss.py               | test_moe_load_balance_loss_validation                                   |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss                                             |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_target_patterns                             |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_default_reduction                           |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_extra_reduction_values                      |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_out                                         |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_noncontiguous                               |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_backward                                    |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_backward_duplicate_targets                  |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_backward_strided_grad_out                   |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_backward_large_class_count                  |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_empty_batch                                 |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_class_count                                 |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_class_split_path                            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_special_values                              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_out_of_range_target                         |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_out_dtype                                   |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_out_invalid                                 |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_invalid_input_dtype                         |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_invalid_target_dtype                        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_invalid_target_shape                        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_invalid_reduction                           |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss.py              | test_multilabel_margin_loss_invalid_rank                                |      1 |       0 |        1 |
| tests/test_mvlgamma_.py                           | test_special_multigammaln                                               |      1 |       0 |        1 |
| tests/test_mvlgamma_.py                           | test_mvlgamma_                                                          |      1 |       0 |        1 |
| tests/test_nansum_backward.py                     | test_backward                                                           |      1 |       0 |        1 |
| tests/test_nansum_backward.py                     | test_dispatch_and_compute                                               |      1 |       0 |        1 |
| tests/test_nansum_backward.py                     | test_saved_hooks_and_fresh_data                                         |      1 |       0 |        1 |
| tests/test_nansum_backward.py                     | test_nondefault_stream                                                  |      1 |       0 |        1 |
| tests/test_nansum_backward.py                     | test_infinite_input_gradient                                            |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py          | test_backward                                                           |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py          | test_dispatch_and_compute                                               |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py          | test_saved_hooks_and_fresh_data                                         |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py          | test_nondefault_stream                                                  |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py          | test_groupnorm_padded_batches                                           |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py          | test_hw1_fixed_seed_fp64_derivative                                     |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py          | test_hw1_nearly_constant_groups                                         |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py          | test_disabled_outputs_launch_no_unused_kernel                           |      1 |       0 |        1 |
| tests/test_negative.py                            | test_negative                                                           |      1 |       0 |        1 |
| tests/test_nested_tensor_from_mask.py             | test_nested_tensor_from_mask                                            |      1 |       0 |        1 |
| tests/test_nested_tensor_from_mask.py             | test_nested_tensor_from_mask_no_mask_check                              |      1 |       0 |        1 |
| tests/test_nested_tensor_from_mask.py             | test_nested_tensor_from_mask_mask_check_raises                          |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer_backward.py    | test_nested_view_from_buffer_backward                                   |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer_backward.py    | test_nested_view_from_buffer_backward_empty                             |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer_backward.py    | test_nested_view_from_buffer_backward_autograd_chain                    |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer_backward.py    | test_nested_view_from_buffer_backward_bridge                            |      1 |       0 |        1 |
| tests/test_nextafter.py                           | test_nextafter                                                          |      1 |       0 |        1 |
| tests/test_nextafter.py                           | test_nextafter_                                                         |      1 |       0 |        1 |
| tests/test_nextafter.py                           | test_nextafter_out                                                      |      1 |       0 |        1 |
| tests/test_nextafter.py                           | test_nextafter_out_none                                                 |      1 |       0 |        1 |
| tests/test_nextafter.py                           | test_nextafter_inplace_is_self                                          |      1 |       0 |        1 |
| tests/test_nextafter.py                           | test_nextafter_rejects_out                                              |      1 |       0 |        1 |
| tests/test_nextafter.py                           | test_nextafter_edge_values                                              |      1 |       0 |        1 |
| tests/test_nextafter.py                           | test_nextafter_nan                                                      |      1 |       0 |        1 |
| tests/test_nextafter.py                           | test_nextafter_infinity                                                 |      1 |       0 |        1 |
| tests/test_nextafter.py                           | test_nextafter_small_values                                             |      1 |       0 |        1 |
| tests/flagtune/test_auto_failure_identity.py      | test_predictor_dependency_failure_is_shared_across_models               |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py      | test_predictor_preflight_initializes_once_under_concurrency             |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py      | test_unbound_failure_lookup_does_not_resolve_tensor_dtypes              |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py      | test_missing_fused_model_keeps_unfused_model_enabled                    |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py      | test_failure_isolates_platform_dtype_and_recovery                       |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py      | test_identity_discovery_failure_recovers_without_stale_state            |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py      | test_direct_tuner_retry_bypasses_best_config_cache                      |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py      | test_dispatch_switches_only_for_current_model                           |      0 |       1 |        1 |
| tests/flagtune/test_package.py                    | test_assemble_platform_package_preserves_base_and_overlays_children     |      0 |       1 |        1 |
| tests/flagtune/test_package.py                    | test_assemble_platform_package_rejects_duplicate_children               |      0 |       1 |        1 |
| tests/flagtune/test_package.py                    | test_assemble_platform_package_rejects_unexpected_new_identity          |      0 |       1 |        1 |
| tests/flagtune/test_package.py                    | test_assemble_platform_package_rejects_unexpected_final_identity        |      0 |       1 |        1 |
| tests/test_argsort.py                             | test_argsort_ascend_launcher_abi                                        |      0 |       1 |        1 |
| tests/test_avg_pool3d.py                          | test_avg_pool3d_backward_ascend_strided_grad                            |      0 |       1 |        1 |
| tests/test_clip.py                                | test_accuracy_clip_fp8                                                  |      0 |       1 |        1 |
| tests/test_clip.py                                | test_accuracy_clip__fp8                                                 |      0 |       1 |        1 |
| tests/test_index_add.py                           | test_index_add_graph_replay                                             |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_fp64_rejected                          |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_no_native_fp64_k32                     |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_ascend_slow_decay_spectrum             |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_ascend_long_rectangular                |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_ascend_shape_boundaries                |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                  | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper_large   |      0 |       1 |        1 |
| tests/test_metax_index_offset.py                  | test_metax_index_large_state_stride                                     |      0 |       1 |        1 |
| TOTAL                                             |                                                                         |    522 |      24 |      546 |
|                     filepath                     |                               function                               | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------ | -------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/test_nll_loss_nd.py                        | test_nll_loss_nd_forward                                             |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_nd.py                        | test_nll_loss_nd_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                    | test_norm_except_dim                                                 |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                    | test_norm_except_dim_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                    | test_norm_except_dim_pow                                             |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                            | test_numpy_T                                                         |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                            | test_numpy_T_shares_storage                                          |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                            | test_numpy_T_low_rank_distinct_object                                |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                            | test_numpy_T_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                            | test_numpy_T_strided_and_expanded                                    |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                            | test_numpy_T_lazy_conj_bit_forwarded                                 |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                            | test_numpy_T_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                            | test_numpy_T_rejects_non_tensor                                      |      1 |      0 |       0 |        1 |
| tests/test_outer.py                              | test_outer                                                           |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py     | test_padded_dense_to_jagged_forward_single                           |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py     | test_padded_dense_to_jagged_forward_multi                            |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py     | test_padded_dense_to_jagged_forward_infers_terminal_total_L          |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py     | test_padded_dense_to_jagged_forward_empty_output                     |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py     | test_padded_dense_to_jagged_forward_noncontiguous_dense              |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py     | test_padded_dense_to_jagged_forward_float64_preserves_bits           |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py     | test_padded_dense_to_jagged_forward_float16_preserves_bits           |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py     | test_padded_dense_to_jagged_forward_validation                       |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py     | test_padded_dense_to_jagged_forward_revalidates_mutated_offsets      |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_                                                  |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_default_params                                    |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_mean_std                                          |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_inplace_semantics                                 |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_batched_key                                       |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_stream_continuity                                 |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_large_offset                                      |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_statistics                                        |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                            | test_poisson                                                         |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                            | test_poisson_varying_rates                                           |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                            | test_poisson_large_lambda                                            |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                            | test_poisson_zero_rate                                               |      1 |      0 |       0 |        1 |
| tests/test_prelu_kernel.py                       | test_prelu_kernel                                                    |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_out                                         |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_half_way_values                             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_rejects_non_float32                         |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_out_dtype_mismatch                          |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_out_shape_mismatch                          |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_memory_format                               |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_public_entry_keeps_layout                   |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_zero_point_range                            |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_contiguous_unchanged                        |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_out_matches_native_layout                   |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_out_preserves_offset_and_strides            |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_out_mismatched_qparams                      |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_out_rejects_per_channel_out                 |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_out_aliasing_input                          |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_out_uses_triton_not_native_copy             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                | test_quantize_per_tensor_out_rejects_internally_overlapping_out      |      1 |      0 |       0 |        1 |
| tests/test_rand.py                               | test_rand                                                            |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                              | test_ravel                                                           |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                              | test_ravel_contiguous_view_path                                      |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                              | test_ravel_copy_path                                                 |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                              | test_ravel_copy_path_ranks                                           |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                              | test_ravel_complex                                                   |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                              | test_ravel_lazy_conj_bit_kept_on_view_path                           |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                              | test_ravel_neg_materialized_value                                    |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                              | test_ravel_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                              | test_ravel_rejects_non_tensor                                        |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                              | test_ravel_rejects_sparse_layout                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                   | test_reflection_pad3d                                                |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                   | test_reflection_pad3d_list_padding                                   |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                   | test_reflection_pad3d_empty_padding                                  |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                   | test_reflection_pad3d_4d_input                                       |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                   | test_reflection_pad3d_out                                            |      1 |      0 |       0 |        1 |
| tests/test_renorm.py                             | test_renorm                                                          |      1 |      0 |       0 |        1 |
| tests/test_renorm.py                             | test_renorm_                                                         |      1 |      0 |       0 |        1 |
| tests/test_renorm.py                             | test_renorm_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_renorm.py                             | test_renorm_backward_bfloat16_dot_rounding                           |      1 |      0 |       0 |        1 |
| tests/test_renorm.py                             | test_renorm_backward_unclipped                                       |      1 |      0 |       0 |        1 |
| tests/test_renorm.py                             | test_renorm_backward_registered_dispatch                             |      1 |      0 |       0 |        1 |
| tests/test_renorm.py                             | test_renorm_backward_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_renorm.py                             | test_renorm_backward_single_kernel                                   |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d.py                  | test_replication_pad3d                                               |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                  | test_resize_as_sparse__coo_grow                                      |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                  | test_resize_as_sparse__coo_identity                                  |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                  | test_resize_as_sparse__coo_empty_to_dense_dims                       |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                  | test_resize_as_sparse__coo_empty_change_dims                         |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                  | test_resize_as_sparse__coo_nonempty_dense_template_raises            |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                  | test_resize_as_sparse__coo_shrink_raises                             |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                  | test_resize_as_sparse__unsupported_layouts                           |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                  | test_resize_as_sparse__storage_alias                                 |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                  | test_resize_as_sparse__hybrid                                        |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                      | test_accuracy_rnn_relu_cell                                          |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                      | test_accuracy_rnn_relu_cell_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                      | test_accuracy_rnn_relu_cell_zero_sized                               |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                      | test_accuracy_rnn_relu_cell_invalid_input                            |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                      | test_accuracy_rnn_relu_cell_complex_rejected                         |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                      | test_accuracy_rnn_relu_cell_autograd_graph                           |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                      | test_accuracy_rnn_relu_cell_keyword_arguments                        |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack                                                       |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_zero_sized_trailing_dims                              |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_memory_format                                         |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_mixed_dtype_promotion                                 |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_out_memory_format                                     |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_out_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_out_resize                                            |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_out_dtype_cast                                        |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_out_non_castable_dtype_raises                         |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_out_device_mismatch_raises                            |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_out_overlapping_input_raises                          |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_shape_mismatch_raises                                 |      1 |      0 |       0 |        1 |
| tests/test_row_stack.py                          | test_row_stack_empty_list_raises                                     |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                              | test_rsqrt                                                           |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                              | test_rsqrt_                                                          |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                              | test_rsqrt_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                              | test_rsqrt_backward_registered_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                              | test_rsqrt_backward_noncontiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                              | test_rsqrt_backward_single_kernel                                    |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py  | test_scaled_dot_product_attention_math                               |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py  | test_scaled_dot_product_attention_math_gqa                           |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py  | test_scaled_dot_product_attention_math_positional_dropout_mask_gqa   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py  | test_scaled_dot_product_attention_math_broadcast_heads               |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py  | test_scaled_dot_product_attention_math_legacy_positional_scale       |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py  | test_scaled_dot_product_attention_math_empty_heads                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py  | test_scaled_dot_product_attention_math_empty_heads_invalid_broadcast |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py  | test_scaled_dot_product_attention_math_empty_grid                    |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py  | test_scaled_dot_product_attention_math_invalid_gqa                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py  | test_flaggems_sdpa_math_dispatch_gqa                                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                          | test_import_enumerates_all_cases_without_device_calls                |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                          | test_ascend_known_fnuz_conversion_is_unsupported                     |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                          | test_unrelated_compiler_errors_are_not_skipped                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                          | test_metax_known_native_rowwise_rejection                            |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                          | test_other_native_errors_are_not_skipped                             |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                          | test_resource_and_unknown_errors_propagate                           |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                          | test_unselected_tests_do_not_probe                                   |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                        | test_accuracy_select_copy                                            |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                        | test_accuracy_select_copy_noncontiguous_input                        |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                        | test_accuracy_select_copy_strided_input                              |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                        | test_accuracy_select_copy_broadcast_input                            |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                        | test_accuracy_select_copy_storage_offset                             |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                        | test_accuracy_select_copy_independent_storage                        |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                        | test_accuracy_select_copy_error_paths                                |      1 |      0 |       0 |        1 |
| tests/test_sign.py                               | test_sign                                                            |      1 |      0 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_sign.py                               | test_sign_                                                           |      1 |      0 |       0 |        1 |
| tests/test_sign.py                               | test_sign__noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_sign.py                               | test_sign_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_sign.py                               | test_sign_noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_resizes_empty_tensor                                   |      1 |      0 |       0 |        1 |
| tests/test_sign.py                               | test_sign_out_rejects_mismatched_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_sign.py                               | test_sign_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_sign.py                               | test_sign_rejects_complex                                            |      1 |      0 |       0 |        1 |
| tests/test_skip_layer_norm.py                    | test_skip_layernorm                                                  |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d                                             |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_projection                                  |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_out                                         |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_wide_tile_selection                         |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_unbatched                                   |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_negative_padding                            |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_non_square_geometry                         |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_strided_input                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_channels_last                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_symint_pair                                 |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                | test_slow_conv_dilated2d_error_message                               |      1 |      0 |       0 |        1 |
| tests/test_soft_margin_loss.py                   | test_soft_margin_loss                                                |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                      | test_vjp                                                             |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                      | test_registered_forward_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                      | test_rank9_and_scalar_view                                           |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                      | test_index_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                      | test_prepared_fresh_gradients                                        |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                      | test_prepared_current_stream_and_hooks                               |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                      | test_prepared_saved_tensor_hook_layout                               |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                      | test_sort_backward_saves_indices_and_allows_input_mutation           |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                      | test_sort_backward_preserves_index_version_check                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py           | test_sparse_bsr_tensor_unsafe                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py           | test_sparse_bsr_tensor_unsafe_dtype                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py           | test_sparse_bsr_tensor_unsafe_skips_index_validation                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                    | test_sparse_csr_prod                                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                    | test_sparse_csr_prod_ignores_unstored_zeros                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                    | test_sparse_csr_prod_stored_zero_wins                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                    | test_sparse_csr_prod_empty_input                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                    | test_sparse_csr_prod_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                    | test_sparse_csr_prod_unsorted_columns                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                    | test_sparse_csr_prod_empty_rows_and_columns                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                    | test_sparse_csr_prod_out                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_prod.py                    | test_sparse_csr_prod_rejects_bad_request                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py     | test_sparse_mm_reduce_impl_backward                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py     | test_sparse_mm_reduce_impl_backward_output_mask                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py     | test_sparse_mm_reduce_impl_backward_empty_rows                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py     | test_sparse_mm_reduce_impl_backward_large_n                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py     | test_sparse_mm_reduce_impl_backward_rejects_strided_self             |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py     | test_sparse_mm_reduce_impl_backward_rejects_shape_mismatch           |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py     | test_sparse_mm_reduce_impl_backward_rejects_unknown_reduce           |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py     | test_sparse_mm_reduce_impl_backward_rejects_prod                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py     | test_sparse_mm_reduce_impl_backward_strided_inputs                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py     | test_dispatch_reaches_gems_impl                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py               | test_sparse_sparse_matmul                                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py               | test_sparse_sparse_matmul_structure_and_zeros                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py               | test_sparse_sparse_matmul_out                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py               | test_sparse_sparse_matmul_rejects_shape_mismatch                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py               | test_sparse_sparse_matmul_rejects_dtype_mismatch                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py               | test_sparse_sparse_matmul_rejects_dense_operand                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py               | test_dispatch_reaches_gems_impl                                      |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py     | test_special_chebyshev_polynomial_t                                  |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py     | test_special_chebyshev_polynomial_t_out_of_domain                    |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py     | test_special_chebyshev_polynomial_t_degrees                          |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py     | test_special_chebyshev_polynomial_t_tensor_degree                    |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py     | test_special_chebyshev_polynomial_t_out                              |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py     | test_special_chebyshev_polynomial_t_rejects_unsupported_dtype        |      1 |      0 |       0 |        1 |
| tests/test_special_erfinv.py                     | test_special_erfinv                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_erfinv.py                     | test_special_erfinv_out                                              |      1 |      0 |       0 |        1 |
| tests/test_special_erfinv.py                     | test_special_erfinv_                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_i0e.py                        | test_special_i0e                                                     |      1 |      0 |       0 |        1 |
| tests/test_special_i0e.py                        | test_special_i0e_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit_out                                               |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit_eps_none                                          |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit_extreme_values                                    |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit_nan_input                                         |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit_inf_input                                         |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit_out_of_range                                      |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit_out_eps_none                                      |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit_out_out_of_range                                  |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit_out_extreme_values                                |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit_out_nan_input                                     |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                      | test_special_logit_out_inf_input                                     |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                        | test_special_psi                                                     |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                        | test_special_psi_layout                                              |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                        | test_special_psi_boundary_values                                     |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                        | test_special_psi_special_values                                      |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                        | test_special_psi_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                        | test_special_psi_out_promoted                                        |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                        | test_special_psi_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                        | test_special_psi_rejects_unsupported_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                        | test_special_psi_rejects_non_tensor_input                            |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                        | test_special_psi_out_rejects_incompatible_dtype                      |      1 |      0 |       0 |        1 |
| tests/test_special_sinc.py                       | test_special_sinc                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_sinc.py                       | test_special_sinc_small_int                                          |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                            | test_spsolve_vector_rhs                                              |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                            | test_spsolve_identity                                                |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                            | test_spsolve_rejects_matrix_rhs                                      |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                            | test_spsolve_rejects_left_false                                      |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                            | test_spsolve_rejects_device_mismatch                                 |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                            | test_spsolve_requires_csr                                            |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                            | test_spsolve_requires_square                                         |      1 |      0 |       0 |        1 |
| tests/test_stack.py                              | test_stack                                                           |      1 |      0 |       0 |        1 |
| tests/test_stack.py                              | test__stack                                                          |      1 |      0 |       0 |        1 |
| tests/test_stack.py                              | test__stack_dim_out_of_range                                         |      1 |      0 |       0 |        1 |
| tests/test_stack.py                              | test__stack_complex                                                  |      1 |      0 |       0 |        1 |
| tests/test_stack.py                              | test__stack_dim_out_of_range_single_input                            |      1 |      0 |       0 |        1 |
| tests/test_stack.py                              | test__stack_zero_sized                                               |      1 |      0 |       0 |        1 |
| tests/test_subtract_.py                          | test_subtract                                                        |      1 |      0 |       0 |        1 |
| tests/test_subtract_.py                          | test_subtract_                                                       |      1 |      0 |       0 |        1 |
| tests/test_swiglu.py                             | test_swiglu                                                          |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                     | test_typed_pointer                                                   |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                     | test_typed_pointer_reinterpret_with_offset                           |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                     | test_typed_pointer_as_is                                             |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                     | test_strided_buffer_slice                                            |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_rejects_unsupported_dtype         |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_optional_grads                    |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_noncontiguous                     |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_end_to_end                        |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_reshaped_workspace                |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_empty                             |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_special_values                    |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_requires_no_grad                  |      1 |      0 |       0 |        1 |
| tests/test_topk.py                               | test_topk                                                            |      1 |      0 |       0 |        1 |
| tests/test_topk.py                               | test_topk_3d_lastdim                                                 |      1 |      0 |       0 |        1 |
| tests/test_topk.py                               | test_topk_non_contiguous_input                                       |      1 |      0 |       0 |        1 |
| tests/test_topk.py                               | test_topk_radix_tle_config_uses_large_fp32_shape_heuristic           |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz                                                           |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_edge_cases                                                |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_large_reduction                                           |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_empty_input                                               |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_single_length_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_invalid_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_int_promotion                                             |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_fp64                                                      |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_complex                                                   |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_bool                                                      |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_invalid_dx                                                |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_empty_dim_ordering                                        |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_single_length_dim_ordering                                |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_bool_complex_ordering                                     |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                              | test_trapz_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide                                                     |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_                                                    |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_tensor_scalar                                       |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_tensor_scalar_                                      |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_scalar_tensor                                       |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_tensor_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_tensor_inplace_dispatch                             |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                            | test_uniform_                                                        |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                            | test_uniform                                                         |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                            | test_uniform_rejects_inverted_interval                               |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                            | test_uniform_upper_bound_zero                                        |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                   | test_unsafe_index_put_acc_false                                      |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                   | test_unsafe_index_put_acc_true                                       |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                   | test_unsafe_index_put_index_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                   | test_unsafe_index_put_error_all_none                                 |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                   | test_unsafe_index_put_error_too_many_indices                         |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                   | test_unsafe_index_put_mixed_none_and_tensor                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py             | test_upsample_bilinear2d_aa                                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py             | test_upsample_bilinear2d_aa_downsampling                             |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py             | test_upsample_bilinear2d_aa_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py             | test_upsample_bilinear2d_aa_empty_and_singleton                      |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d.py                 | test_upsample_nearest2d                                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact3d.py           | test_upsample_nearest_exact3d                                        |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args                                 |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_invalid                         |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_dense_and_scalar                |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_invalid_high_rank               |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_values_nnz                      |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_singleton_uncoalesced_values    |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_strided_offset                  |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_error_across_tiles              |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_index_dtype_message             |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_dispatch                        |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean                                                        |      1 |      0 |       0 |        1 |
| tests/test_weight_int4pack_mm.py                 | test_weight_int4pack_mm                                              |      1 |      0 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py | test_wrapped_quantized_linear_prepacked                              |      1 |      0 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py | test_wrapped_quantized_linear_prepacked_empty_batch                  |      1 |      0 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py | test_wrapped_quantized_linear_prepacked_empty_weight_dimension       |      1 |      0 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py | test_wrapped_quantized_linear_prepacked_rejects_vector_input         |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                              | test_ravel_strided_offset_lazy_bits                                  |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                              | test_ravel_bfloat16_lazy_neg_copy                                    |      0 |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                   | test_reflection_pad3d_ascend_layout_and_crop                         |      0 |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                   | test_reflection_pad3d_ascend_writes_out                              |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                          | test_scaled_mm                                                       |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                          | test_scaled_mm_out                                                   |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                          | test_scaled_mm_empty                                                 |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                          | test_scaled_mm_schema                                                |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                          | test_scaled_mm_fast_route                                            |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                          | test_scaled_mm_descriptor_dtype_switch                               |      0 |      0 |       1 |        1 |
| tests/test_special_sinc.py                       | test_special_sinc_float8                                             |      0 |      0 |       1 |        1 |
| tests/test_topk.py                               | test_topk_radix_tle_large_fp32_k256_correctness                      |      0 |      0 |       1 |        1 |
| tests/test_topk.py                               | test_topk_ascend_dsa                                                 |      0 |      0 |       1 |        1 |
| tests/test_subtract_.py                          | test_subtract_float_alpha_rejected                                   |      0 |      1 |       0 |        1 |
| tests/test_subtract_.py                          | test_subtract__float_alpha_rejected                                  |      0 |      1 |       0 |        1 |
| TOTAL                                            |                                                                      |    330 |      2 |      13 |      345 |
