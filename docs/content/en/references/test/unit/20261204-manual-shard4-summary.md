|                        filepath                         |                               function                                | passed | skipped | SUBTOTAL |
| ------------------------------------------------------- | --------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/ppu/test_gemm_row_mask_hint.py                    | tests/ppu/test_gemm_row_mask_hint.py                                  |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward_saved_state_arithmetic_range            |      0 |       1 |        1 |
| tests/test_max.py                                       | test_max_all_neg_inf                                                  |      0 |       1 |        1 |
| tests/test_max.py                                       | test_max_int                                                          |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8                                                      |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_mthreads_prequantized                                |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_mthreads_large_k_scales                              |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_mthreads_skinny_epilogue                             |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_mthreads_dense_reuse                                 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_graph_updates                                        |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_empty                                                |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_output_dtype                                         |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_independent_and_invalid_out                          |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_mthreads_broadcast                                   |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_invalid_inputs_and_scales                            |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_scalar_shapes                                        |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_mthreads_scaled_mm_interface                         |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_mthreads_default_dtype                               |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_mthreads_invalid_epilogue                            |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_mthreads_strided_epilogue                            |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_hopper_external_scales                               |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_hopper_torch_interface                               |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                               | test_mm_w8a8_fp8_hopper_torch_rowwise                                 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                | test_nan_to_num_hygon_special_values                                  |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                | test_nan_to_num_hygon_storage_offset                                  |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                | test_nan_to_num_hygon_fallback                                        |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                | test_nan_to_num_hygon_scalar_delegates                                |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                | test_nan_to_num_hygon_metadata_delegates                              |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_small_boundaries                                |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_integer_dtype_raises                            |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_complex_dtype_raises                            |      0 |       1 |        1 |
| tests/test_cosine_embedding_loss.py                     | test_cosine_embedding_loss                                            |      1 |       0 |        1 |
| tests/test_le_.py                                       | test_le_                                                              |      1 |       0 |        1 |
| tests/test_le_.py                                       | test_le_scalar_                                                       |      1 |       0 |        1 |
| tests/test_multinomial.py                               | test_multinomial_with_replacement                                     |      1 |       0 |        1 |
| tests/test_multinomial.py                               | test_multinomial_with_replacement_1                                   |      1 |       0 |        1 |
| tests/test_multinomial.py                               | test_multinomial_does_not_mutate_input                                |      1 |       0 |        1 |
| tests/test_multinomial.py                               | test_multinomial_without_replacement                                  |      1 |       0 |        1 |
| tests/test_atan_backward.py                             | test_atan_backward                                                    |      1 |       0 |        1 |
| tests/test_atan_backward.py                             | test_backward_real_dispatch                                           |      1 |       0 |        1 |
| tests/test_atan_backward.py                             | test_backward_uses_gems_compute                                       |      1 |       0 |        1 |
| tests/test_atan_backward.py                             | test_backward_cached_launch_stream_and_fresh_values                   |      1 |       0 |        1 |
| tests/test_atan_backward.py                             | test_backward_keeps_first_order_contract                              |      1 |       0 |        1 |
| tests/test_addcmul_.py                                  | test_addcmul_                                                         |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                              | test_max_unpool2d                                                     |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                              | test_max_unpool2d_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                              | test_max_unpool2d_backward                                            |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                              | test_max_unpool2d_backward_public_entry                               |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                              | test_max_unpool2d_backward_unbatched                                  |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                              | test_max_unpool2d_backward_non_contiguous_grad_output                 |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                              | test_max_unpool2d_backward_conflicting_indices                        |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                              | test_max_unpool2d_backward_dispatch                                   |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                              | test_max_unpool2d_rejects_indices_shape_mismatch                      |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                     | test_accuracy_nested_tensor_strides                                   |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                     | test_nested_tensor_strides_stored_noncontiguous                       |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                     | test_nested_tensor_strides_stored_transposed                          |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                     | test_nested_tensor_strides_empty_nested                               |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                     | test_nested_tensor_strides_scalar_nesting                             |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                     | test_nested_tensor_strides_cpu_nested                                 |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                     | test_nested_tensor_strides_non_nested_error                           |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                     | test_nested_tensor_strides_dispatch_stability                         |      1 |       0 |        1 |
| tests/test_nested_tensor_strides.py                     | test_nested_tensor_strides_registered_on_autograd_key                 |      1 |       0 |        1 |
| tests/test_pack_padded_sequence.py                      | test_pack_padded_sequence                                             |      1 |       0 |        1 |
| tests/test_pack_padded_sequence.py                      | test_pack_padded_sequence_ragged_lengths                              |      1 |       0 |        1 |
| tests/test_special_gammainc.py                          | test_special_gammainc                                                 |      1 |       0 |        1 |
| tests/test_special_gammainc.py                          | test_special_gammainc_boundary_x_zero                                 |      1 |       0 |        1 |
| tests/test_special_gammainc.py                          | test_special_gammainc_boundary_a_one                                  |      1 |       0 |        1 |
| tests/test_special_gammainc.py                          | test_special_gammainc_boundary_large_x                                |      1 |       0 |        1 |
| tests/test_special_gammainc.py                          | test_special_gammainc_broadcast                                       |      1 |       0 |        1 |
| tests/test_flipud.py                                    | test_accuracy_flipud                                                  |      1 |       0 |        1 |
| tests/test_flipud.py                                    | test_accuracy_flipud_non_float                                        |      1 |       0 |        1 |
| tests/test_flipud.py                                    | test_accuracy_flipud_complex                                          |      1 |       0 |        1 |
| tests/test_flipud.py                                    | test_accuracy_flipud_autograd                                         |      1 |       0 |        1 |
| tests/test_flipud.py                                    | test_accuracy_flipud_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_flipud.py                                    | test_flipud_rejects_zero_dimensional_input                            |      1 |       0 |        1 |
| tests/test_var_mean.py                                  | test_var_mean                                                         |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test_conj_physical                                                    |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test_conj_physical_complex                                            |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test__conj_physical_layout_parity                                     |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test__conj_physical_real_does_not_alias                               |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test__conj_physical_conj_bit_input                                    |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test__conj_physical_empty                                             |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test__conj_physical_matches_backward_formula                          |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test__conj_physical_out_layout_parity                                 |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test__conj_physical_out_non_contiguous                                |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test__conj_physical_out_resizes                                       |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test__conj_physical_out_rejects_wrong_dtype                           |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test_conj_physical_backward_                                          |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test_conj_physical_backward_expanded_grad                             |      1 |       0 |        1 |
| tests/test_conj_physical.py                             | test_conj_physical_backward_noncontiguous_input                       |      1 |       0 |        1 |
| tests/test_chunk_cat.py                                 | test_chunk_cat_1d                                                     |      1 |       0 |        1 |
| tests/test_chunk_cat.py                                 | test_chunk_cat_2d_dim0                                                |      1 |       0 |        1 |
| tests/test_chunk_cat.py                                 | test_chunk_cat_2d_dim1                                                |      1 |       0 |        1 |
| tests/test_chunk_cat.py                                 | test_chunk_cat_multiple_tensors                                       |      1 |       0 |        1 |
| tests/test_weight_int4pack_mm.py                        | test_weight_int4pack_mm                                               |      1 |       0 |        1 |
| tests/test_sort_backward.py                             | test_vjp                                                              |      1 |       0 |        1 |
| tests/test_sort_backward.py                             | test_registered_forward_backward                                      |      1 |       0 |        1 |
| tests/test_sort_backward.py                             | test_rank9_and_scalar_view                                            |      1 |       0 |        1 |
| tests/test_sort_backward.py                             | test_index_autograd                                                   |      1 |       0 |        1 |
| tests/test_sort_backward.py                             | test_prepared_fresh_gradients                                         |      1 |       0 |        1 |
| tests/test_sort_backward.py                             | test_prepared_current_stream_and_hooks                                |      1 |       0 |        1 |
| tests/test_sort_backward.py                             | test_prepared_saved_tensor_hook_layout                                |      1 |       0 |        1 |
| tests/test_sort_backward.py                             | test_sort_backward_saves_indices_and_allows_input_mutation            |      1 |       0 |        1 |
| tests/test_sort_backward.py                             | test_sort_backward_preserves_index_version_check                      |      1 |       0 |        1 |
| tests/test_log1p.py                                     | test_log1p                                                            |      1 |       0 |        1 |
| tests/test_log1p.py                                     | test_log1p_                                                           |      1 |       0 |        1 |
| tests/test_log1p.py                                     | test_log1p_backward                                                   |      1 |       0 |        1 |
| tests/test_log1p.py                                     | test_log1p_backward_expanded_grad                                     |      1 |       0 |        1 |
| tests/test_log1p.py                                     | test_log1p_backward_special_values                                    |      1 |       0 |        1 |
| tests/test_log1p.py                                     | test_log1p_backward_matches_aten_rounding                             |      1 |       0 |        1 |
| tests/test_log1p.py                                     | test_log1p_backward_via_torch_dispatch                                |      1 |       0 |        1 |
| tests/test_log1p.py                                     | test_log1p_backward_fused_kernel_count                                |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add                                                              |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_complex                                                      |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_                                                             |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_tensor_scalar                                                |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_tensor_scalar_                                               |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_scalar_tensor                                                |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_scalar_scalar                                                |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_backward                                                     |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_backward_broadcast                                           |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_backward_complex                                             |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_backward_single_input                                        |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_backward_mixed_dtype                                         |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_backward_empty                                               |      1 |       0 |        1 |
| tests/test_add.py                                       | test_add_backward_fused_kernel_count                                  |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py | test_accuracy_fake_quantize_per_tensor_affine_cachemask               |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py | test_accuracy_fake_quantize_per_tensor_affine_cachemask_boundaries    |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py | test_accuracy_fake_quantize_per_tensor_affine_cachemask_out           |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py | test_accuracy_fake_quantize_per_tensor_affine_cachemask_noncontiguous |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py | test_accuracy_fake_quantize_per_tensor_affine_cachemask_empty         |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py | test_fake_quantize_per_tensor_affine_cachemask_invalid_qparams        |      1 |       0 |        1 |
| tests/test_convert_weight_to_int4pack.py                | test_convert_weight_to_int4pack                                       |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_acc_false                                       |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_acc_true                                        |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_index_dtype                                     |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_error_all_none                                  |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_error_too_many_indices                          |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_mixed_none_and_tensor                           |      1 |       0 |        1 |
| tests/test_special_log_ndtr.py                          | test_special_log_ndtr                                                 |      1 |       0 |        1 |
| tests/test_renorm_.py                                   | test_renorm_                                                          |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                           | test_norm_except_dim                                                  |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                           | test_norm_except_dim_dim                                              |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                           | test_norm_except_dim_pow                                              |      1 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                        | test_bitwise_and_scalar                                               |      1 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                        | test_bitwise_and_scalar_                                              |      1 |       0 |        1 |
| tests/test_accuracy_utils.py                            | test_gems_log_prefix                                                  |      1 |       0 |        1 |
| tests/test_accuracy_utils.py                            | test_gems_log_logger                                                  |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward                                         |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward_dim_sweep                               |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward_cpu_oracle                              |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward_native_dropout                          |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward_empty_gems_cpu_oracle                   |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_scaled_dot_product_cudnn_attention_backward                      |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_efficient_attention_backward                                     |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_scaled_dot_product_efficient_attention_backward                  |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_scaled_dot_product_flash_attention_backward                      |      1 |       0 |        1 |
| tests/test_igammac_.py                                  | test_special_gammaincc                                                |      1 |       0 |        1 |
| tests/test_igammac_.py                                  | test_igammac_                                                         |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh                                                  |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_empty                                            |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_identity                                         |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_degenerate_eigenvalues                           |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_ascending_order                                  |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_trace_is_preserved                               |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_reads_requested_triangle                         |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_default_uplo_is_lower                            |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_batch_independence                               |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_invalid_shape                                    |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_invalid_uplo                                     |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_rejects_complex                                  |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_fp64_preserved                                   |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_autograd_input_is_detached                       |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_out                                              |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_out_resize                                       |      1 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                           | test_linalg_eigvalsh_out_rejects_mismatched_dtype                     |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_fresh_tensor                                             |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_bumps_on_inplace_ops                                     |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_inplace_under_no_grad                                    |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_views_share_base_counter                                 |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_noncontiguous_and_strided_views                          |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_dtype_sweep                                              |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_sparse_layouts                                           |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_inference_mode_raises                                    |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_meta_tensor                                              |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_matches_reference_table                                  |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_dispatch_sentinel_composite_key                          |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_disjoint_from_native_neighbors                           |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_non_tensor_input                                         |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_bump_sequence_matches_native                             |      1 |       0 |        1 |
| tests/test_sum_to_size.py                               | test_sum_to_size                                                      |      1 |       0 |        1 |
| tests/test_sum_to_size.py                               | test_sum_to_size_extreme                                              |      1 |       0 |        1 |
| tests/test_slice_scatter.py                             | test_slice_scatter                                                    |      1 |       0 |        1 |
| tests/test_slice_scatter.py                             | testslice_scatter_with_self_overlapping_input                         |      1 |       0 |        1 |
| tests/test_blackman_window.py                           | test_blackman_window                                                  |      1 |       0 |        1 |
| tests/test_blackman_window.py                           | test_blackman_window_periodic                                         |      1 |       0 |        1 |
| tests/test_lstm.py                                      | test_lstm                                                             |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d.py                      | test_upsample_trilinear3d                                             |      1 |       0 |        1 |
| tests/test_embedding_sparse_backward.py                 | test_embedding_sparse_backward                                        |      1 |       0 |        1 |
| tests/test_and_scalar.py                                | test_and_scalar_bool                                                  |      1 |       0 |        1 |
| tests/test_and_scalar.py                                | test_and_scalar_int                                                   |      1 |       0 |        1 |
| tests/test_and_scalar.py                                | test_and_scalar_dtype_boundary_scalars                                |      1 |       0 |        1 |
| tests/test_and_scalar.py                                | test_and_scalar_uniform_input                                         |      1 |       0 |        1 |
| tests/test_logical_xor.py                               | test_logical_xor                                                      |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot                                                        |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_out                                                    |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_invalid_dims                                           |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_dtype_device_validation                                |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_out_contract                                           |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_unsupported_dtypes                                     |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_backward                                               |      1 |       0 |        1 |
| tests/test_unfold_copy.py                               | test_unfold_copy                                                      |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                | test_cudnn_convolution_add_relu_reference                             |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                | test_cudnn_convolution_add_relu                                       |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                | test_cudnn_convolution_add_relu_alpha_types                           |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                | test_cudnn_convolution_add_relu_bias_shape                            |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                | test_cudnn_convolution_add_relu_special_values                        |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                | test_cudnn_convolution_add_relu_empty                                 |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                | test_cudnn_convolution_add_relu_invalid_ndim                          |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                | test_cudnn_convolution_add_relu_out                                   |      1 |       0 |        1 |
| tests/test_mse_loss.py                                  | test_mse_loss                                                         |      1 |       0 |        1 |
| tests/test_pixel_unshuffle.py                           | test_pixel_unshuffle                                                  |      1 |       0 |        1 |
| tests/test_pixel_unshuffle.py                           | test_pixel_unshuffle_out                                              |      1 |       0 |        1 |
| tests/test_special_entr.py                              | test_special_entr                                                     |      1 |       0 |        1 |
| tests/test_max.py                                       | test_max                                                              |      1 |       0 |        1 |
| tests/test_max.py                                       | test_max_uncontiguous                                                 |      1 |       0 |        1 |
| tests/test_max.py                                       | test_max_dim                                                          |      1 |       0 |        1 |
| tests/test_max.py                                       | test_max_dim_big_shape                                                |      1 |       0 |        1 |
| tests/test_max.py                                       | test_max_backward_full_reduction                                      |      1 |       0 |        1 |
| tests/test_max.py                                       | test_max_backward_full_reduction_ties                                 |      1 |       0 |        1 |
| tests/test_max.py                                       | test_max_backward_dim                                                 |      1 |       0 |        1 |
| tests/test_max.py                                       | test_max_backward_dim_ties                                            |      1 |       0 |        1 |
| tests/test_max.py                                       | test_max_backward_dim_nan                                             |      1 |       0 |        1 |
| tests/test_max.py                                       | test_max_backward_full_reduction_nan                                  |      1 |       0 |        1 |
| tests/test_max.py                                       | test_max_backward_autograd_dispatch                                   |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_registers_operators_to_torch_ops_namespace                       |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_idempotent_multiple_calls                                        |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_callable                                            |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_with_clamp_callable                                 |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_rms_norm_callable                                                |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_dtypes                                              |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_shapes                                              |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py          | test_accuracy_has_compatible_shallow_copy_type                        |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py          | test_accuracy_has_compatible_shallow_copy_type_dense_family           |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py          | test_accuracy_has_compatible_shallow_copy_type_sparse_family          |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py          | test_accuracy_has_compatible_shallow_copy_type_opaque                 |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py          | test_accuracy_has_compatible_shallow_copy_type_cross_family           |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_strided                                 |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_noncontiguous                           |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_sparse_coo                              |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_sparse_compressed                       |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_matches_reference_table                 |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_fresh_storage_and_resize_independence   |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_device_is_cpu_for_cuda_input            |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_quantized_and_pinned                    |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_disjoint_from_native_neighbors          |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_dispatch_sentinel                       |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__identity                                          |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__sparse_dims_grow                                  |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__hybrid_sparse_dims_grow                           |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow                                   |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow_complex                           |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__empty_reinterpret                                 |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__non_empty_rejects                                 |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__rejects_non_coo                                   |      1 |       0 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim                                                   |      1 |       0 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim_dtypes                                            |      1 |       0 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim_none                                              |      1 |       0 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim_noncontiguous                                     |      1 |       0 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim_out                                               |      1 |       0 |        1 |
| tests/test_upsample_nearest1d.py                        | test_upsample_nearest1d                                               |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py        | test_empty_per_channel_affine_quantized                               |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py        | test_empty_per_channel_affine_quantized_axis                          |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py        | test_empty_per_channel_affine_quantized_float_zero_points             |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py        | test_empty_per_channel_affine_quantized_device_default_cpu            |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py        | test_empty_per_channel_affine_quantized_memory_format                 |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py        | test_empty_per_channel_affine_quantized_requires_quantized_dtype      |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py        | test_empty_per_channel_affine_quantized_rejects_bad_qparams           |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py        | test_empty_per_channel_affine_quantized_rejects_string_memory_format  |      1 |       0 |        1 |
| tests/test_special_i0.py                                | test_special_i0                                                       |      1 |       0 |        1 |
| tests/test_special_i0.py                                | test_special_i0_out                                                   |      1 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh                                                             |      1 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh_large_values                                                |      1 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh_                                                            |      1 |       0 |        1 |
| tests/test_numpy_T.py                                   | test_numpy_T                                                          |      1 |       0 |        1 |
| tests/test_numpy_T.py                                   | test_numpy_T_shares_storage                                           |      1 |       0 |        1 |
| tests/test_numpy_T.py                                   | test_numpy_T_low_rank_distinct_object                                 |      1 |       0 |        1 |
| tests/test_numpy_T.py                                   | test_numpy_T_noncontiguous                                            |      1 |       0 |        1 |
| tests/test_numpy_T.py                                   | test_numpy_T_strided_and_expanded                                     |      1 |       0 |        1 |
| tests/test_numpy_T.py                                   | test_numpy_T_lazy_conj_bit_forwarded                                  |      1 |       0 |        1 |
| tests/test_numpy_T.py                                   | test_numpy_T_autograd                                                 |      1 |       0 |        1 |
| tests/test_numpy_T.py                                   | test_numpy_T_rejects_non_tensor                                       |      1 |       0 |        1 |
| tests/test_linalg_cond.py                               | test_linalg_cond                                                      |      1 |       0 |        1 |
| tests/test_linalg_cond.py                               | test_linalg_cond_with_p                                               |      1 |       0 |        1 |
| tests/test_linalg_cond.py                               | test_linalg_cond_svd                                                  |      1 |       0 |        1 |
| tests/test_affine_grid_generator.py                     | test_affine_grid_generator                                            |      1 |       0 |        1 |
| tests/test_geqrf.py                                     | test_geqrf                                                            |      1 |       0 |        1 |
| tests/test_geqrf.py                                     | test_geqrf_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_geqrf.py                                     | test_geqrf_return_structure                                           |      1 |       0 |        1 |
| tests/test_geqrf.py                                     | test_geqrf_zero_and_tiny_sizes                                        |      1 |       0 |        1 |
| tests/test_fractional_max_pool3d_backward.py            | test_accuracy_fractional_max_pool3d_backward                          |      1 |       0 |        1 |
| tests/test_nan_to_num.py                                | test_nan_to_num                                                       |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                                | test_te_rmsnorm_fwd                                                   |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                                | test_te_rmsnorm_fwd_n1                                                |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                                | test_te_rmsnorm_fwd_vs_te                                             |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                                | test_te_rmsnorm_bwd                                                   |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                                | test_te_rmsnorm_bwd_vs_te                                             |      1 |       0 |        1 |
| tests/test_softshrink.py                                | test_softshrink                                                       |      1 |       0 |        1 |
| tests/test_softshrink.py                                | test_softshrink_out                                                   |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                            | test_accuracy_quantized_lstm                                          |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                            | test_accuracy_quantized_lstm_bidirectional                            |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                            | test_accuracy_quantized_lstm_no_bias                                  |      1 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                      | test_cumulative_trapezoid                                             |      1 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                      | test_cumulative_trapezoid_large                                       |      1 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                      | test_cumulative_trapezoid_dim                                         |      1 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                      | test_cumulative_trapezoid_dx                                          |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift_                                             |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift__shapes                                      |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift__ranges                                      |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift__counts                                      |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift__broadcast                                   |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift__bools                                       |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool2d_backward.py              | test_adaptive_avg_pool2d_backward                                     |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_mixed                                               |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_tensor                                       |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_float                                               |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_float_                                              |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_int                                                 |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_int_                                                |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_scalar                                       |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_inplace_float                                |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_inplace_int                                  |      1 |       0 |        1 |
| tests/test_linalg_cross.py                              | test_linalg_cross                                                     |      1 |       0 |        1 |
| tests/test_linalg_cross.py                              | test_linalg_cross_noncontiguous_input_and_out                         |      1 |       0 |        1 |
| tests/test_linalg_cross.py                              | test_linalg_cross_rejects_different_input_ranks                       |      1 |       0 |        1 |
| tests/test_linalg_cross.py                              | test_linalg_cross_conjugated_view                                     |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate.py        | test_unsafe_masked_index_put_accumulate                               |      1 |       0 |        1 |
| tests/test_sinc.py                                      | test_sinc                                                             |      1 |       0 |        1 |
| tests/test_sinc.py                                      | test_sinc_                                                            |      1 |       0 |        1 |
| tests/test_arccos.py                                    | test_arccos                                                           |      1 |       0 |        1 |
| tests/test_arccos.py                                    | test_arccos_                                                          |      1 |       0 |        1 |
| tests/test_gt_backward_.py                              | test_gt_inplace_backward                                              |      1 |       0 |        1 |
| tests/test_gt_backward_.py                              | test_gt_inplace_version_invalidates_saved_tensor                      |      1 |       0 |        1 |
| tests/test_gt_backward_.py                              | test_gt_inplace_rejects_grad_leaf                                     |      1 |       0 |        1 |
| tests/test_gt_backward_.py                              | test_gt_inplace_tensor_other_only_grad_broadcast                      |      1 |       0 |        1 |
| tests/test_gt_backward_.py                              | test_gt_inplace_version_of_non_grad_receiver                          |      1 |       0 |        1 |
| tests/test_logical_and.py                               | test_logical_and                                                      |      1 |       0 |        1 |
| tests/test_logical_and.py                               | test_logical_and_                                                     |      1 |       0 |        1 |
| tests/test_flip.py                                      | test_flip_backward                                                    |      1 |       0 |        1 |
| tests/test_flip.py                                      | test_flip_backward_empty_or_singleton                                 |      1 |       0 |        1 |
| tests/test_flip.py                                      | test_flip                                                             |      1 |       0 |        1 |
| tests/test_flip.py                                      | test_flip_with_non_dense_input                                        |      1 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py            | test_nested_tensor_from_tensor_list                                   |      1 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py            | test_dispatch_reaches_gems_impl                                       |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py             | test_binary_cross_entropy_backward                                    |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py             | test_binary_cross_entropy_backward_weighted                           |      1 |       0 |        1 |
| tests/test_unfold_backward.py                           | test_unfold_backward                                                  |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_ind2                                            |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_ind1                                            |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_non_spd                                         |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_zero_diagonal_pivot                             |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_blocked_path                                    |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_ind3                                            |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_ind1_higher_dim                                 |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_singular                                        |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_out                                             |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_non_positive_ind                                |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_invalid_input                                   |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_non_contiguous                                  |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_non_spd_blocked_path                            |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_blocked_path_singular                           |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_input_not_mutated                               |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_out_overwrites_and_non_contiguous               |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_permutation_4x4                                 |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                          | test_linalg_tensorinv_degenerate_leading_block                        |      1 |       0 |        1 |
| tests/test_masked_scale.py                              | test_masked_scale                                                     |      1 |       0 |        1 |
| tests/test_replication_pad3d.py                         | test_replication_pad3d                                                |      1 |       0 |        1 |
| tests/test_bilinear.py                                  | test_bilinear                                                         |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_div                                                        |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_divide_                                                    |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_divide_scalar_scalar                                       |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_divide_tensor_int                                          |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_divide_tensor_scalar_int                                   |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_div_scalar_tensor_int                                      |      1 |       0 |        1 |
| tests/test_philox_normal_.py                            | test_philox_normal_                                                   |      1 |       0 |        1 |
| tests/test_philox_normal_.py                            | test_philox_normal_default_params                                     |      1 |       0 |        1 |
| tests/test_philox_normal_.py                            | test_philox_normal_mean_std                                           |      1 |       0 |        1 |
| tests/test_philox_normal_.py                            | test_philox_normal_inplace_semantics                                  |      1 |       0 |        1 |
| tests/test_philox_normal_.py                            | test_philox_normal_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_philox_normal_.py                            | test_philox_normal_empty                                              |      1 |       0 |        1 |
| tests/test_philox_normal_.py                            | test_philox_normal_batched_key                                        |      1 |       0 |        1 |
| tests/test_philox_normal_.py                            | test_philox_normal_stream_continuity                                  |      1 |       0 |        1 |
| tests/test_philox_normal_.py                            | test_philox_normal_large_offset                                       |      1 |       0 |        1 |
| tests/test_philox_normal_.py                            | test_philox_normal_statistics                                         |      1 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve                                                         |      1 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_batch                                                   |      1 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_broadcast                                               |      1 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_out                                                     |      1 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_out_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_dtype_mismatch                                          |      1 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_pivots_dtype                                            |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                 | test_bitwise_xor_scalar_tensor                                        |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                 | test_bitwise_xor_scalar_tensor_extremes                               |      1 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                 | test_bitwise_xor_scalar_tensor_bounds                                 |      1 |       0 |        1 |
| tests/test_empty.py                                     | test_empty_permuted                                                   |      1 |       0 |        1 |
| tests/test_empty.py                                     | test_empty                                                            |      1 |       0 |        1 |
| tests/test_empty.py                                     | test_empty_default_dtype                                              |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_complex                                  |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy                                          |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_scalar                                   |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_non_contiguous                           |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_same_dim_does_not_alias                  |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_transpose_copy_invalid_dims                                      |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_float8                                   |      1 |       0 |        1 |
| tests/test_slow_conv_transpose2d.py                     | test_slow_conv_transpose2d                                            |      1 |       0 |        1 |
| tests/test_slow_conv_transpose2d.py                     | test_slow_conv_transpose2d_out_variant                                |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put                                                              |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_dtypes                                                       |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_accumulate_duplicates                                        |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_negative_index                                               |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_index_bounds                                                 |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_index_out_of_range                                           |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_non_contiguous                                               |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_non_contiguous_high_rank                                     |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_storage_offset                                               |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_non_contiguous_index_and_source                              |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_empty_index                                                  |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_zero_sized_self                                              |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_does_not_mutate_self                                         |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_device_mismatch                                              |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_invalid_dtypes                                               |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_index_source_diff_shapes                                     |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_out                                                          |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_out_non_contiguous_out                                       |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_out_invalid                                                  |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_out_error_leaves_out_untouched                               |      1 |       0 |        1 |
| tests/test_put.py                                       | test_put_complex32_rejected                                           |      1 |       0 |        1 |
| tests/test_lu_with_info.py                              | test_lu_with_info                                                     |      1 |       0 |        1 |
| tests/test_lu_with_info.py                              | test_lu_with_info_singular                                            |      1 |       0 |        1 |
| tests/test_lu_with_info.py                              | test_lu_with_info_singular_positions                                  |      1 |       0 |        1 |
| tests/test_lu_with_info.py                              | test_lu_with_info_empty                                               |      1 |       0 |        1 |
| tests/test_lu_with_info.py                              | test_lu_with_info_info_shape                                          |      1 |       0 |        1 |
| tests/test_lu_with_info.py                              | test_lu_info_ignores_nonfinite_pivots                                 |      1 |       0 |        1 |
| tests/test_lu_with_info.py                              | test_lu_info_reports_nan_only_as_nonzero_when_zero_absent             |      1 |       0 |        1 |
| tests/test_lu_with_info.py                              | test_lu_with_info_empty_batch_dimensions                              |      1 |       0 |        1 |
| tests/test_lu_with_info.py                              | test_lu_with_info_exact_zero_pivot_position                           |      1 |       0 |        1 |
| tests/test_log2.py                                      | test_log2                                                             |      1 |       0 |        1 |
| tests/test_log2.py                                      | test_log2_complex                                                     |      1 |       0 |        1 |
| tests/test_log2.py                                      | test_log2__complex                                                    |      1 |       0 |        1 |
| tests/test_log2.py                                      | test_log2_forward_requires_grad                                       |      1 |       0 |        1 |
| tests/test_log2.py                                      | test_log2_backward                                                    |      1 |       0 |        1 |
| tests/test_log2.py                                      | test_log2_backward_special_values                                     |      1 |       0 |        1 |
| tests/test_log2.py                                      | test_log2_backward_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_log2.py                                      | test_log2_backward_permuted_3d                                        |      1 |       0 |        1 |
| tests/test_log2.py                                      | test_log2_                                                            |      1 |       0 |        1 |
| tests/test_backend_heuristics.py                        | test_non_nvidia_heuristic_import_failure_does_not_fallback            |      1 |       0 |        1 |
| tests/test_backend_heuristics.py                        | test_mthreads_softmax_non_inner_uses_mthreads_heuristic               |      1 |       0 |        1 |
| tests/test_glu_jvp.py                                   | test_glu_jvp                                                          |      1 |       0 |        1 |
| tests/test_glu_jvp.py                                   | test_glu_jvp_non_contiguous                                           |      1 |       0 |        1 |
| tests/test_copysign_.py                                 | test_copysign_                                                        |      1 |       0 |        1 |
| tests/test_cross_entropy_loss.py                        | test_cross_entropy_loss_indices                                       |      1 |       0 |        1 |
| tests/test_cross_entropy_loss.py                        | test_cross_entropy_loss_probabilities                                 |      1 |       0 |        1 |
| tests/test_can_cast.py                                  | test_can_cast_category_boundaries                                     |      1 |       0 |        1 |
| tests/test_can_cast.py                                  | test_can_cast_full_dtype_grid                                         |      1 |       0 |        1 |
| tests/test_can_cast.py                                  | test_can_cast_registered_on_composite_key                             |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_accuracy_poisson_nll_loss                                        |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_accuracy_poisson_nll_loss_broadcast_noncontiguous                |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_accuracy_poisson_nll_loss_empty                                  |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_accuracy_poisson_nll_loss_boundary                               |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_mixed_dtype_promotion                           |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_mixed_dtype_exceptions                          |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_bool_input_nonlog_rejected                      |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_complex                                         |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_complex_target_full_rejected                    |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_invalid_broadcast                               |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_special_eps                                     |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_reduction_boundary                              |      1 |       0 |        1 |
| tests/test_elu_backward_out.py                          | test_elu_backward_out                                                 |      1 |       0 |        1 |
| tests/test_elu_backward_out.py                          | test_elu_backward_out_noncontiguous                                   |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                  | test_grid_sampler_2d_backward                                         |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                  | test_accuracy_grid_sampler_2d_backward_grad_input_only                |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                  | test_accuracy_grid_sampler_2d_backward_grad_grid_only                 |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                  | test_grid_sampler_2d_backward_out_of_range_grid                       |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                  | test_grid_sampler_2d_backward_bicubic_raises                          |      1 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                  | test_grid_sampler_2d_backward_reflection_boundaries                   |      1 |       0 |        1 |
| TOTAL                                                   |                                                                       |    458 |      31 |      489 |
|                       filepath                       |                                  function                                   | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------- | --------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/test_lcm_.py                                   | test_lcm_                                                                   |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                    | test_exp                                                                    |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                    | test_exp_                                                                   |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                    | test_exp_out                                                                |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_nested_metadata_matches_even_when_shape_key_is_a_descriptor            |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_tensor_identity_mismatch_does_not_use_first_shape_shortcut             |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_scalar_type_and_value_mismatches_fall_back                             |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_ambiguity_does_not_select_first_record                                 |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_named_inputs_require_binding_and_compare_scalars                       |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_legacy_shape_and_microsecond_units_and_private_operator_names          |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_invalid_latency_is_a_miss                                              |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_invalid_file_warns_and_disables_comparison                             |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_missing_file_warns_and_valid_metadata_is_preserved                     |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_scaling_selects_chip_and_resource_and_prefers_measured                 |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_invalid_scaling_falls_back_to_raw_ratio                                |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_external_ratio_preserves_native_measurements_and_records_provenance    |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_skip_native_can_use_external_data_and_a_miss_keeps_na                  |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_real_summary_prefers_external_per_case_and_preserves_fallback          |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_malformed_metadata_does_not_fall_through_to_legacy_shape               |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_malformed_resource_and_oversized_latency_do_not_break_benchmarks       |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_factory_device_matches_selected_backend_without_weakening_other_inputs |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_thead_runtime_vendor_uses_ops_baseline_t_head_scaling                  |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_h200_does_not_use_h20_scaling                                          |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_device_normalization_requires_the_selected_target                      |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_factory_normalization_still_checks_all_other_parameters                |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_named_device_metadata_uses_the_same_target_rule                        |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_overlapping_models_select_the_exact_chip_and_preserve_suffixes         |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_vendor_alias_is_explicit_and_does_not_match_other_vendors              |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_malformed_kwargs_metadata_falls_back_without_crashing                  |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_legacy_shape_cannot_establish_multi_input_or_parameter_abi             |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_legacy_sglang_packed_silu_and_mul_does_not_match_two_tensor_gems_abi   |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_incomplete_named_metadata_cannot_choose_a_semantic_baseline            |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_complete_named_metadata_still_matches_and_checks_all_parameters        |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp_backward.py                    | test_matrix_exp_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_resize_output.py                          | test_resize_output                                                          |      1 |      0 |       0 |        1 |
| tests/test_trace.py                                  | test_trace                                                                  |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor                                      |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_float_zero_points                    |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_noncontiguous                        |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_empty                                |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_float_input                          |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_unsupported_dtype                    |      1 |      0 |       0 |        1 |
| tests/test_addmm_.py                                 | test_addmm_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_erfinv.py                         | test_special_erfinv                                                         |      1 |      0 |       0 |        1 |
| tests/test_special_erfinv.py                         | test_special_erfinv_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_special_erfinv.py                         | test_special_erfinv_                                                        |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm.py                             | test_grouped_mm                                                             |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_3d                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_2d                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_sum_s                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_cache_invalidation                           |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_ragged_idx                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_backward_3d                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_backward_zero_length                         |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_backward_ragged_idx                          |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_backward_needs_input_grad                    |      1 |      0 |       0 |        1 |
| tests/test_dreglu.py                                 | test_dreglu                                                                 |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                         | test_make_dual_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                         | test_make_dual_copy_int                                                     |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                         | test_make_dual_copy_complex                                                 |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                         | test_make_dual_copy_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                         | test_make_dual_copy_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                         | test_make_dual_copy_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_mixed_dtypes_linear.py                    | test_mixed_dtypes_linear                                                    |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_legit_functional.py     | test_native_batch_norm_legit_functional                                     |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d                                                   |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_channels_last                                     |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_4d_output_is_channels_last                        |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_matches_native_cuda                               |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_3d_output_stays_contiguous                        |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_zero_batch                                        |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_extreme_values                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_padding_sentinel                                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_default_stride                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_runs_triton_kernel                                |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out                                               |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_resizes                                       |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_preserves_offset_and_strides                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_channels_last_out                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_aliasing_input                                |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_mismatched_qparams                            |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_rejects_per_channel_out                       |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_rejects_mismatched_out                        |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_invalid_params                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_invalid_shapes                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_rejects_per_channel_input                         |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py              | test_batch_norm_backward_elemt                                              |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                  | test_istft_roundtrip                                                        |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                  | test_istft_1d_signal                                                        |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                  | test_istft_variants                                                         |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                  | test_istft_center_false                                                     |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                  | test_istft_errors                                                           |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d.py                     | test_upsample_bicubic2d                                                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_grad_input                                 |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_layout                                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_impulse                                    |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_resize                                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_invalid                                    |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_out_error                                  |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_deterministic                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_nonfinite_cpu_reference                    |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_fp64_opmath                                |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_extreme_positive_scale                     |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                            | test_log_normal_                                                            |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                  | test_hspmm_accuracy                                                         |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                  | test_hspmm_non_contiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                  | test_hspmm_uncoalesced_input                                                |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd                                                                    |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_out                                                                |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_special_values                                                     |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_empty                                                              |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_noncontiguous_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                        | test_feature_dropout                                                        |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                        | test_feature_dropout_no_train                                               |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                        | test_feature_dropout_p_zero                                                 |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                        | test_feature_dropout_p_one                                                  |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                        | test_feature_dropout_inplace                                                |      1 |      0 |       0 |        1 |
| tests/test_special_erfcx.py                          | test_special_erfcx                                                          |      1 |      0 |       0 |        1 |
| tests/test_add_relu_.py                              | test_add_relu__tensor                                                       |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform_                                                               |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform                                                                |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform_rejects_inverted_interval                                      |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform_upper_bound_zero                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                    | test_bitwise_left_shift_                                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                    | test_bitwise_left_shift__shapes                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                    | test_bitwise_left_shift__ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                    | test_bitwise_left_shift__counts                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                    | test_bitwise_left_shift__broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                    | test_bitwise_left_shift__bools                                              |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss                                                    |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_p1_eps                                             |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_extremal_p                                         |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_empty_feature_dim                                  |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py                    | test_triplet_margin_loss_broadcast_and_promotion                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py               | test_cudnn_rnn_flatten_weight                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py               | test_cudnn_rnn_flatten_weight_flatten_parameters                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py               | test_cudnn_rnn_flatten_weight_out                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py               | test_cudnn_rnn_flatten_weight_other_dtypes                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py               | test_cudnn_rnn_flatten_weight_errors                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py               | test_cudnn_rnn_flatten_weight_dispatch                                      |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py             | test_special_modified_bessel_i0                                             |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py             | test_special_modified_bessel_i0_out                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                | test_nested_to_padded_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                | test_nested_to_padded_tensor_padding                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                | test_nested_to_padded_tensor_dispatch                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                | test_nested_to_padded_tensor_output_size                                    |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | test_linspace                                                               |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_dtype_and_endpoints                           |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_cpu_allocation_options                        |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_default_and_meta_device                       |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_invalid_zero_endpoints                        |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_existing_step_rejection                       |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_no_fill_launch_and_fresh_output               |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_meta_endpoints                                |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_meta_endpoint_rank_validation                 |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_meta_allocation_options                       |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_meta_sparse_layout_rejected                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax                                                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_int_conversion                                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_int_default_dtype                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_special_values                                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_int_special_values                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_backward                                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_empty_input                                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_uncoalesced_input                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_out                                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_rejects_invalid_dim                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_rejects_scalar_input                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_rejects_unsupported_dtype                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_rejects_invalid_dtype_param                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_rejects_half_to_float                              |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test__sparse_log_softmax_rejects_dense_input                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                    | test_sparse_log_softmax_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_empty                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_round_trip                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_row_swap_pivoting                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_batch_independence                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_binds_single_argument                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_invalid_shape                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_rejects_low_precision                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_singular_does_not_hang_or_crash                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_rejects_complex                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_fp64_preserved                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_autograd_input_is_detached                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                        | test__index_put_impl__acc_false                                             |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                        | test__index_put_impl__acc_true                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                        | test__index_put_impl__unsafe_param                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                        | test__index_put_impl__error_all_none                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                     | test_bitwise_xor_tensor                                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                     | test_bitwise_xor_tensor_extremes                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                     | test_bitwise_xor_tensor_                                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                     | test_bitwise_xor_tensor__extremes                                           |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                          | test_cosh_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                          | test_cosh_backward_expanded_grad                                            |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                          | test_cosh_backward_noncontiguous_input                                      |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                          | test_cosh_backward_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w                                 |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w_n_out_of_range                  |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                   | test_silu                                                                   |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                   | test_silu_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                   | test_silu_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                   | test_mish                                                                   |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                   | test_mish_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                   | test_mish_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve                                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_larger_shapes                                           |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_rhs_boundaries                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_upper                                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_transpose_contiguous_factor                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_blocked_single_rhs                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_small_gather_single_rhs                                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_fp64_blocked                                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_fp32_blocked_upper                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_fp32_blocked_lower                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_batch                                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_broadcast_batch                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_noncontiguous_inputs                                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_scaled_inputs                                           |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_conditioned_matrix                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_accuracy                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_direct                                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_complex                                                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_complex_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_complex_broadcast                                       |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_complex_small_gather_conditioned                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_complex_blocked                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_complex_blocked_conditioned                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_complex_lazy_conjugate_upper                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_complex_lazy_conjugate_with_all_gems                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_out_resizes_for_broadcast_result                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_out_noncontiguous_and_alias                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_out_safe_dtype_cast                                     |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_out_rejects_incompatible_dtype                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_out_rejects_different_device                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_empty_input                                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_invalid_inputs                                          |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                   | test_fix_                                                                   |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args                                        |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_invalid_indices                        |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_invalid_metadata                       |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_dispatch                               |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_zero_compressed_axis                   |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_zero_axis_metadata                     |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_zero_axis_invalid_indices              |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_empty_plain_stride                     |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_zero_batch_compressed_stride           |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_large_batch                            |      1 |      0 |       0 |        1 |
| tests/test_gelu_and_mul.py                           | test_gelu_and_mul                                                           |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                | test_arctanh                                                                |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                | test_arctanh_                                                               |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                | test_arctanh_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                  | test_msort_preserves_nan_payloads                                           |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                  | test_msort_out_alias_across_sort_paths                                      |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                  | test_msort                                                                  |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                  | test_msort_noncontiguous_empty_scalar_and_special_values                    |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                  | test_msort_rejects_complex                                                  |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                  | test_msort_out                                                              |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                  | test_msort_out_resize_noncontiguous_alias_and_dtype_error                   |      1 |      0 |       0 |        1 |
| tests/test_range.py                                  | test_range                                                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe                                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe_skips_index_validation                        |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py      | test_batch_norm_with_update_functional                                      |      0 |      1 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py      | test_batch_norm_with_update_functional_no_running_stats                     |      0 |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_iluvatar_fp64_rejected                     |      0 |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_bfloat16_scalar_rounding                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py               | test_cudnn_rnn_flatten_weight_non_current_device                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_report_conversion_requires_platform_identity                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_environment_snapshot_records_model_resolution_controls                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_operator_yaml_compiles_shape_dispatch_and_benchmark_contract           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_mul_operator_yaml_compiles_broadcast_and_scalar_variants               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_mul_shape_loader_aligns_optional_rhs_before_count                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_mul_executor_uses_variant_specific_tensor_and_scalar_arguments         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_mul_keeps_legacy_contract_dispatch                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_route_platform_matches_default_manifest_catalog                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_mm_executor_resolves_route_before_tuner_lookup                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_mm_executor_keeps_non_adapted_route_out_of_model_binding               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_worker_routes_actual_tensors_once_before_binding                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_hopper_atomic_splitk_is_a_model_route                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_operator_yaml_rejects_device_placement_policy                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_operator_yaml_rejects_arbitrary_invocation                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_shared_safe_references_cover_fields_shapes_and_invoke_args             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_shared_safe_references_reject_forward_dependencies_and_calls           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_operator_yaml_rejects_unknown_identity_namespace                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_public_operator_resolution_reports_missing_callable                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_load_new_shape_spec_with_optional_count                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_load_legacy_shape_desc_without_count                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_shape_validation_is_strict                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_variant_resolution_follows_public_mm_priority                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_mm_variant_filter_is_deferred_until_tensor_routing                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_mm_parent_percentage_limit_applies_to_raw_recipes                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_percentage_shape_limit_rejects_zero_resolved_shapes                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_max_shapes_parser_accepts_counts_and_percentages                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_max_shapes_parser_rejects_invalid_limits                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_count_sort_requires_count                                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_random_sort_is_reproducible                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_cli_defaults_and_sort_parser                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_intermediate_cleanup_is_strictly_scoped_to_run_directory               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_merge_sqlite_shards_preserves_existing_rows                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_write_outputs_keeps_structured_jsonl_and_flat_csv                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_worker_success_and_failure_rows_use_platform_key                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_generic_scheduler_prepares_cases_from_operator_yaml                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_public_batch_api_returns_input_order_and_fail_fast_state               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_public_batch_api_rejects_unknown_or_misaligned_input_dtypes            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                       | test_sqlite_url_classification                                              |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_silu_edge_cases                                                        |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_silu_forward_backward_edge                                             |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_forward_contract                                            |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_grid_balance_shapes                                         |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_empty                                                       |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_special_values                                              |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_noncontiguous_uses_common_fallback                          |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_public_path_record                                          |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_inplace_keeps_alias                                         |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_direct_backward_stays_common                                |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_registrar_scope                                             |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_supported_contiguous_uses_single_route                      |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_large_noncontiguous_uses_generic_fallback                   |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_ascend_batched_small_lower_single_rhs                   |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                         | test_cholesky_solve_ascend_blocked_single_rhs_conditioned                   |      0 |      0 |       1 |        1 |
| TOTAL                                                |                                                                             |    266 |      1 |      57 |      324 |
