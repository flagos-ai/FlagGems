|                             filepath                             |                                function                                 | passed | skipped | SUBTOTAL |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/ppu/test_gemm_row_mask_hint.py                             | tests/ppu/test_gemm_row_mask_hint.py                                    |      0 |       1 |        1 |
| tests/test_addbmm.py                                             | test_addbmm_backward_fused_kernel_count                                 |      0 |       1 |        1 |
| tests/test_bmm.py                                                | test_bmm_w8a8_fp8                                                       |      0 |       1 |        1 |
| tests/test_bmm.py                                                | test_bmm_w8a8_fp8_channel_graph                                         |      0 |       1 |        1 |
| tests/test_bmm.py                                                | test_bmm_w8a8_fp8_channel_layouts                                       |      0 |       1 |        1 |
| tests/test_bmm.py                                                | test_bmm_w8a8_fp8_large_stride                                          |      0 |       1 |        1 |
| tests/test_bmm.py                                                | test_bmm_w8a8_fp8_dispatch_graph                                        |      0 |       1 |        1 |
| tests/test_bmm.py                                                | test_bmm_w8a8_fp8_empty_channel                                         |      0 |       1 |        1 |
| tests/test_bmm.py                                                | test_mthreads_bmm_large_batch_routes_to_flattened_fma                   |      0 |       1 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half_complex_layout                                           |      0 |       1 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half_complex_noncontiguous_grad                               |      0 |       1 |        1 |
| tests/test_clone.py                                              | test_clone_preserve_format_layout                                       |      0 |       1 |        1 |
| tests/test_clone.py                                              | test_clone_under_torch_compile                                          |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_broadcast                                         |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward                                                   |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_matches_parts                                     |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_reduces_parts                                     |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_noncontiguous_grad                                |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_permuted_3d                                       |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_empty                                             |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_no_shared_storage                                 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_conjugated_grad                                   |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_rejects_invalid_broadcast                         |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_accuracy_conv_transpose2d_supported                                |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_accuracy_conv_transpose2d_extended_parameters                      |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_invalid_groups_raise                              |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_invalid_arguments_raise                           |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_unsupported_dtype_raise                           |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_unbatched_3d_matches_pytorch                      |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_noncontiguous_tensors_match_pytorch               |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_singleton_nonunit_stride                                      |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_float8_e8m0fnu                                        |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_float8_e8m0fnu_to_float32                             |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_functional_float8                                             |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator                                        |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_identity                               |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out                                    |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_non_contiguous                         |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_fp64_precision                         |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out_resizes                            |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out_non_contiguous                     |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out_rejects                            |      0 |       1 |        1 |
| tests/test_dstack.py                                             | test_dstack_mixed_real_complex                                          |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_hygon_alignment                                      |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_large_float64                                        |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_mthreads_launch                                      |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_iluvatar_max                                         |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_iluvatar_masked_indices                              |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_native_dropout                            |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_cudnn_attention_backward_dense_empty_cumseq     |      0 |       1 |        1 |
| tests/test_hygon_remainder_signed_divisors.py                    | test_hygon_remainder_signed_divisors                                    |      0 |       1 |        1 |
| tests/test_isposinf.py                                           | test_isposinf_fp8                                                       |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm_mthreads_outlier_mean                            |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_mthreads_vendor_dispatch                       |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_statistics_dtype_matches_aten                           |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_contract                                                 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_strides                                                  |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_special_values                                           |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_real_shape                                               |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_errors                                                   |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_exact_segments                                           |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_core_shapes                                              |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_large_normalized_extents                                 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_saved_statistics_backward                               |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm_fp32_statistics                                  |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_nvidia_paths                                            |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_fp32_affine_noncontiguous                               |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_empty_rows                                              |      0 |       1 |        1 |
| tests/test_linalg_lu_factor.py                                   | test_linalg_lu_factor_zero_pivot_no_pivot_dense                         |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_float64_preserves_small_singular_value |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_float64_tolerance_precision            |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_official_dtype_contract                |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_tolerance_precision                    |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_fp64_critical_spectrum                 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_ignores_strict_upper   |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_deflated               |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_extreme_scales         |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_critical_spectrum      |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_batched                |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_repeatable             |      0 |       1 |        1 |
| tests/test_mH.py                                                 | test_mH_complex                                                         |      0 |       1 |        1 |
| tests/test_mH.py                                                 | test_mH_0d_warns_and_conjugates                                         |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_rejects_mismatched_k_before_launch                   |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_valid_dimensions_match_reference                     |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_matches_fp64_and_keeps_default_configs               |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_public_linear_registered_aten_path                                 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_tuned_linear_capture_and_two_replays                               |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_parameter_metadata_and_values_preserved                            |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_public_selection_exclusion_branches                                |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_selection_metadata_rejections                                      |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_tuned_numerical_boundaries                                         |      0 |       1 |        1 |
| tests/test_metax_linear.py                                       | test_tuned_nonfinite_inputs                                             |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8                                                        |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_repeated_outputs                              |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_prequantized                                  |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_large_k_scales                                |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_skinny_epilogue                               |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_dense_reuse                                   |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_graph_updates                                          |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_scalar_graph_updates                          |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_empty                                                  |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_output_dtype                                           |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_independent_and_invalid_out                            |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_broadcast                                     |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_invalid_inputs_and_scales                              |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_scalar_shapes                                          |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_scaled_mm_interface                           |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_default_dtype                                 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_invalid_epilogue                              |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_mthreads_strided_epilogue                              |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_hopper_external_scales                                 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_hopper_torch_interface                                 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                        | test_mm_w8a8_fp8_hopper_torch_rowwise                                   |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_fp8                                                            |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_mthreads_fp8_overflow                                          |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_fp8_                                                           |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_contiguous_alias_expanded                                      |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_complex_complex                                                |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_complex_float_tensor                                           |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_complex_int_tensor                                             |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_complex_int_scalar                                             |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_hopper_broadcast_survives_monkeypatched_next_power_of_2        |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_metax_fp8_broadcast_signed_zero                                |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_metax_fp8_scalar_signed_zero                                   |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_metax_e5m2_overflow_rounding                                   |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_outer_broadcast_survives_int_only_next_power_of_2              |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_basic                                                 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_broadcast                                             |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_noncontiguous_and_selective                           |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_mixed_dtype                                           |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_complex                                               |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_registered_dispatch                                   |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_backward_fused_kernel_count                                    |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_small_numel_wide_storage_span                                  |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_wide_nd_stride_after_narrow_layout                             |      0 |       1 |        1 |
| tests/test_nll_loss_backward.py                                  | test_nondefault_stream                                                  |      0 |       1 |        1 |
| tests/test_numpy_T.py                                            | test_numpy_T_lazy_conj_bit_forwarded                                    |      0 |       1 |        1 |
| tests/test_roll.py                                               | test_roll_backward_single_kernel                                        |      0 |       1 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py                    | test_sparse_compressed_tensor_unsafe_dtype                              |      0 |       1 |        1 |
| tests/core/test_benchmark_case_contract.py                       | test_case_list_contract_excludes_private_materialization_state          |      1 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py                       | test_shapes_and_parameters_roundtrip                                    |      1 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py                       | test_metadata_does_not_silently_stringify_non_json_objects              |      1 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py                       | test_plan_defaults_are_not_shared                                       |      1 |       0 |        1 |
| tests/core/test_reference_geometry.py                            | test_reference_keeps_view_geometry_and_values                           |      1 |       0 |        1 |
| tests/core/test_reference_geometry.py                            | test_reference_keeps_lazy_conjugation                                   |      1 |       0 |        1 |
| tests/core/test_reference_geometry.py                            | test_host_input_reference_is_independent_in_both_modes                  |      1 |       0 |        1 |
| tests/core/test_reference_geometry.py                            | test_reference_accepts_zero_byte_storage                                |      1 |       0 |        1 |
| tests/core/test_reference_geometry.py                            | test_reference_preserves_grad_requirement_without_input_history         |      1 |       0 |        1 |
| tests/core/test_reference_geometry.py                            | test_reference_retains_existing_upcast_value_policy                     |      1 |       0 |        1 |
| tests/core/test_reference_geometry.py                            | test_reference_none_remains_none                                        |      1 |       0 |        1 |
| tests/core/test_reference_geometry.py                            | test_reference_preserves_cpu_sparse_fallback                            |      1 |       0 |        1 |
| tests/flagtune/test_inference_candidate_domain.py                | test_run_proposer_filters_runtime_configs_outside_model_domain          |      1 |       0 |        1 |
| tests/test__linalg_slogdet.py                                    | test__linalg_slogdet                                                    |      1 |       0 |        1 |
| tests/test__sobol_engine_scramble_.py                            | test_sobol_engine_scramble_                                             |      1 |       0 |        1 |
| tests/test_acos_.py                                              | test_acos_                                                              |      1 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                                | test_adaptive_max_pool2d                                                |      1 |       0 |        1 |
| tests/test_adaptive_max_pool2d.py                                | test_adaptive_max_pool2d_nan_and_tie_indices                            |      1 |       0 |        1 |
| tests/test_addbmm.py                                             | test_accuracy_addbmm                                                    |      1 |       0 |        1 |
| tests/test_addbmm.py                                             | test_addbmm_backward                                                    |      1 |       0 |        1 |
| tests/test_addbmm.py                                             | test_addbmm_backward_registered_dispatch                                |      1 |       0 |        1 |
| tests/test_addbmm.py                                             | test_addbmm_backward_single_input                                       |      1 |       0 |        1 |
| tests/test_addbmm.py                                             | test_addbmm_backward_noncontiguous                                      |      1 |       0 |        1 |
| tests/test_addmv_.py                                             | test_addmv_                                                             |      1 |       0 |        1 |
| tests/test_allclose.py                                           | test_allclose                                                           |      1 |       0 |        1 |
| tests/test_any.py                                                | test_any                                                                |      1 |       0 |        1 |
| tests/test_any.py                                                | test_any_dims                                                           |      1 |       0 |        1 |
| tests/test_any.py                                                | test_any_dim                                                            |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2                                                            |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2_                                                           |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2__integer_rejects                                           |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2_special_values                                             |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2_broadcast                                                  |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2_range                                                      |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2_integer                                                    |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2_all_integer                                                |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2_boundary_values                                            |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2_noncontiguous                                              |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2_zero_size                                                  |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2__range                                                     |      1 |       0 |        1 |
| tests/test_arctan2.py                                            | test_arctan2__noncontiguous                                             |      1 |       0 |        1 |
| tests/test_asinh.py                                              | test_asinh                                                              |      1 |       0 |        1 |
| tests/test_asinh.py                                              | test_asinh_various_sizes                                                |      1 |       0 |        1 |
| tests/test_asinh.py                                              | test_asinh_edge_cases                                                   |      1 |       0 |        1 |
| tests/test_asinh.py                                              | test_asinh_empty_tensor                                                 |      1 |       0 |        1 |
| tests/test_asinh.py                                              | test_accuracy_asinh_out                                                 |      1 |       0 |        1 |
| tests/test_asinh.py                                              | test_asinh_                                                             |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                         | test_accuracy_atleast_2d_complex                                        |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                         | test_accuracy_atleast_2d_zero_dim                                       |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                         | test_accuracy_atleast_2d_one_dim                                        |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                         | test_accuracy_atleast_2d_two_dim_identity                               |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                         | test_accuracy_atleast_2d_high_rank_identity                             |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                         | test_accuracy_atleast_2d_non_contiguous                                 |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                         | test_accuracy_atleast_2d_alias_semantics                                |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                         | test_accuracy_atleast_2d_dtype_neutrality                               |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                         | test_accuracy_atleast_2d_zero_sized                                     |      1 |       0 |        1 |
| tests/test_atleast_2d.py                                         | test_accuracy_atleast_2d_dispatch_stability                             |      1 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py                          | test_batch_norm_backward_elemt                                          |      1 |       0 |        1 |
| tests/test_bernoulli.py                                          | test_bernoulli_                                                         |      1 |       0 |        1 |
| tests/test_bernoulli.py                                          | test_bernoulli_various_p                                                |      1 |       0 |        1 |
| tests/test_bernoulli.py                                          | test_bernoulli                                                          |      1 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                                 | test_bitwise_and_scalar                                                 |      1 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                                 | test_bitwise_and_scalar_                                                |      1 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                                  | test_bitwise_or_tensor                                                  |      1 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                                  | test_bitwise_or_tensor_                                                 |      1 |       0 |        1 |
| tests/test_bmm.py                                                | test_bmm                                                                |      1 |       0 |        1 |
| tests/test_bmm.py                                                | test_bmm_out                                                            |      1 |       0 |        1 |
| tests/test_bmm.py                                                | test_bmm_empty_dimensions                                               |      1 |       0 |        1 |
| tests/test_bmm.py                                                | test_bmm_out_empty_dimensions                                           |      1 |       0 |        1 |
| tests/test_bmm.py                                                | test_bmm_empty_dimensions_reject_mismatch                               |      1 |       0 |        1 |
| tests/test_bmm.py                                                | test_bmm_empty_inner_dimension                                          |      1 |       0 |        1 |
| tests/test_bmm.py                                                | test_bmm_out_preserves_selected_storage                                 |      1 |       0 |        1 |
| tests/test_bmm.py                                                | test_bmm_rejects_out_of_incompatible_dtype                              |      1 |       0 |        1 |
| tests/test_bmm.py                                                | test_bmm_launch_grid_above_z_limit                                      |      1 |       0 |        1 |
| tests/test_bmm.py                                                | test_bmm_preserves_backend_keyword_arguments                            |      1 |       0 |        1 |
| tests/test_bmm.py                                                | test_bmm_empty_expanded_output                                          |      1 |       0 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half                                                          |      1 |       0 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half_strided                                                  |      1 |       0 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half_special_values                                           |      1 |       0 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half_autograd                                                 |      1 |       0 |        1 |
| tests/test_celu.py                                               | test_celu                                                               |      1 |       0 |        1 |
| tests/test_celu.py                                               | test_celu_                                                              |      1 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                              | test_cholesky_solve_helper                                              |      1 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                              | test_cholesky_solve_helper_layouts                                      |      1 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                              | test_cholesky_solve_helper_batch_strides                                |      1 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                              | test_cholesky_solve_helper_empty                                        |      1 |       0 |        1 |
| tests/test_clone.py                                              | test_clone                                                              |      1 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_non_contiguous_values                                        |      1 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_autograd                                                     |      1 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_autograd_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_ascend_large_shapes                                          |      1 |       0 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_rejects_real_grad                                 |      1 |       0 |        1 |
| tests/test_conv1d.py                                             | test_conv1d                                                             |      1 |       0 |        1 |
| tests/test_conv1d.py                                             | test_conv1d_padding                                                     |      1 |       0 |        1 |
| tests/test_conv1d.py                                             | test_conv1d_dilation                                                    |      1 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_rejects_triplet_hyperparameters                   |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_same_dtype                                            |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_broadcast                                             |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_dtype_fallback                                        |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_mixed_dtype_triton                                    |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_same_dtype                                         |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_broadcast                                          |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_contiguous_boundaries_exact                                   |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_empty_exact                                                   |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_noncontiguous_source_exact                                    |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_noncontiguous_destination_exact                               |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_dtype_conversion_matches_cpu                                  |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_broadcast_sources_exact                                       |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_unaligned_storage_offset_exact                                |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_preserves_special_values_exact                                |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_across_devices_exact                                          |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_across_devices_is_refused_when_re_entered                     |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_identical_alias_is_a_no_op                                    |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_shapes_exact                                       |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_strided_template_exact                             |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_cross_dtype_exact                                  |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_splits_when_wider_than_pointwise_can_index                    |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_flat_grid_never_exceeds_core_dim                                   |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_capped_grid_covers_every_tile                                 |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_flat_kernel_offset_widths_agree                                    |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_real_large_input_exact                                        |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_lazy_bits                                       |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_overlap                                         |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_lazy_same_storage                               |      1 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_component_capped_offsets                        |      1 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                              | test_cosine_embedding_loss                                              |      1 |       0 |        1 |
| tests/test_cummin.py                                             | test_cummin                                                             |      1 |       0 |        1 |
| tests/test_cummin.py                                             | test_cummin_with_nan                                                    |      1 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_strided                                                  |      1 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_sparse_coo                                               |      1 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_sparse_compressed                                        |      1 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_matches_reference_table                                  |      1 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_disjoint_from_native_neighbors                           |      1 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward                                          |      1 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_autograd                                 |      1 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_misaligned_storage_offset                |      1 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_identical_dims_raise                     |      1 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_empty_diagonal                           |      1 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_use_gems_entry                           |      1 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy_dim_arange                                                |      1 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy_dim_arange_multi_dim                                      |      1 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy_dim_arange_empty                                          |      1 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy__dim_arange_error_behavior                                |      1 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack                                                             |      1 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_int_bool                                                    |      1 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_zero_sized                                                  |      1 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_element_order                                               |      1 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_nan_inf                                                     |      1 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_mixed_dtype_promotion                                       |      1 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_mismatched_shapes                                   |      1 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_empty_list                                          |      1 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_non_tensor                                          |      1 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_backward                                                    |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag                                                      |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_forward_only                                         |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_single_bag                                           |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_single_index                                         |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_strided_weighted                                     |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_mixed_indices_negative_padding                       |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_native_abi                                           |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_ascend_short_bags                                    |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_nonfinite_and_ties                                   |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_empty_table                                          |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_values                                       |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_after_warmup                                 |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_metadata                                     |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_default                                              |      1 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_default_empty                                        |      1 |       0 |        1 |
| tests/test_enable_api.py                                         | test_enable                                                             |      1 |       0 |        1 |
| tests/test_enable_api.py                                         | test_enable_with_exclude                                                |      1 |       0 |        1 |
| tests/test_enable_api.py                                         | test_only_enable                                                        |      1 |       0 |        1 |
| tests/test_enable_api.py                                         | test_only_enable_with_yaml                                              |      1 |       0 |        1 |
| tests/test_enable_api.py                                         | test_only_enable_default                                                |      1 |       0 |        1 |
| tests/test_exp2.py                                               | test_special_exp2                                                       |      1 |       0 |        1 |
| tests/test_exp2.py                                               | test_exp2                                                               |      1 |       0 |        1 |
| tests/test_exp2.py                                               | test_exp2_                                                              |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py | test_fake_quantize_learnable_per_tensor_affine_backward                 |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py | test_fake_quantize_learnable_per_tensor_affine_backward_clamped         |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout_                                             |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__identity                                    |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__p_one_special_values                        |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__empty_returns_input                         |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__noncontiguous                               |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__invalid_probability                         |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__requires_two_dimensions                     |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward                                           |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_dim_sweep                                 |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_cpu_oracle                                |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_saved_state_arithmetic_range              |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_empty_gems_cpu_oracle                     |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_cudnn_attention_backward                        |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_efficient_attention_backward                                       |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_efficient_attention_backward                    |      1 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_flash_attention_backward                        |      1 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin                                                               |      1 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_out                                                           |      1 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_backward                                                      |      1 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_backward_nan_tie_and_strided                                  |      1 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_backward_single_input_and_dispatch                            |      1 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_nan_forward                                                   |      1 |       0 |        1 |
| tests/test_fractional_max_pool3d.py                              | test_accuracy_fractional_max_pool3d                                     |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__basic                                               |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__options                                             |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__grad_scale                                          |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__found_inf                                           |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__empty                                               |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__mixed_empty_and_nonempty                            |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__mismatched_list_lengths                             |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__mismatched_tensor_properties                        |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__later_entry_bad_dtype_or_device                     |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__later_entry_bad_state_step                          |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__multi_tensor                                        |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__transposed_parity                                   |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__internal_overlap_rejected                           |      1 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper.py                     | test_fused_moving_avg_obs_fq_helper                                     |      1 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper.py                     | test_fused_moving_avg_obs_fq_helper_rejects_non_fp32                    |      1 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu                                                               |      1 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_backward                                                      |      1 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_                                                              |      1 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_ascend_config                                                 |      1 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_tile_boundaries                                               |      1 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_finite_edge_accuracy                                          |      1 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_layout_and_storage                                            |      1 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_public_api_accuracy                                           |      1 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_forward_backward_against_autograd                             |      1 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_more_than_65535_tiles                                         |      1 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                           | test_grid_sampler_3d_backward                                           |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor_                                                         |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__byte                                                    |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__float_range                                             |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__int_range                                               |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__broadcast                                               |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__small_shapes_float                                      |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__same_value_extremes                                     |      1 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh                                                           |      1 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_explicit                                                  |      1 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out                                                       |      1 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out_explicit                                              |      1 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_special_values                                            |      1 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out_special_values                                        |      1 |       0 |        1 |
| tests/test_histc.py                                              | test_accuracy_histc                                                     |      1 |       0 |        1 |
| tests/test_histc.py                                              | test_accuracy_histc_with_range                                          |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac                                                            |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_out                                                        |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_boundary_x_zero                                            |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_boundary_a_one                                             |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_boundary_large_x                                           |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_extreme_asym                                               |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_extreme_asym_large                                         |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_inf_nan                                                    |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_extreme_ratios                                             |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_large_a_small_x                                            |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_series_cf_boundary                                         |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_asym_threshold                                             |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_large_a_moderate_x                                         |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_log_uniform                                                |      1 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_composed_baseline_matches_torch                            |      1 |       0 |        1 |
| tests/test_index_copy_.py                                        | test_index_copy                                                         |      1 |       0 |        1 |
| tests/test_index_copy_.py                                        | test_index_copy_                                                        |      1 |       0 |        1 |
| tests/test_index_copy_.py                                        | test_index_copy_int32_dim0_views                                        |      1 |       0 |        1 |
| tests/test_inner.py                                              | test_inner                                                              |      1 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_1d_dot                                                       |      1 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_scalar                                                       |      1 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_matvec                                                       |      1 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_empty_contraction                                            |      1 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_2d                                                           |      1 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_noncontiguous                                                |      1 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_dtype_mismatch                                               |      1 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_contraction_mismatch                                         |      1 |       0 |        1 |
| tests/test_is_nonzero.py                                         | test_is_nonzero                                                         |      1 |       0 |        1 |
| tests/test_is_nonzero.py                                         | test_is_nonzero_exception                                               |      1 |       0 |        1 |
| tests/test_isposinf.py                                           | test_isposinf                                                           |      1 |       0 |        1 |
| tests/test_isposinf.py                                           | test_isposinf_int                                                       |      1 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm                                                  |      1 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm                                                         |      1 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_fp32_affine                                             |      1 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm_statistics                                       |      1 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward                                                |      1 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_large_m                                        |      1 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_output_mask                                    |      1 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_from_forward                                   |      1 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal_                                                        |      1 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal_scalar_                                                 |      1 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal__byte                                                   |      1 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal_scalar__byte                                            |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward                                        |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_single_element                         |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_noncontiguous                          |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_uses_autograd_function                 |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_requires_grad_mode                     |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_empty                                  |      1 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                      | test_linalg_inv_ex                                                      |      1 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                      | test_linalg_inv_ex_singular                                             |      1 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                      | test_linalg_inv_ex_check_errors                                         |      1 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                   | test_linalg_lu_factor                                                   |      1 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                   | test_linalg_lu_factor_out                                               |      1 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                   | test_linalg_lu_factor_zero_pivot                                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_default_identity                       |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_well_separated_spectrum                |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_rank_deficient                         |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_nonempty_zero_matrix                   |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_shapes                                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_matches_adjoint                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_aah_svd_matches_hermitian              |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_tolerance_combinations                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_scalar_tolerance_types                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_float_tolerance                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance                |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_per_batch_tolerance                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_broadcast_tolerance                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_false                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_true                         |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_uses_lower_triangle          |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper         |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_order_33                     |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_shapes                       |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_general_large_shapes                   |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_general_dense_low_rank                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_dense_low_rank               |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_empty                                  |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out                                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_tensor_tolerance_out                   |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_float_tolerance_out             |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance_out            |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out_wrong_dtype                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out_wrong_device                       |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out_wrong_shape_warns_and_resizes      |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_fp64_rejected                          |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_no_native_fp64_k32                     |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_rejects_complex_tolerance              |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_ascend_slow_decay_spectrum             |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_nonsquare_tail_energy                  |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_nonsquare_lowrank                      |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_strict_threshold             |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_negative_tolerances                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_ascend_long_rectangular                |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_deflated_spectrum            |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_ascend_shape_boundaries                |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper_large   |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_extreme_scales                         |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_mixed_magnitude_batch                  |      1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_empty_validates_tolerances             |      1 |       0 |        1 |
| tests/test_linalg_solve.py                                       | test_linalg_solve                                                       |      1 |       0 |        1 |
| tests/test_linalg_solve.py                                       | test_linalg_solve_batched                                               |      1 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward                                                    |      1 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward_grad_input_only                                    |      1 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward_grad_weight_only                                   |      1 |       0 |        1 |
| tests/test_linear_backward.py                                    | test_linear_backward_grad_bias_only                                     |      1 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal                                                         |      1 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_params                                                  |      1 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_moments                                                 |      1 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_moments_large_std                                       |      1 |       0 |        1 |
| tests/test_log_normal.py                                         | test_log_normal_large_shapes                                            |      1 |       0 |        1 |
| tests/test_logaddexp.py                                          | test_logaddexp                                                          |      1 |       0 |        1 |
| tests/test_logaddexp.py                                          | test_logaddexp_out                                                      |      1 |       0 |        1 |
| tests/test_logit.py                                              | test_logit                                                              |      1 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_                                                             |      1 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_out                                                          |      1 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_out_non_contiguous_out                                       |      1 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH                                                                 |      1 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH_non_contiguous                                                  |      1 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH_write_through_view                                              |      1 |       0 |        1 |
| tests/test_mH.py                                                 | test_mH_1d_raises                                                       |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_mask_type_2                                         |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_mask_type_1                                         |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_mask_type_0                                         |      1 |       0 |        1 |
| tests/test_masked_softmax.py                                     | test_masked_softmax_dispatch                                            |      1 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power                                                       |      1 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power_negative                                              |      1 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power_out                                                   |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_tensor                                                  |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar                                                  |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_tensor                                                  |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_scalar                                                  |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_int                                              |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_int_float_scalar                                 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_bool                                             |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_scalar_float                                            |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_tensor_                                                 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_                                                 |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_inplace_tuning                                   |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_broadcast_shape                                                |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar                                            |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar_dtypes                                     |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar_inplace                                    |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_grid_meta_review                                       |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_grid_stride_review                                     |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_noncontiguous_scalar_allocates_one_output                      |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_runtime_layouts_and_strided_output                             |      1 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_inplace_strided_broadcast_once                                 |      1 |       0 |        1 |
| tests/test_nan_to_num_.py                                        | test_nan_to_num_                                                        |      1 |       0 |        1 |
| tests/test_nan_to_num_.py                                        | test_nan_to_num__low_precision                                          |      1 |       0 |        1 |
| tests/test_ne.py                                                 | test_ne                                                                 |      1 |       0 |        1 |
| tests/test_ne.py                                                 | test_ne_scalar                                                          |      1 |       0 |        1 |
| tests/test_nested_select_backward.py                             | test_nested_select_backward                                             |      1 |       0 |        1 |
| tests/test_nested_select_backward.py                             | test_nested_select_backward_1d_components                               |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                       | test_nested_view_from_jagged_copy_2d                                    |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                       | test_nested_view_from_jagged_copy_1d                                    |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                       | test_nested_view_from_jagged_copy_lengths                               |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                       | test_nested_view_from_jagged_copy_min_seqlen                            |      1 |       0 |        1 |
| tests/test_nll_loss_backward.py                                  | test_backward                                                           |      1 |       0 |        1 |
| tests/test_nll_loss_backward.py                                  | test_dispatch_and_compute                                               |      1 |       0 |        1 |
| tests/test_nll_loss_backward.py                                  | test_saved_hooks_and_fresh_data                                         |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                                    | test_norm_except_dim                                                    |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                                    | test_norm_except_dim_dim                                                |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                                    | test_norm_except_dim_pow                                                |      1 |       0 |        1 |
| tests/test_numpy_T.py                                            | test_numpy_T                                                            |      1 |       0 |        1 |
| tests/test_numpy_T.py                                            | test_numpy_T_shares_storage                                             |      1 |       0 |        1 |
| tests/test_numpy_T.py                                            | test_numpy_T_low_rank_distinct_object                                   |      1 |       0 |        1 |
| tests/test_numpy_T.py                                            | test_numpy_T_noncontiguous                                              |      1 |       0 |        1 |
| tests/test_numpy_T.py                                            | test_numpy_T_strided_and_expanded                                       |      1 |       0 |        1 |
| tests/test_numpy_T.py                                            | test_numpy_T_autograd                                                   |      1 |       0 |        1 |
| tests/test_numpy_T.py                                            | test_numpy_T_rejects_non_tensor                                         |      1 |       0 |        1 |
| tests/test_pad_circular.py                                       | test_pad_circular                                                       |      1 |       0 |        1 |
| tests/test_permute_copy.py                                       | test_permute_copy                                                       |      1 |       0 |        1 |
| tests/test_polar.py                                              | test_polar                                                              |      1 |       0 |        1 |
| tests/test_randint_like.py                                       | test_randint_like                                                       |      1 |       0 |        1 |
| tests/test_reflection_pad1d.py                                   | test_reflection_pad1d                                                   |      1 |       0 |        1 |
| tests/test_reflection_pad1d.py                                   | test_reflection_pad1d_out                                               |      1 |       0 |        1 |
| tests/test_relu6.py                                              | test_relu6                                                              |      1 |       0 |        1 |
| tests/test_replication_pad3d.py                                  | test_replication_pad3d                                                  |      1 |       0 |        1 |
| tests/test_resolve_neg.py                                        | test_accuracy_resolve_neg                                               |      1 |       0 |        1 |
| tests/test_roll.py                                               | test_roll_single_dim                                                    |      1 |       0 |        1 |
| tests/test_roll.py                                               | test_roll_multi_dims                                                    |      1 |       0 |        1 |
| tests/test_roll.py                                               | test_roll_flatten                                                       |      1 |       0 |        1 |
| tests/test_roll.py                                               | test_roll_with_non_dense_input                                          |      1 |       0 |        1 |
| tests/test_roll.py                                               | test_roll_backward                                                      |      1 |       0 |        1 |
| tests/test_roll.py                                               | test_roll_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_roll.py                                               | test_roll_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_rrelu_with_noise_backward.py                          | test_rrelu_with_noise_backward                                          |      1 |       0 |        1 |
| tests/test_safe_softmax.py                                       | test_safe_softmax                                                       |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                  | test_scaled_grouped_mm                                                  |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                  | test_scaled_grouped_mm_fp8_core                                         |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                  | test_scaled_grouped_mm_fp8_encodings                                    |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                  | test_scaled_grouped_mm_scale_before_output_cast                         |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                  | test_scaled_grouped_mm_reduction_addressing                             |      1 |       0 |        1 |
| tests/test_segment_reduce.py                                     | test_segment_reduce_lengths                                             |      1 |       0 |        1 |
| tests/test_segment_reduce.py                                     | test_segment_reduce_offsets                                             |      1 |       0 |        1 |
| tests/test_segment_reduce.py                                     | test_segment_reduce_backward_lengths                                    |      1 |       0 |        1 |
| tests/test_segment_reduce.py                                     | test_segment_reduce_lengths_out                                         |      1 |       0 |        1 |
| tests/test_segment_reduce.py                                     | test_segment_reduce_offsets_out                                         |      1 |       0 |        1 |
| tests/test_segment_reduce.py                                     | test_segment_reduce_backward_lengths_out                                |      1 |       0 |        1 |
| tests/test_segment_reduce.py                                     | test_segment_reduce_backward_offsets_out                                |      1 |       0 |        1 |
| tests/test_segment_reduce.py                                     | test_segment_reduce_backward_offsets                                    |      1 |       0 |        1 |
| tests/test_segment_reduce.py                                     | test_segment_reduce_indices_unsupported                                 |      1 |       0 |        1 |
| tests/test_sigmoid.py                                            | test_sigmoid                                                            |      1 |       0 |        1 |
| tests/test_sigmoid.py                                            | test_sigmoid_                                                           |      1 |       0 |        1 |
| tests/test_sigmoid.py                                            | test_sigmoid_backward                                                   |      1 |       0 |        1 |
| tests/test_skip_layer_norm.py                                    | test_skip_layernorm                                                     |      1 |       0 |        1 |
| tests/test_slow_conv_transpose2d_backward.py                     | test_slow_conv_transpose2d_backward                                     |      1 |       0 |        1 |
| tests/test_softshrink.py                                         | test_softshrink                                                         |      1 |       0 |        1 |
| tests/test_softshrink.py                                         | test_softshrink_out                                                     |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py                    | test_sparse_compressed_tensor_unsafe                                    |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py                    | test_sparse_compressed_tensor_unsafe_requires_layout                    |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py                    | test_sparse_compressed_tensor_unsafe_skips_index_validation             |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                               | test_sparse_sampled_addmm                                               |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                               | test_sparse_sampled_addmm_large                                         |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                               | test_sparse_sampled_addmm_out                                           |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py                     | test_special_chebyshev_polynomial_u                                     |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py                     | test_special_chebyshev_polynomial_u_tensor_n                            |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py                     | test_special_chebyshev_polynomial_u_guard_scalar                        |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py                     | test_special_chebyshev_polynomial_u_guard_tensor                        |      1 |       0 |        1 |
| TOTAL                                                            |                                                                         |    463 |     139 |      602 |
|                     filepath                     |                       function                        | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------ | ----------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/test_special_hermite_polynomial_he.py      | test_special_hermite_polynomial_he                    |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py      | test_special_hermite_polynomial_he_scalar_x           |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py      | test_special_hermite_polynomial_he_scalar_scalar      |      1 |      0 |       0 |        1 |
| tests/test_special_log_ndtr.py                   | test_special_log_ndtr                                 |      1 |      0 |       0 |        1 |
| tests/test_special_ndtri.py                      | test_special_ndtri                                    |      1 |      0 |       0 |        1 |
| tests/test_special_ndtri.py                      | test_special_ndtri_edge_values                        |      1 |      0 |       0 |        1 |
| tests/test_special_ndtri.py                      | test_special_ndtri_non_contiguous                     |      1 |      0 |       0 |        1 |
| tests/test_special_ndtri.py                      | test_special_ndtri_unsupported_dtype                  |      1 |      0 |       0 |        1 |
| tests/test_special_xlog1py_backward_dispatch.py  | test_special_xlog1py_torch_dispatch_and_cpu_isolation |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze_                                         |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze__int_dtypes                              |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze__non_contiguous                          |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze__expanded_stride_zero                    |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze__storage_offset                          |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze__rejects_out_of_range_dim                |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze__rejects_out_of_range_dims               |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze__rejects_duplicate_dims                  |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze__rejects_inplace_on_grad_leaf            |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze__backward                                |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze__dim                                     |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                           | test_squeeze__dims                                    |      1 |      0 |       0 |        1 |
| tests/test_stft.py                               | test_stft_unsupported_shell_input_dtype               |      1 |      0 |       0 |        1 |
| tests/test_stft.py                               | test_stft_finite_extremes                             |      1 |      0 |       0 |        1 |
| tests/test_stft.py                               | test_stft_nonfinite_window_support                    |      1 |      0 |       0 |        1 |
| tests/test_stft.py                               | test_stft_empty_batch_or_signal_follows_native        |      1 |      0 |       0 |        1 |
| tests/test_stft.py                               | test_stft_invalid_inputs                              |      1 |      0 |       0 |        1 |
| tests/test_stft.py                               | test_stft_center_rejects_explicit_align               |      1 |      0 |       0 |        1 |
| tests/test_stft.py                               | test_stft_empty_batch_gradients                       |      1 |      0 |       0 |        1 |
| tests/test_stft.py                               | test_stft_center_empty_batch_gradients                |      1 |      0 |       0 |        1 |
| tests/test_sym_size.py                           | test_sym_size                                         |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                     | test_typed_pointer_as_is                              |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                     | test_strided_buffer_slice                             |      1 |      0 |       0 |        1 |
| tests/test_tile.py                               | test_tile                                             |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_tril_indices                                     |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_triu_indices                                     |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_tril_indices_default_options                     |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_triu_indices_default_options                     |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_tril_indices_sparse_int64_extremes               |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_triu_indices_sparse_int64_extremes               |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_tril_indices_far_offset_fast_paths               |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_triu_indices_far_offset_fast_paths               |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_tril_indices_int32_emitted_value_boundary        |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_triu_indices_int32_emitted_value_boundary        |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_tril_indices_rejects_unrepresentable_int32_value |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_triu_indices_rejects_unrepresentable_int32_value |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_tril_indices_invalid_arguments                   |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_triu_indices_invalid_arguments                   |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_tril_indices_rejects_size_overflow               |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_triu_indices_rejects_size_overflow               |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_tril_indices_rejects_allocation_size_overflow    |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                 | test_triu_indices_rejects_allocation_size_overflow    |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy_value_ranges                         |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy_negative_dim                         |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy_one_dim_to_zero_dim                  |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy_zero_dim_raises                      |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy_result_independence                  |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy_dim_meaningful_shape                 |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy                                      |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy_low_precision                        |      1 |      0 |       0 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy_default_dim                          |      1 |      0 |       0 |        1 |
| tests/test_unique_consecutive.py                 | test_accuracy_unique_consecutive                      |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py              | test_upsample_bicubic2d_aa                            |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py              | test_upsample_bicubic2d_aa_backward                   |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d.py                 | test_upsample_nearest1d                               |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward               |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward_max_dim       |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward_min_dim       |      1 |      0 |       0 |        1 |
| tests/test_view_copy.py                          | test_view_copy                                        |      1 |      0 |       0 |        1 |
| tests/test_stft.py                               | test_stft_window_promotes_low_precision_input         |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_ascend_complex_half_promotion               |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft                                             |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_center                                      |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_torch_dispatch                              |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_real_output_and_complex_window_promotion    |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_gradients                                   |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_padding_and_promotion_gradients             |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_empty_signal_gradients                      |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_lazy_views                                  |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_chunked_forward_and_backward                |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_nonfinite                                   |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_default_align_odd_window_native_boundary    |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_fused_complex_window_gradients              |      0 |      0 |       1 |        1 |
| tests/test_stft.py                               | test_stft_center_fused_complex_window_gradients       |      0 |      0 |       1 |        1 |
| tests/test_tensor_wrapper.py                     | test_typed_pointer                                    |      0 |      0 |       1 |        1 |
| tests/test_tensor_wrapper.py                     | test_typed_pointer_reinterpret_with_offset            |      0 |      0 |       1 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy_non_contiguous                       |      0 |      1 |       0 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy_zero_numel_dim                       |      0 |      1 |       0 |        1 |
| tests/test_unbind_copy.py                        | test_unbind_copy_out_of_range_dim_raises              |      0 |      1 |       0 |        1 |
| TOTAL                                            |                                                       |     68 |      3 |      17 |       88 |
