|                             filepath                              |                                 function                                  | passed | skipped | SUBTOTAL |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/ppu/test_gemm_runtime.py                                    | tests/ppu/test_gemm_runtime.py                                            |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_predictor_dependency_failure_is_shared_across_models                 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_predictor_preflight_initializes_once_under_concurrency               |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_unbound_failure_lookup_does_not_resolve_tensor_dtypes                |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_missing_fused_model_keeps_unfused_model_enabled                      |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_ascend_sharing_is_opt_in_per_tuner                                   |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_native_model_miss_does_not_disable_shared_lookup                     |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_libtuner_sharing_option_separates_best_config_cache                  |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_failure_isolates_platform_dtype_and_recovery                         |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_identity_discovery_failure_recovers_without_stale_state              |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_direct_tuner_retry_bypasses_best_config_cache                        |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_dispatch_switches_only_for_current_model                             |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                    | test_assemble_platform_package_preserves_base_and_overlays_children       |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                    | test_assemble_platform_package_rejects_duplicate_children                 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                    | test_assemble_platform_package_rejects_unexpected_new_identity            |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                    | test_assemble_platform_package_rejects_unexpected_final_identity          |      0 |       1 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_rejects_fp8                                   |      0 |       1 |        1 |
| tests/test_act_quant.py                                           | test_act_quant_triton                                                     |      0 |       1 |        1 |
| tests/test_arccosh.py                                             | test_arccosh_range_fp8                                                    |      0 |       1 |        1 |
| tests/test_argmax.py                                              | test_argmax_all_nan_full_vocab                                            |      0 |       1 |        1 |
| tests/test_argmax.py                                              | test_argmax_all_nan_mid_vocab                                             |      0 |       1 |        1 |
| tests/test_argmax.py                                              | test_argmax_partial_nan_is_in_range                                       |      0 |       1 |        1 |
| tests/test_argmax.py                                              | test_argmax_small_n_all_nan_is_in_range                                   |      0 |       1 |        1 |
| tests/test_argmax.py                                              | test_argmax_metax_wide_last_dim                                           |      0 |       1 |        1 |
| tests/test_argmax.py                                              | test_argmax_metax_wide_fallback                                           |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward                                            |      0 |       1 |        1 |
| tests/test_embedding.py                                           | test_evas_embedding_row_shards                                            |      0 |       1 |        1 |
| tests/test_flash_attention.py                                     | test_hygon_fp32_flash_attention_forward                                   |      0 |       1 |        1 |
| tests/test_flash_attention.py                                     | test_hygon_fp32_flash_attention_negative_logit_sentinel                   |      0 |       1 |        1 |
| tests/test_flash_attention.py                                     | test_flash_attention_foward_nonsquare_qk                                  |      0 |       1 |        1 |
| tests/test_flash_attention.py                                     | test_ascend_varlen_forward_backward_padded_heads                          |      0 |       1 |        1 |
| tests/test_flash_attention.py                                     | test_ascend_dense_forward_backward                                        |      0 |       1 |        1 |
| tests/test_fp8_einsum.py                                          | test_accuracy_fp8_einsum                                                  |      0 |       1 |        1 |
| tests/test_gelu.py                                                | test_gelu_ascend_config                                                   |      0 |       1 |        1 |
| tests/test_gelu.py                                                | test_gelu_tile_boundaries                                                 |      0 |       1 |        1 |
| tests/test_gelu.py                                                | test_gelu_finite_edge_accuracy                                            |      0 |       1 |        1 |
| tests/test_gelu.py                                                | test_gelu_layout_and_storage                                              |      0 |       1 |        1 |
| tests/test_gelu.py                                                | test_gelu_public_api_accuracy                                             |      0 |       1 |        1 |
| tests/test_gelu.py                                                | test_gelu_forward_backward_against_autograd                               |      0 |       1 |        1 |
| tests/test_gelu.py                                                | test_gelu_more_than_65535_tiles                                           |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                                 | test_hardshrink_backward                                                  |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                                 | test_hardshrink_backward_special_values                                   |      0 |       1 |        1 |
| tests/test_hygon_flash_dropout.py                                 | test_hygon_native_dropout_backward                                        |      0 |       1 |        1 |
| tests/test_hygon_flash_dropout.py                                 | test_hygon_dropout_capability_guards                                      |      0 |       1 |        1 |
| tests/test_index.py                                               | test_evas_index_row_tail                                                  |      0 |       1 |        1 |
| tests/test_index.py                                               | test_index_noncontiguous_negative                                         |      0 |       1 |        1 |
| tests/test_index.py                                               | test_index_noncontiguous_graph                                            |      0 |       1 |        1 |
| tests/test_index.py                                               | test_index_mask_coordinate_order                                          |      0 |       1 |        1 |
| tests/test_index.py                                               | test_index_tensor_metadata_forms                                          |      0 |       1 |        1 |
| tests/test_index.py                                               | test_index_boolean_capture_rejected                                       |      0 |       1 |        1 |
| tests/test_index.py                                               | test_index_out_of_bounds_rejected                                         |      0 |       1 |        1 |
| tests/test_index.py                                               | test_index_out_of_bounds_block_tail                                       |      0 |       1 |        1 |
| tests/test_index.py                                               | test_index_noncontiguous_suffix_tail                                      |      0 |       1 |        1 |
| tests/test_index.py                                               | test_index_large_sparse_noncontiguous                                     |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_edge                                                                 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_out                                                                  |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_no_tle_fallback                                                      |      0 |       1 |        1 |
| tests/test_linear.py                                              | test_linear_nonvector_bias                                                |      0 |       1 |        1 |
| tests/test_linear.py                                              | test_linear_nonvector_bias_graph                                          |      0 |       1 |        1 |
| tests/test_linear.py                                              | test_linear_nonvector_bias_cancellation                                   |      0 |       1 |        1 |
| tests/test_masked_scatter_backward.py                             | test_accuracy_masked_scatter_backward_persistent                          |      0 |       1 |        1 |
| tests/test_matmuladd.py                                           | test_matmuladd_strided_other                                              |      0 |       1 |        1 |
| tests/test_matmuladd.py                                           | test_matmuladd_strided_input                                              |      0 |       1 |        1 |
| tests/test_mean.py                                                | test_mean_dim_reduce_all                                                  |      0 |       1 |        1 |
| tests/test_mean.py                                                | test_mean_dim_none_keepdim                                                |      0 |       1 |        1 |
| tests/test_mhc_ops.py                                             | test_hc_head_fused_kernel_vs_vllm                                         |      0 |       1 |        1 |
| tests/core/test_bool_out_benchmark.py                             | test_bool_out_input_generation_and_case_identity                          |      1 |       0 |        1 |
| tests/core/test_bool_out_benchmark.py                             | test_reference_only_uses_bool_out                                         |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_contiguous                                       |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_non_contiguous                                   |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_transposed_and_expanded                          |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_levels                                           |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_mutation_through_view                            |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_dispatch_stability                               |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_inference_tensor                                 |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_scalar_and_empty                                 |      1 |       0 |        1 |
| tests/test__fw_primal.py                                          | test_accuracy__fw_primal_dtype_dispatch                                   |      1 |       0 |        1 |
| tests/test__pin_memory.py                                         | test__pin_memory                                                          |      1 |       0 |        1 |
| tests/test__pin_memory.py                                         | test__pin_memory_registered_on_cpu_key                                    |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_value_range                                   |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_wide_values                                   |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_accumulate_matches                            |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_stored_layout                                 |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_hybrid_coo                                    |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_strided_storage                               |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_special_values                                |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_out                                           |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_out_stored_layout                             |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_rejects_dense_self                            |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_rejects_dense_mask                            |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_rejects_size_mismatch                         |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_rejects_sparse_dim_mismatch                   |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_rejects_invalid_accumulate                    |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_rejects_dense_out                             |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                             | test_sparse_mask_projection_dispatch                                      |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_non_dual                                       |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_level_ignored_for_non_dual                     |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_non_contiguous                                 |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_offset_and_expanded                            |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_transposed                                     |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_dual_level0                                    |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_invalid_level_for_dual                         |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_dual_level_is_scoped                           |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_dual_strided                                   |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_requires_grad                                  |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_no_grad_mode                                   |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_inference_tensor                               |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_mutation_through_view                          |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_mutation_through_tangent                       |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_dispatch_stability                             |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_return_structure                               |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_vf_binding                                     |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_dual_dtype_behavior                            |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_empty_and_size_one                             |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_registry_wiring                                |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_forward                                 |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_forward_no_indices                      |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_int_output_size                         |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_nan                                     |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_ties                                    |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_all_negative                            |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_mixed_sign                              |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_empty_output                            |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_all_zero                                |      1 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv                                                              |      1 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_out                                                          |      1 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward                                                     |      1 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_broadcast                                           |      1 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_broadcast_bfloat16_rounding                         |      1 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_single_input                                        |      1 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_fused_kernel_count                                  |      1 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_fp64_denominator                                    |      1 |       0 |        1 |
| tests/test_addr.py                                                | test_addr                                                                 |      1 |       0 |        1 |
| tests/test_addr.py                                                | test_addr_backward                                                        |      1 |       0 |        1 |
| tests/test_addr.py                                                | test_addr_backward_registered_dispatch                                    |      1 |       0 |        1 |
| tests/test_addr.py                                                | test_addr_backward_broadcast_input                                        |      1 |       0 |        1 |
| tests/test_addr.py                                                | test_addr_backward_single_input                                           |      1 |       0 |        1 |
| tests/test_addr.py                                                | test_addr_backward_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_addr.py                                                | test_addr_backward_empty_dimensions                                       |      1 |       0 |        1 |
| tests/test_addr.py                                                | test_addr_backward_fused_kernel_count                                     |      1 |       0 |        1 |
| tests/test_allclose.py                                            | test_allclose                                                             |      1 |       0 |        1 |
| tests/test_and_scalar.py                                          | test_and_scalar_bool                                                      |      1 |       0 |        1 |
| tests/test_and_scalar.py                                          | test_and_scalar_int                                                       |      1 |       0 |        1 |
| tests/test_and_scalar.py                                          | test_and_scalar_dtype_boundary_scalars                                    |      1 |       0 |        1 |
| tests/test_and_scalar.py                                          | test_and_scalar_uniform_input                                             |      1 |       0 |        1 |
| tests/test_arccosh.py                                             | test_arccosh                                                              |      1 |       0 |        1 |
| tests/test_arccosh.py                                             | test_arccosh_special_values                                               |      1 |       0 |        1 |
| tests/test_arccosh.py                                             | test_arccosh_out                                                          |      1 |       0 |        1 |
| tests/test_arccosh.py                                             | test_arccosh_byte_promote                                                 |      1 |       0 |        1 |
| tests/test_arccosh.py                                             | test_arccosh_range                                                        |      1 |       0 |        1 |
| tests/test_arccosh.py                                             | test_arccosh_int_promote                                                  |      1 |       0 |        1 |
| tests/test_arccosh.py                                             | test_arccosh_broadcast                                                    |      1 |       0 |        1 |
| tests/test_arccosh.py                                             | test_arccosh_noncontig                                                    |      1 |       0 |        1 |
| tests/test_arccosh.py                                             | test_arccos_zero_size                                                     |      1 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax                                                               |      1 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax_non_inner_padding                                             |      1 |       0 |        1 |
| tests/test_ascend_routed_operator_launches.py                     | test_launch_uses_each_tensor_device                                       |      1 |       0 |        1 |
| tests/test_ascend_routed_operator_launches.py                     | test_rsub_uses_a_positive_grid_without_core_metadata                      |      1 |       0 |        1 |
| tests/test_atan2_.py                                              | test_atan2_                                                               |      1 |       0 |        1 |
| tests/test_atleast_3d.py                                          | test_atleast_3d                                                           |      1 |       0 |        1 |
| tests/test_atleast_3d.py                                          | test_atleast_3d_nan_inf                                                   |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_baddbmm_backward                                                     |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_backward_real_dispatch                                               |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_backward_uses_gems_compute                                           |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_cached_numeric_backward_uses_new_gradients                           |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_matrix_backward_full_benchmark_sizes                                 |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_matrix_backward_saved_tensor_hooks_restore_strides                   |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_matrix_backward_single_matrix_requires_grad                          |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_baddbmm_backward_bias_layout_cache                                   |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_numeric_backward_cached_launch_uses_forward_stream                   |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_backward_matches_cpu_fp64_with_tf32                                  |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_scalar_bias_reduction_keeps_opmath_partials                          |      1 |       0 |        1 |
| tests/test_baddbmm_backward.py                                    | test_scalar_bias_nonfinite_scale_masks_padding                            |      1 |       0 |        1 |
| tests/test_batch_norm_impl_index.py                               | test__batch_norm_impl_index                                               |      1 |       0 |        1 |
| tests/test_bernoulli_backward.py                                  | test_bernoulli_backward                                                   |      1 |       0 |        1 |
| tests/test_bernoulli_backward.py                                  | test_backward_real_dispatch                                               |      1 |       0 |        1 |
| tests/test_bernoulli_backward.py                                  | test_backward_uses_gems_compute                                           |      1 |       0 |        1 |
| tests/test_bernoulli_backward.py                                  | test_bernoulli_zero_vjp_does_not_read_upstream                            |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_binary_cross_entropy_with_logits_backward                            |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_backward_real_dispatch                                               |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_backward_uses_gems_compute                                           |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_bce_backward_low_precision_boundaries                                |      1 |       0 |        1 |
| tests/test_bitwise_not.py                                         | test_bitwise_not                                                          |      1 |       0 |        1 |
| tests/test_bitwise_not.py                                         | test_bitwise_not_                                                         |      1 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor                                                   |      1 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor_extremes                                          |      1 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor_                                                  |      1 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor__extremes                                         |      1 |       0 |        1 |
| tests/test_can_cast.py                                            | test_can_cast_category_boundaries                                         |      1 |       0 |        1 |
| tests/test_can_cast.py                                            | test_can_cast_full_dtype_grid                                             |      1 |       0 |        1 |
| tests/test_can_cast.py                                            | test_can_cast_registered_on_composite_key                                 |      1 |       0 |        1 |
| tests/test_cast_Long.py                                           | test_cast_Long                                                            |      1 |       0 |        1 |
| tests/test_cast_Long.py                                           | test_cast_Long_strided                                                    |      1 |       0 |        1 |
| tests/test_cdist.py                                               | test_cdist                                                                |      1 |       0 |        1 |
| tests/test_cdist.py                                               | test_cdist_batched_mm                                                     |      1 |       0 |        1 |
| tests/test_chalf.py                                               | test_chalf_real                                                           |      1 |       0 |        1 |
| tests/test_chalf.py                                               | test_chalf_complex                                                        |      1 |       0 |        1 |
| tests/test_chalf.py                                               | test_chalf_real_low_precision                                             |      1 |       0 |        1 |
| tests/test_chalf.py                                               | test_chalf_real_value_ranges                                              |      1 |       0 |        1 |
| tests/test_chalf.py                                               | test_chalf_real_low_precision_value_ranges                                |      1 |       0 |        1 |
| tests/test_chalf.py                                               | test_chalf_complex_value_ranges                                           |      1 |       0 |        1 |
| tests/test_chalf.py                                               | test_chalf_real_dtype_extremes                                            |      1 |       0 |        1 |
| tests/test_chalf.py                                               | test_chalf_real_memory_format                                             |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_value_ranges                               |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_tiny_scale                                 |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_f32_scale_edges                            |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_constant                                   |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_inf                                        |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_non_contiguous                             |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_default_reduce_range                       |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_rejects_nan                                |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_rejects_empty                              |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_rejects_complex                            |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_rejects_fp8                                |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                           | test_choose_qparams_per_tensor_rejects_non_tensor                         |      1 |       0 |        1 |
| tests/test_clamp_min_backward.py                                  | test_clamp_min_backward                                                   |      1 |       0 |        1 |
| tests/test_clamp_min_backward.py                                  | test_clamp_min_backward_expanded_grad                                     |      1 |       0 |        1 |
| tests/test_clamp_min_backward.py                                  | test_clamp_min_backward_noncontiguous_input                               |      1 |       0 |        1 |
| tests/test_clamp_min_backward.py                                  | test_clamp_min_backward_nan_and_boundary                                  |      1 |       0 |        1 |
| tests/test_clamp_min_backward.py                                  | test_clamp_min_backward_rounded_bound                                     |      1 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im                                                               |      1 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward                                                      |      1 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward_large_rows                                           |      1 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward_expanded_grad                                        |      1 |       0 |        1 |
| tests/test_concatenate.py                                         | test_concatenate                                                          |      1 |       0 |        1 |
| tests/test_concatenate.py                                         | test_concatenate_empty_tensor                                             |      1 |       0 |        1 |
| tests/test_conv1d.py                                              | test_conv1d                                                               |      1 |       0 |        1 |
| tests/test_conv1d.py                                              | test_conv1d_padding                                                       |      1 |       0 |        1 |
| tests/test_conv1d.py                                              | test_conv1d_dilation                                                      |      1 |       0 |        1 |
| tests/test_conv_tbc_backward.py                                   | test_conv_tbc_backward                                                    |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward                                                 |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_layout                                          |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_empty_batch                                     |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_empty_channel                                   |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_invalid                                         |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_deterministic                                   |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_out                                             |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_large_reduction                                 |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_fp64_precision                                  |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_64bit_address                                   |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_out_strided                                     |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_out_input_alias                                 |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_invalid_tensors                                 |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_spatial_boundaries                              |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_repeated_input_alias                            |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_channel_tiles                                   |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_large_dilation                                  |      1 |       0 |        1 |
| tests/test_convolution_backward.py                                | test_convolution_backward_fresh_buffers                                   |      1 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize                                                 |      1 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_int                                             |      1 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out                                             |      1 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_identity_and_metadata                           |      1 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_same_tensor_noop                                |      1 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_cast                                            |      1 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_strides                                         |      1 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out_alias                                       |      1 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out_options                                     |      1 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward                                                        |      1 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward_expanded_grad                                          |      1 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward_noncontiguous_input                                    |      1 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward_empty                                                  |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_csr                                       |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_bsr                                       |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_batched                                   |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_fresh_copy_contract                       |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_row_index_dtype                           |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_empty                                     |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_single_row                                |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_values_dtype                              |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_unsupported_layouts                       |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_contiguous_metadata                       |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_repeated_dispatch                         |      1 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_dispatch_sentinel                         |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward_multi_tile                                 |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward_fp64_split                                 |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                  | test_cudnn_grid_sampler                                                   |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                  | test_cudnn_grid_sampler_non_contiguous                                    |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                  | test_cudnn_grid_sampler_nan_inf_grid                                      |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                  | test_cudnn_grid_sampler_special_values                                    |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                  | test_cudnn_grid_sampler_invalid_grid                                      |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                  | test_cudnn_grid_sampler_out                                               |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                  | test_cudnn_grid_sampler_out_resize                                        |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                  | test_cudnn_grid_sampler_out_strided                                       |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                  | test_cudnn_grid_sampler_out_dtype_mismatch                                |      1 |       0 |        1 |
| tests/test_cumprod.py                                             | test_cumprod                                                              |      1 |       0 |        1 |
| tests/test_cumprod.py                                             | test_cumprod_dtype                                                        |      1 |       0 |        1 |
| tests/test_cumprod.py                                             | test_cumprod_low_precision_multitile                                      |      1 |       0 |        1 |
| tests/test_cumprod.py                                             | test_cumprod_inplace                                                      |      1 |       0 |        1 |
| tests/test_cumprod.py                                             | test_cumprod_inplace_long_row_int16                                       |      1 |       0 |        1 |
| tests/test_cumprod.py                                             | test_cumprod_inplace_low_precision_multitile                              |      1 |       0 |        1 |
| tests/test_cumprod.py                                             | test_cumprod_inplace_non_contiguous                                       |      1 |       0 |        1 |
| tests/test_cumprod.py                                             | test_cumprod_inplace_non_contiguous_tile_boundary                         |      1 |       0 |        1 |
| tests/test_cumprod.py                                             | test_cumprod_inplace_dtype_mismatch                                       |      1 |       0 |        1 |
| tests/test_cumprod.py                                             | test_cumprod_inplace_bool_unsupported                                     |      1 |       0 |        1 |
| tests/test_cumprod.py                                             | test_cumprod_backward                                                     |      1 |       0 |        1 |
| tests/test_dequantize.py                                          | test_dequantize                                                           |      1 |       0 |        1 |
| tests/test_dequantize.py                                          | test_dequantize_all_dims                                                  |      1 |       0 |        1 |
| tests/test_dequantize.py                                          | test_dequantize_int_repr_value_ranges                                     |      1 |       0 |        1 |
| tests/test_dequantize.py                                          | test_dequantize_quint8_full_range                                         |      1 |       0 |        1 |
| tests/test_dequantize.py                                          | test_dequantize_extreme_scale                                             |      1 |       0 |        1 |
| tests/test_dequantize.py                                          | test_dequantize_int_repr_extremes                                         |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat                                                             |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_int_bool                                                    |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_element_order                                               |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_transposed                                                  |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_nan_inf                                                     |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_default_offset                                              |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_backward                                                    |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_backward_sum                                                |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_backward_non_contiguous_grad                                |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_backward_complex_sum                                        |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_large_output_is_deterministic                               |      1 |       0 |        1 |
| tests/test_diagflat.py                                            | test_diagflat_rejects_non_int_offset                                      |      1 |       0 |        1 |
| tests/test_digmma.py                                              | test_digamma_                                                             |      1 |       0 |        1 |
| tests/test_div_backward.py                                        | test_div_backward                                                         |      1 |       0 |        1 |
| tests/test_div_backward.py                                        | test_div_backward_functional                                              |      1 |       0 |        1 |
| tests/test_div_backward.py                                        | test_div_backward_negative_denominator                                    |      1 |       0 |        1 |
| tests/test_div_backward.py                                        | test_div_backward_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_div_backward.py                                        | test_div_backward_broadcast                                               |      1 |       0 |        1 |
| tests/test_div_backward.py                                        | test_div_backward_zero_denominator                                        |      1 |       0 |        1 |
| tests/test_div_backward.py                                        | test_div_backward_use_gems_entry                                          |      1 |       0 |        1 |
| tests/test_dswiglu.py                                             | test_dswiglu                                                              |      1 |       0 |        1 |
| tests/test_embedding.py                                           | test_embedding                                                            |      1 |       0 |        1 |
| tests/test_embedding.py                                           | test_embedding_backward                                                   |      1 |       0 |        1 |
| tests/test_embedding.py                                           | test_embedding_dense_backward                                             |      1 |       0 |        1 |
| tests/test_embedding_sparse_backward.py                           | test_embedding_sparse_backward                                            |      1 |       0 |        1 |
| tests/test_eq_.py                                                 | test_eq_                                                                  |      1 |       0 |        1 |
| tests/test_eq_.py                                                 | test_eq_scalar_                                                           |      1 |       0 |        1 |
| tests/test_eq_.py                                                 | test_eq__range                                                            |      1 |       0 |        1 |
| tests/test_eq_.py                                                 | test_eq__self_compare                                                     |      1 |       0 |        1 |
| tests/test_eq_.py                                                 | test_eq__broadcast                                                        |      1 |       0 |        1 |
| tests/test_eq_.py                                                 | test_eq_scalar__range                                                     |      1 |       0 |        1 |
| tests/test_eq_.py                                                 | test_eq_scalar__wrapped_number                                            |      1 |       0 |        1 |
| tests/test_eq_.py                                                 | test_eq_scalar__special_scalars                                           |      1 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp                                                                  |      1 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_                                                                 |      1 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_out                                                              |      1 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_float64_precision                                                |      1 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_float64_numerical_derivative                                     |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py | test_fake_quantize_learnable_per_channel_affine_backward                  |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py | test_fake_quantize_learnable_per_channel_affine_backward_extreme          |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py           | test_accuracy_fake_quantize_per_tensor_affine_cachemask                   |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py           | test_accuracy_fake_quantize_per_tensor_affine_cachemask_boundaries        |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py           | test_accuracy_fake_quantize_per_tensor_affine_cachemask_out               |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py           | test_accuracy_fake_quantize_per_tensor_affine_cachemask_noncontiguous     |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py           | test_accuracy_fake_quantize_per_tensor_affine_cachemask_empty             |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py           | test_fake_quantize_per_tensor_affine_cachemask_invalid_qparams            |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift                                                        |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift_int_dim                                                |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift_empty                                                  |      1 |       0 |        1 |
| tests/test_fft_ifftshift.py                                       | test_fft_ifftshift_scalar                                                 |      1 |       0 |        1 |
| tests/test_flash_attention.py                                     | test__flash_attention_forward                                             |      1 |       0 |        1 |
| tests/test_flash_attention.py                                     | test_sparse_attention                                                     |      1 |       0 |        1 |
| tests/test_flash_attention.py                                     | test_flash_attention_forward_gqa_alibi_softcap                            |      1 |       0 |        1 |
| tests/test_flash_attention.py                                     | test_flash_attention_foward_splitkv                                       |      1 |       0 |        1 |
| tests/test_flash_attention.py                                     | test_flash_attention_foward_swa                                           |      1 |       0 |        1 |
| tests/test_flash_attention.py                                     | test_flash_fwd_dropout                                                    |      1 |       0 |        1 |
| tests/test_flash_attention.py                                     | test_splitkv_combine_output_layout                                        |      1 |       0 |        1 |
| tests/test_flash_attention.py                                     | test_splitkv_combine_graph_replay                                         |      1 |       0 |        1 |
| tests/test_flash_attention.py                                     | test_splitkv_mha_output_layout                                            |      1 |       0 |        1 |
| tests/test_float_power_.py                                        | test_float_power_                                                         |      1 |       0 |        1 |
| tests/test_float_power_.py                                        | test_float_power_scalar                                                   |      1 |       0 |        1 |
| tests/test_fmod_backward.py                                       | test_fmod_tensor_backward                                                 |      1 |       0 |        1 |
| tests/test_fmod_backward.py                                       | test_fmod_single_input_gradient                                           |      1 |       0 |        1 |
| tests/test_fmod_backward.py                                       | test_fmod_backward_grad_fn                                                |      1 |       0 |        1 |
| tests/test_fmod_backward.py                                       | test_fmod_scalar_backward                                                 |      1 |       0 |        1 |
| tests/test_full.py                                                | test_full                                                                 |      1 |       0 |        1 |
| tests/test_full.py                                                | test_full_float64_preserves_scalar_bits                                   |      1 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py         | test_q_path                                                               |      1 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py         | test_kv_path                                                              |      1 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py         | test_combined                                                             |      1 |       0 |        1 |
| tests/test_gather.py                                              | test_gather                                                               |      1 |       0 |        1 |
| tests/test_gather.py                                              | test_gather_strided_index                                                 |      1 |       0 |        1 |
| tests/test_gather.py                                              | test_gather_backward                                                      |      1 |       0 |        1 |
| tests/test_gelu.py                                                | test_gelu                                                                 |      1 |       0 |        1 |
| tests/test_gelu.py                                                | test_gelu_backward                                                        |      1 |       0 |        1 |
| tests/test_gelu.py                                                | test_gelu_                                                                |      1 |       0 |        1 |
| tests/test_gradient.py                                            | test_gradient_array                                                       |      1 |       0 |        1 |
| tests/test_gradient.py                                            | test_gradient_scalarint                                                   |      1 |       0 |        1 |
| tests/test_gradient.py                                            | test_gradient_scalararray                                                 |      1 |       0 |        1 |
| tests/test_gradient.py                                            | test_gradient_scalarrayint                                                |      1 |       0 |        1 |
| tests/test_gradient.py                                            | test_gradient_tensorarray                                                 |      1 |       0 |        1 |
| tests/test_gradient.py                                            | test_gradient_tensorarrayint_promotion                                    |      1 |       0 |        1 |
| tests/test_gradient.py                                            | test_gradient_output_order_and_negative_dim                               |      1 |       0 |        1 |
| tests/test_gradient.py                                            | test_gradient_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_gradient.py                                            | test_gradient_int_promotion                                               |      1 |       0 |        1 |
| tests/test_gradient.py                                            | test_gradient_quadratic_exactness                                         |      1 |       0 |        1 |
| tests/test_gradient.py                                            | test_gradient_error_paths                                                 |      1 |       0 |        1 |
| tests/test_grid_sampler_3d.py                                     | test_grid_sampler_3d                                                      |      1 |       0 |        1 |
| tests/test_grid_sampler_3d.py                                     | test_grid_sampler_3d_varied_output_sizes                                  |      1 |       0 |        1 |
| tests/test_grid_sampler_3d.py                                     | test_grid_sampler_3d_explicit_autograd_rejection                          |      1 |       0 |        1 |
| tests/test_gru_cell.py                                            | test_accuracy_gru_cell                                                    |      1 |       0 |        1 |
| tests/test_gru_cell.py                                            | test_accuracy_gru_cell_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_gru_cell.py                                            | test_accuracy_gru_cell_zero_sized                                         |      1 |       0 |        1 |
| tests/test_gru_cell.py                                            | test_accuracy_gru_cell_invalid_input                                      |      1 |       0 |        1 |
| tests/test_gru_cell.py                                            | test_accuracy_gru_cell_complex_rejected                                   |      1 |       0 |        1 |
| tests/test_gru_cell.py                                            | test_accuracy_gru_cell_autograd_graph                                     |      1 |       0 |        1 |
| tests/test_gru_cell.py                                            | test_accuracy_gru_cell_keyword_arguments                                  |      1 |       0 |        1 |
| tests/test_hardshrink_backward.py                                 | test_hardshrink_backward_grad_input                                       |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type                            |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_dense_family               |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_sparse_family              |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_opaque                     |      1 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_cross_family               |      1 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct                                            |      1 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct_with_range                                 |      1 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct_with_weight                                |      1 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct_with_density                               |      1 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bins_tensor                                       |      1 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bins_tensor_nonuniform                            |      1 |       0 |        1 |
| tests/test_igamma_.py                                             | test_igamma_                                                              |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index                                                                |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_nonleading_adjacent_tensor_indices                             |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_with_none_basic_indexing                                       |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_with_none_and_tensor                                           |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_boolean_mask                                                   |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_empty_tensor                                                   |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_1d_special_case                                                |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_error_empty_indices                                            |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_error_too_many_indices                                         |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_int32_offset_overflow                                          |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_backward                                                       |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_large_strided_int32_offset                                     |      1 |       0 |        1 |
| tests/test_index.py                                               | test_index_noncontiguous_leading                                          |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce_                                                        |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce_noncontiguous                                           |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce_duplicate_index_short_source                            |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce_unique_index                                            |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce_empty_index                                             |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce                                                         |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce_noncontiguous_out_of_place                              |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce_out                                                     |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce_out_aliases_input                                       |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce_empty_index_out_of_place                                |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce_invalid_reduce                                          |      1 |       0 |        1 |
| tests/test_index_reduce.py                                        | test_index_reduce_backward                                                |      1 |       0 |        1 |
| tests/test_instance_norm.py                                       | test_instance_norm                                                        |      1 |       0 |        1 |
| tests/test_instance_norm.py                                       | test_instance_norm_running_var_recovery                                   |      1 |       0 |        1 |
| tests/test_instance_norm.py                                       | test_instance_norm_running_var_non_negative                               |      1 |       0 |        1 |
| tests/test_is_any_true.py                                         | test_is_any_true                                                          |      1 |       0 |        1 |
| tests/test_is_any_true.py                                         | test_is_any_true_arbitrary_rank                                           |      1 |       0 |        1 |
| tests/test_is_any_true.py                                         | test_is_any_true_scalar_and_expand                                        |      1 |       0 |        1 |
| tests/test_is_any_true.py                                         | test_is_any_true_invalid_dtype                                            |      1 |       0 |        1 |
| tests/test_isneginf.py                                            | test_isneginf                                                             |      1 |       0 |        1 |
| tests/test_isneginf.py                                            | test_isneginf_out                                                         |      1 |       0 |        1 |
| tests/test_kl_div.py                                              | test_kl_div                                                               |      1 |       0 |        1 |
| tests/test_kl_div.py                                              | test_kl_div_zero_target                                                   |      1 |       0 |        1 |
| tests/test_kl_div.py                                              | test_kl_div_broadcast                                                     |      1 |       0 |        1 |
| tests/test_kl_div.py                                              | test_kl_div_functional                                                    |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_                                                               |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_mixed_dtype_                                                   |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_broadcast_noncontiguous_and_empty_                             |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_special_values_                                                |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_extreme_integral_exponents_                                    |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_fp64_exponent_precision_                                       |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_complex_                                                       |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_complex128_exponent_precision_                                 |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_overlapping_operands_                                          |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_rejects_internally_overlapping_self_                           |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_rejects_integer_self_                                          |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_rejects_complex_to_real_                                       |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_rejects_expanding_self_                                        |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_mixed_precision_extreme_exponent_                              |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_int64_exponent_outside_int32_range_                            |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_complex_integral_extremes_                                     |      1 |       0 |        1 |
| tests/test_ldexp_.py                                              | test_ldexp_conjugated_complex_exponent_                                   |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal                                                           |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal_scalar                                                    |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal_byte                                                      |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal_scalar_byte                                               |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal_float_range                                               |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal_int_range                                                 |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal_broadcast                                                 |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal_same_value_extremes                                       |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal_scalar_float_range                                        |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal_scalar_int_range                                          |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal_scalar_float_params                                       |      1 |       0 |        1 |
| tests/test_less_equal.py                                          | test_less_equal_scalar_int_params                                         |      1 |       0 |        1 |
| tests/test_linalg_cholesky.py                                     | test_linalg_cholesky                                                      |      1 |       0 |        1 |
| tests/test_linalg_cholesky.py                                     | test_linalg_cholesky_upper                                                |      1 |       0 |        1 |
| tests/test_linalg_cholesky.py                                     | test_linalg_cholesky_batch                                                |      1 |       0 |        1 |
| tests/test_linalg_eig_backward.py                                 | test_linalg_eig_backward_matches_closed_form_exactly                      |      1 |       0 |        1 |
| tests/test_linalg_eig_backward.py                                 | test_linalg_eig_backward_grad_w_only                                      |      1 |       0 |        1 |
| tests/test_linalg_eig_backward.py                                 | test_linalg_eig_backward_gradients                                        |      1 |       0 |        1 |
| tests/test_linalg_eig_backward.py                                 | test_linalg_eig_backward_eigenvalue_only                                  |      1 |       0 |        1 |
| tests/test_linalg_eig_backward.py                                 | test_linalg_eig_backward_eigenvector_normalization                        |      1 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                              | test_linalg_inv_ex_backward                                               |      1 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                              | test_linalg_inv_ex_backward_single_element                                |      1 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                              | test_linalg_inv_ex_backward_noncontiguous                                 |      1 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                              | test_linalg_inv_ex_backward_uses_autograd_function                        |      1 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                              | test_linalg_inv_ex_backward_requires_grad_mode                            |      1 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                              | test_linalg_inv_ex_backward_empty                                         |      1 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                    | test_linalg_lu_factor                                                     |      1 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                    | test_linalg_lu_factor_out                                                 |      1 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                    | test_linalg_lu_factor_zero_pivot                                          |      1 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                    | test_linalg_lu_factor_zero_pivot_no_pivot_dense                           |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_2d                                                                   |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_2d_keepdim                                                           |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_batch                                                                |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_batch_nondefault_dim                                                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_dtype_param                                                          |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_large                                                                |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_1d_rejected                                                          |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_same_dim_rejected                                                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_unsupported_ord_rejected                                             |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward                                                 |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward_batched                                         |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward_float64                                         |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward_large                                           |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward_entry_point                                     |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward_entry_point_batched                             |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward_via_backward_method                             |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward_hermitian                                       |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward_atol_rtol                                       |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward_non_contiguous                                  |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward_rejects_differentiable_atol                     |      1 |       0 |        1 |
| tests/test_linalg_pinv_backward.py                                | test_linalg_pinv_backward_no_grad_forward                                 |      1 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_lower_left                                                           |      1 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_upper_left                                                           |      1 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_right                                                                |      1 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_unitriangular                                                        |      1 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_batched                                                              |      1 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_batched_multiblock                                                   |      1 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_grid_above_core_count                                                |      1 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_linalg_solve_triangular_out                                          |      1 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_residual_f64                                                         |      1 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_empty                                                                |      1 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_large_n_f64                                                          |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_2d_with_bias                                                  |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_2d_without_bias                                               |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_3d_with_bias                                                  |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_1d_with_bias                                                  |      1 |       0 |        1 |
| tests/test_linear.py                                              | test_linear_bias_cancellation                                             |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward                                                         |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_direct                                                  |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_special_values                                          |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_permuted_3d                                             |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_empty                                                   |      1 |       0 |        1 |
| tests/test_log_backward.py                                        | test_log_backward_reused_graph_unaligned_gradient                         |      1 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax                                                          |      1 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_accuracy_log_softmax_out                                             |      1 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_data                                            |      1 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_data_large_reduction                            |      1 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_accuracy_log_softmax_backward_out                                    |      1 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward                                                 |      1 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_autograd                                        |      1 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_non_last_dim                                    |      1 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_expanded_grad                                   |      1 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_invalid_dim                                     |      1 |       0 |        1 |
| tests/test_log_softmax.py                                         | test_log_softmax_backward_fp64                                            |      1 |       0 |        1 |
| tests/test_logical_xor.py                                         | test_logical_xor                                                          |      1 |       0 |        1 |
| tests/test_lstm.py                                                | test_lstm                                                                 |      1 |       0 |        1 |
| tests/test_mT.py                                                  | test_mT                                                                   |      1 |       0 |        1 |
| tests/test_mT.py                                                  | test_mT_noncontiguous                                                     |      1 |       0 |        1 |
| tests/test_mT.py                                                  | test_mT_shares_storage                                                    |      1 |       0 |        1 |
| tests/test_mT.py                                                  | test_mT_autograd                                                          |      1 |       0 |        1 |
| tests/test_mT.py                                                  | test_mT_rank1_raises                                                      |      1 |       0 |        1 |
| tests/test_masked_scatter_backward.py                             | test_accuracy_masked_scatter_backward                                     |      1 |       0 |        1 |
| tests/test_matmuladd.py                                           | test_matmuladd                                                            |      1 |       0 |        1 |
| tests/test_max_pool2d.py                                          | test_max_pool2d_with_indices                                              |      1 |       0 |        1 |
| tests/test_max_pool2d.py                                          | test_max_pool2d_backward                                                  |      1 |       0 |        1 |
| tests/test_max_pool2d.py                                          | test_max_pool2d_with_indices_backward                                     |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean                                                                 |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty                                                           |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty_explicit_dtype                                            |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty_rejects_non_floating_input                                |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_empty_rejects_non_floating_dtype                                |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim                                                             |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_empty                                                       |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_empty_explicit_dtype                                        |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_large_k                                                     |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_large_innerdim                                              |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward                                                        |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_keepdim_all_reduce                                     |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_backward                                                    |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_dim_backward_empty                                              |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_explicit_dtype                                         |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_use_gems                                               |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_no_grad_input                                          |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_cpu_keeps_native_path                                  |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_rejects_complex                                        |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_public_rejects_complex                                 |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_large_rows_grid_y                                      |      1 |       0 |        1 |
| tests/test_mean.py                                                | test_mean_backward_fp64_large_grad                                        |      1 |       0 |        1 |
| tests/test_mhc_ops.py                                             | test_mhc_post_vs_ref                                                      |      1 |       0 |        1 |
| tests/test_mhc_ops.py                                             | test_mhc_split_sinkhorn                                                   |      1 |       0 |        1 |
| tests/test_mhc_ops.py                                             | test_mhc_pre_vs_ref                                                       |      1 |       0 |        1 |
| tests/test_mhc_ops.py                                             | test_mhc_bwd_vs_ref                                                       |      1 |       0 |        1 |
| tests/test_mhc_ops.py                                             | test_hc_head_fused_kernel_vs_ref                                          |      1 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                                    | test_mkldnn_rnn_layer                                                     |      1 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                                    | test_mkldnn_rnn_layer_direct_wrapper                                      |      1 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                                    | test_mkldnn_rnn_layer_direct_backward                                     |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim                                                              |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_int_dtype                                                    |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_intlist_overload                                             |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_identity                                                     |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_result_aliases_input                                         |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_non_contiguous_input                                         |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_empty_tensor                                                 |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_autograd                                                     |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_out_of_range                                                 |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_destination_out_of_range                                     |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_length_mismatch                                              |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_repeated_axis                                                |      1 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_0d_out_of_range                                              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward                                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_empty_batch                           |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_noncontiguous                         |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_nan_and_inf                           |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_watchdog_path             |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_full_target               |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_duplicate                 |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_duplicate_tail            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_empty_prefix              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_bucket_boundaries         |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_many_rows_target_length_reduce        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_invalid_target_values_raise           |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_invalid_after_distant_sentinel_raises |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_invalid_target_metadata_raises        |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_invalid_input_shape_raises            |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_backward                              |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_backward_dtypes                       |      1 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_backward_single_kernel                |      1 |       0 |        1 |
| tests/test_nan_to_num_.py                                         | test_nan_to_num_                                                          |      1 |       0 |        1 |
| tests/test_nan_to_num_.py                                         | test_nan_to_num__low_precision                                            |      1 |       0 |        1 |
| TOTAL                                                             |                                                                           |    563 |      66 |      629 |
|                        filepath                         |                                 function                                 | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/test_narrow_copy.py                               | test_narrow_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                               | test_narrow_copy_negative_start                                          |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                               | test_narrow_copy_full_slice                                              |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                               | test_narrow_copy_1d                                                      |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                | test_nondefault_stream                                                   |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                | test_groupnorm_padded_batches                                            |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                | test_hw1_fixed_seed_fp64_derivative                                      |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                | test_hw1_nearly_constant_groups                                          |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                | test_disabled_outputs_launch_no_unused_kernel                            |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                             | test_neg_view_copy                                                       |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                             | test_neg_view_copy_value_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                             | test_neg_view_copy_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                             | test_neg_view_copy_out_value_ranges                                      |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                             | test_neg_view_copy_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                             | test_neg_view_copy_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                             | test_neg_view_copy_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                             | test_neg_view_copy_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                             | test_neg_view_copy_rejects_unsupported_dtypes                            |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                             | test_neg_view_copy_rejects_non_tensor                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                       | test_nested_sum_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                       | test_nested_sum_backward_edge                                            |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                       | test_nested_sum_backward_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer.py                   | test_nested_view_from_buffer                                             |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer.py                   | test_nested_view_from_buffer_aliasing                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer.py                   | test_nested_view_from_buffer_3d_components                               |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py          | test_new_zeros_with_same_feature_meta                                    |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py          | test_new_zeros_with_same_feature_meta_invalid_batch_dims                 |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_forward.py                          | test_nll_loss_forward                                                    |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                      | test_norm                                                                |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                      | test_norm_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                      | test_norm_scalaropt_dim                                                  |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_accuracy_not_equal                                                  |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_accuracy_not_equal_scalar                                           |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_not_equal_spec_float                                                |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_not_equal_spec_int                                                  |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_not_equal_spec_bool                                                 |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_not_equal_spec_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_not_equal_spec_identical                                            |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_not_equal_scalar_spec_float                                         |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_not_equal_scalar_spec_int                                           |      1 |      0 |       0 |        1 |
| tests/test_operator_discovery.py                        | test_benchmark_op_name_keeps_leading_underscore                          |      1 |      0 |       0 |        1 |
| tests/test_operator_discovery.py                        | test_operator_name_selects_tests                                         |      1 |      0 |       0 |        1 |
| tests/test_pack_padded_sequence.py                      | test_pack_padded_sequence                                                |      1 |      0 |       0 |        1 |
| tests/test_pack_padded_sequence.py                      | test_pack_padded_sequence_ragged_lengths                                 |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_registers_operators_to_torch_ops_namespace                          |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_idempotent_multiple_calls                                           |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_callable                                               |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_with_clamp_callable                                    |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_rms_norm_callable                                                   |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_dtypes                                                 |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_shapes                                                 |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse                                                            |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_rcond                                                      |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_batch_above_cuda_grid_y_limit                              |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_rcond_and_rank_deficiency                                  |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_nonfinite                                                  |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_invalid_input                                              |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_autograd                                                   |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_large_multitile_and_moore_penrose                          |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_non_diagonal_difficult_inputs                              |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                          | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                          | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                          | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                          | test_nondefault_stream                                                   |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                          | test_zero_gradient_ownership                                             |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                          | test_zero_gradient_is_dense_writable_and_fresh                           |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                          | test_input_value_mutation_does_not_invalidate_zero_derivative            |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                          | test_inference_has_no_backward_plan_or_saved_input                       |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                          | test_zero_backward_active_backend_stream                                 |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                       | test_pow_tensor_tensor                                                   |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                       | test_pow_tensor_tensor_                                                  |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                       | test_pow_tensor_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                       | test_pow_tensor_scalar_                                                  |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                       | test_pow_scalar                                                          |      1 |      0 |       0 |        1 |
| tests/test_quantile.py                                  | test_quantile                                                            |      1 |      0 |       0 |        1 |
| tests/test_quantile.py                                  | test_quantile_dim                                                        |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d                                                |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out                                            |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_padding_neutral                                |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_all_padding_window                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_non_contiguous                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_storage_offset                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_resizes_and_adopts_quant_params            |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_is_input                                   |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_rejects_mismatched_out                     |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_rejects_wrong_device                       |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_invalid_params                                 |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_invalid_shapes                                 |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_empty_batch                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_non_contiguous_input                           |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_quant_params                                   |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_unit_length                                    |      1 |      0 |       0 |        1 |
| tests/test_randn.py                                     | test_randn                                                               |      1 |      0 |       0 |        1 |
| tests/test_randn.py                                     | test_randn_large_output_offsets                                          |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_uses_flag_gems_view_path                                       |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_complex_view_semantics                                         |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_noncontiguous_complex_view                                     |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_non_complex_returns_input                                      |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_float8_returns_input                                           |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_autograd_view_relation                                         |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_conjugate_view_version_tracking                                |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_conjugate_nonleaf_inplace_view_replay                          |      1 |      0 |       0 |        1 |
| tests/test_reglu.py                                     | test_reglu                                                               |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat                                                              |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_zero_repeat                                         |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_single_kernel                                       |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy                                         |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_noncontiguous_input                     |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_storage_offset                          |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_independent_storage                     |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_zero_dim                                |      1 |      0 |       0 |        1 |
| tests/test_resolve_conj.py                              | test_resolve_conj                                                        |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell                                              |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_zero_sized                                   |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_invalid_input                                |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_complex_rejected                             |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_autograd_graph                               |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_keyword_arguments                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu                                                               |      1 |      0 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu_                                                              |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_runtime_tuple_keys_preserve_nested_abi_without_values               |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_do_not_keep_tensor_storage_alive                  |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_include_dtype_and_alignment                       |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_pointwise_schema_preserves_explicit_constexpr_arguments             |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps                           |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_all_negative_logits       |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_weights_match_output      |      1 |      0 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_forward                                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy                                                |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_noncontiguous_input                            |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_strided_input                                  |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_broadcast_input                                |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_storage_offset                                 |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_independent_storage                            |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_error_paths                                    |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                      | test_sign                                                                |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_                                                               |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                      | test_sign__noncontiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_special_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_out_noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_out_resizes_empty_tensor                                       |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_out_rejects_mismatched_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_empty                                                          |      1 |      0 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_rejects_complex                                                |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh                                                                |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh_large_values                                                   |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh_                                                               |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh_spec_float                                                     |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh_spec_int_promote                                               |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh__spec                                                          |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh_special_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh_scalar_params                                                  |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh_int_extreme_values                                             |      1 |      0 |       0 |        1 |
| tests/test_slow_conv2d_forward.py                       | test_slow_conv2d_forward                                                 |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d_backward.py            | test_slow_conv_transpose3d_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_softplus.py                                  | test_softplus                                                            |      1 |      0 |       0 |        1 |
| tests/test_softplus.py                                  | test_softplus_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_broadcast_to.py                       | test_sparse_broadcast_to_identity                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_broadcast_to.py                       | test_sparse_broadcast_to_prepend                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_broadcast_to.py                       | test_sparse_broadcast_to_expand_sparse_dim                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py           | test_sparse_compressed_tensor_unsafe                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py           | test_sparse_compressed_tensor_unsafe_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py           | test_sparse_compressed_tensor_unsafe_requires_layout                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py           | test_sparse_compressed_tensor_unsafe_skips_index_validation              |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                         | test_sparse_csr_tensor_explicit_size                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                         | test_sparse_csr_tensor_infer_size                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                         | test_sparse_csr_tensor_infer_size_trailing_empty_columns                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                         | test_sparse_csr_tensor_aliases_values                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                         | test_sparse_csr_tensor_rejects_dtype_mismatch                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                         | test_sparse_csr_tensor_autograd_flows_into_values                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                         | test_sparse_csr_tensor_infer_size_scans_past_the_grid_cap                |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                         | test_sparse_csr_tensor_infer_size_falls_back_on_unreducible_inputs       |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__identity                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__sparse_dims_grow                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__hybrid_sparse_dims_grow                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow_complex                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__empty_reinterpret                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__non_empty_rejects                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__rejects_non_coo                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul                                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul_structure_and_zeros                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul_out                                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul_rejects_shape_mismatch                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul_rejects_dtype_mismatch                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul_rejects_dense_operand                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_dispatch_reaches_gems_impl                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul_backward_partial_requires_grad                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul_backward_uses_custom_node                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_coalesced_backward_mask_with_strided_storage                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul_backward_through_to_dense                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul_backward_structural_zeros                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                      | test_sparse_sparse_matmul_backward_coalesced_strided_grad                |      1 |      0 |       0 |        1 |
| tests/test_special_bessel_y0.py                         | test_special_bessel_y0                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_bessel_y0.py                         | test_special_bessel_y0_small_int                                         |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                              | test_special_erfc                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                              | test_special_erfc_small_int                                              |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                              | test_erfc                                                                |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                              | test_erfc_                                                               |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                              | test_erfc_byte                                                           |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                              | test_erfc_int_rejects_inplace                                            |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                              | test_erfc_value_ranges                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                              | test_erfc_params                                                         |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                              | test_erfc_broadcast                                                      |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                              | test_erfc_byte_int_dtype_edges                                           |      1 |      0 |       0 |        1 |
| tests/test_special_erfc.py                              | test_erfc_special_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py             | test_special_hermite_polynomial_he                                       |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py             | test_special_hermite_polynomial_he_scalar_x                              |      1 |      0 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py             | test_special_hermite_polynomial_he_scalar_scalar                         |      1 |      0 |       0 |        1 |
| tests/test_special_log_ndtr.py                          | test_special_log_ndtr                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_ndtr.py                              | test_special_ndtr                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py    | test_special_shifted_chebyshev_polynomial_v                              |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py    | test_special_shifted_chebyshev_polynomial_v_scalar_n                     |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py    | test_special_shifted_chebyshev_polynomial_v_out_of_range_tensor          |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py    | test_special_shifted_chebyshev_polynomial_v_out_of_range_scalar          |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                             | test_special_xlogy                                                       |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                             | test_special_xlogy_                                                      |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                             | test_special_xlogy_tensor_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_special_xlogy.py                             | test_special_xlogy_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_square.py                                    | test_square                                                              |      1 |      0 |       0 |        1 |
| tests/test_square.py                                    | test_square_                                                             |      1 |      0 |       0 |        1 |
| tests/test_square.py                                    | test_square_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma                                                      |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_statistics                                           |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_randomness                                           |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_tiny_alpha                                           |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_generator_reproducible                               |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_rejects_non_floating                                 |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_rejects_float64                                      |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_generator_advances_state                             |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_native_autograd_contract                             |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_enters_custom_function                      |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_noncontiguous_and_expanded_grad             |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_small_alpha_taylor_branch                   |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_large_alpha                                 |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_empty_and_scalar                            |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_needs_input_grad                            |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_matches_fused_grad                          |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_first_order_only                            |      1 |      0 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_alpha                                                  |      1 |      0 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_needs_input_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_real_scalar                                            |      1 |      0 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_complex_tensor_tensor                                  |      1 |      0 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_complex_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_complex_conjugate_semantics                            |      1 |      0 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_registered_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_cpu_isolation_while_enabled                            |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims                                                            |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_negative_dims                                              |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_scalar_and_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_storage_offset_preserved                                   |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_shares_storage                                             |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_autograd                                                   |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_invalid_dims                                               |      1 |      0 |       0 |        1 |
| tests/test_tan.py                                       | test_tan                                                                 |      1 |      0 |       0 |        1 |
| tests/test_tan.py                                       | test_tan_                                                                |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward                              |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_optional_grads               |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_noncontiguous                |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_empty                        |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_special_values               |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_is_differentiable            |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_invalid_shape                |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_all_grads_none_short_circuit |      1 |      0 |       0 |        1 |
| tests/test_threshold_backward_.py                       | test_threshold_backward_                                                 |      1 |      0 |       0 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_w8a16_fp8                                                      |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices                                                        |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices                                                        |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_default_options                                        |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_default_options                                        |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_sparse_int64_extremes                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_sparse_int64_extremes                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_far_offset_fast_paths                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_far_offset_fast_paths                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_int32_emitted_value_boundary                           |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_int32_emitted_value_boundary                           |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_rejects_unrepresentable_int32_value                    |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_rejects_unrepresentable_int32_value                    |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_invalid_arguments                                      |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_invalid_arguments                                      |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_rejects_size_overflow                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_rejects_size_overflow                                  |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_rejects_allocation_size_overflow                       |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_rejects_allocation_size_overflow                       |      1 |      0 |       0 |        1 |
| tests/test_triu.py                                      | test_triu                                                                |      1 |      0 |       0 |        1 |
| tests/test_triu.py                                      | test_triu_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_triu.py                                      | test_triu_                                                               |      1 |      0 |       0 |        1 |
| tests/test_triu.py                                      | test_triu_inplace_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                   | test_unflatten_dense_tensors                                             |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                   | test_unflatten_dense_tensors_metadata                                    |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                   | test_unflatten_dense_tensors_strided_flat                                |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py                   | test_unflatten_dense_tensors_exceeds_flat                                |      1 |      0 |       0 |        1 |
| tests/test_unique_consecutive.py                        | test_accuracy_unique_consecutive                                         |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate.py        | test_unsafe_masked_index_put_accumulate                                  |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa_backward.py           | test_upsample_bilinear2d_aa_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_contiguous                   |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_channels_last_tiles                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_strided_tiles                           |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_cpu_legacy_reference                    |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_native_device_scales                    |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_scale_contract                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_scale_contract               |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_resize                       |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_mismatch                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_invalid                                 |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_requires_positive_scales                |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_deterministic                           |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_accumulates_fp32                        |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_preserves_fp64                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_uint8                                   |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_int64_address                           |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward_uint8                             |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward_noncontiguous                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward_grad_input                        |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py           | test_validate_sparse_csc_tensor_args                                     |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py           | test_validate_sparse_csc_tensor_args_invalid_indices                     |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py           | test_validate_sparse_csc_tensor_args_invalid_metadata                    |      1 |      0 |       0 |        1 |
| tests/test_vdot.py                                      | test_vdot                                                                |      1 |      0 |       0 |        1 |
| tests/test_weight_int4pack_mm.py                        | test_weight_int4pack_mm                                                  |      1 |      0 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                    | test_wrapped_linear_prepack                                              |      1 |      0 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                    | test_wrapped_linear_prepack_rounds_ties_to_even_and_clamps               |      1 |      0 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                    | test_wrapped_linear_prepack_rejects_invalid_shapes                       |      1 |      0 |       0 |        1 |
| tests/test_zeros.py                                     | test_zeros                                                               |      1 |      0 |       0 |        1 |
| tests/test_zeros.py                                     | test_zero_launch_grid_capped_at_program_limit                            |      1 |      0 |       0 |        1 |
| tests/test_zeros.py                                     | test_zero_capped_grid_covers_all_tiles                                   |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_not_equal_spec_fp8                                                  |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_negative_nonsquare        |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_kunlunxin_flash_negative_tail                                       |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__preserves_view_storage                                        |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__all_16bit_values                                              |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__fp32_wave_storage                                             |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__sparse_matrix_window                                          |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__small_bf16_encodings                                          |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__leaf_rejected_before_write                                    |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__protected_view                                                |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__nonleaf_view_gradient                                         |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__direct_autograd                                               |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__dual_view                                                     |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__direct_boundaries                                             |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__inference_guard                                               |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__persistent_offset                                             |      0 |      0 |       1 |        1 |
| tests/test_sign.py                                      | test_sign__aligned_pipeline_tail                                         |      0 |      0 |       1 |        1 |
| tests/test_sinh.py                                      | test_sinh_spec_fp8                                                       |      0 |      0 |       1 |        1 |
| tests/test_special_bessel_y0.py                         | test_special_bessel_y0_rejects_fp8                                       |      0 |      0 |       1 |        1 |
| tests/test_special_erfc.py                              | test_special_erfc_float8                                                 |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_w8a16_fp8_grouped_scale_nvidia                                 |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_w8a16_fp8_row_scale                                            |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_edges                                                      |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_all_encodings                                              |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_empty                                                      |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_strides_graph_and_ties                                     |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_validation                                                 |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_partition_tails                                            |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_single_group_scales                                        |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_ascend                                                     |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_edges_ascend                                               |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_maximum_row_ascend                                         |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_all_finite_encodings_ascend                                |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_graph_replay_changed_inputs_ascend                         |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_large_cutoff_ties_and_zero_scale_ascend                    |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_unaligned_storage_and_current_stream_ascend                |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_large_k_ascend                                             |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_over_sort_capacity_ascend                                  |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_output_dtype_and_strides_ascend                            |      0 |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_iluvatar_rejects_fp64                   |      0 |      0 |       1 |        1 |
| tests/test_zeros.py                                     | test_zero_inplace_boundaries_exact                                       |      0 |      0 |       1 |        1 |
| tests/test_zeros.py                                     | test_zero_overwrites_special_values_exact                                |      0 |      0 |       1 |        1 |
| tests/test_zeros.py                                     | test_zero_noncontiguous_storage_exact                                    |      0 |      0 |       1 |        1 |
| tests/test_zeros.py                                     | test_zero_repeated_calls_exact                                           |      0 |      0 |       1 |        1 |
| tests/test_zeros.py                                     | test_zeros_factory_poisoned_allocation_exact                             |      0 |      0 |       1 |        1 |
| tests/test_zeros.py                                     | test_zero_launch_core_dim_limit                                          |      0 |      0 |       1 |        1 |
| tests/test_zeros.py                                     | test_zero_real_large_input_exact                                         |      0 |      0 |       1 |        1 |
| tests/test_zeros.py                                     | test_zero_capped_grid_covers_all_tiles_exact                             |      0 |      0 |       1 |        1 |
| tests/test_zeros.py                                     | test_zeros_factory_capped_grid_exact                                     |      0 |      0 |       1 |        1 |
| tests/test_not_equal.py                                 | test_not_equal_strided_tensor_and_scalar                                 |      0 |      1 |       0 |        1 |
| TOTAL                                                   |                                                                          |    344 |      1 |      49 |      394 |
