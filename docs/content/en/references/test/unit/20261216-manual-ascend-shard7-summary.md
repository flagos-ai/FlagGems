|                                filepath                                |                                 function                                 | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_prune_keywords.py                                  | tests/ppu/test_gemm_prune_keywords.py                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_training_cli_requires_config_and_variant                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_training_cli_rejects_unsafe_variant                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_training_cli_rejects_negative_progress_interval                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_status_and_disabled_progress_have_explicit_output_contract          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_training_rejects_same_platform_with_different_architectures         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_training_exports_platform_identity_and_retained_architecture        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_routed_training_separates_model_dtype_groups                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_routed_training_excludes_unsupported_rows                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_routed_training_does_not_export_empty_or_failed_collection          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_collection_rows_are_flattened_to_streaming_training_jsonl           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_mul_collection_rows_reuse_derived_variant_inputs                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_collection_failure_uses_workload_not_model_input_dimensions         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_collection_failure_reports_missing_workload_dimensions              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_generic_config_timing_serialization_uses_triton_quantile_order      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_generic_config_progress_interval_handles_environment_values         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_worker_log_forwarding_buffers_partial_lines                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                                  | test_worker_environment_contains_device_and_database_overrides           |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                            | test_scaled_mm_v2                                                        |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                            | test_scaled_mm_v2_bias                                                   |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                            | test_scaled_mm_v2_vs_torch                                               |      0 |      0 |       1 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_fused_kernel_count                                    |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                                    | test_angle_backward_complex                                              |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                                    | test_angle_backward_zero_and_axes                                        |      0 |      0 |       1 |        1 |
| tests/test_angle.py                                                    | test_angle_backward_single_kernel                                        |      0 |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_float8_byte_path                           |      0 |      0 |       1 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_float8_byte_path                       |      0 |      0 |       1 |        1 |
| tests/test_cast_Short.py                                               | test_cast_Short_strided                                                  |      0 |      0 |       1 |        1 |
| tests/test_embedding_sparse_backward.py                                | test_embedding_sparse_backward                                           |      0 |      0 |       1 |        1 |
| tests/test_exponential_.py                                             | test_exponential_race_matches_categorical                                |      0 |      0 |       1 |        1 |
| tests/test_flipud.py                                                   | test_accuracy_flipud_complex                                             |      0 |      0 |       1 |        1 |
| tests/test_flipud.py                                                   | test_accuracy_flipud_noncontiguous                                       |      0 |      0 |       1 |        1 |
| tests/test_full.py                                                     | test_full_float64_preserves_scalar_bits                                  |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_bin_edge_precision                     |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_zero_total                     |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_signed_weights                 |      0 |      0 |       1 |        1 |
| tests/test_kernel_utils.py                                             | test_prepared_launch_reuses_code_on_current_stream                       |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_underdetermined_blocked_fp64                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_tall_blocked_fp64                                      |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_fp64                                                   |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_complex_fallback                                       |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_square_wy_fp64                                         |      0 |      0 |       1 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_complex                                               |      0 |      0 |       1 |        1 |
| tests/test_lt_.py                                                      | test_lt__float8                                                          |      0 |      0 |       1 |        1 |
| tests/test_lt_.py                                                      | test_lt_scalar__float8                                                   |      0 |      0 |       1 |        1 |
| tests/test_lt_.py                                                      | test_lt_float8_out_of_place_reference                                    |      0 |      0 |       1 |        1 |
| tests/test_metax_index_offset.py                                       | test_metax_index_large_state_stride                                      |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_rnn_layer.py                                         | test_mkldnn_rnn_layer                                                    |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_rnn_layer.py                                         | test_mkldnn_rnn_layer_direct_wrapper                                     |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_rnn_layer.py                                         | test_mkldnn_rnn_layer_direct_backward                                    |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                               | test_nondefault_stream                                                   |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                               | test_hw1_fixed_seed_fp64_derivative                                      |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                               | test_hw1_nearly_constant_groups                                          |      0 |      0 |       1 |        1 |
| tests/test_norm_backward.py                                            | test_nondefault_stream                                                   |      0 |      0 |       1 |        1 |
| tests/test_poisson_backward.py                                         | test_nondefault_stream                                                   |      0 |      0 |       1 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_single_kernel                                   |      0 |      0 |       1 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_complex_rejected                             |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train                                              |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train                                      |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides                                     |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides                             |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_multi_device_ascend                  |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor                                                 |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_nan_inf                                         |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_sorter                                          |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_noncontiguous                                   |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar                                                 |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_out                                             |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar_out                                             |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_byte_boundaries                                        |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar_byte_boundaries                                 |      0 |      0 |       1 |        1 |
| tests/test_softplus_backward.py                                        | test_backward_input_device_guard                                         |      0 |      0 |       1 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_float8                                                |      0 |      0 |       1 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_small_values                                          |      0 |      0 |       1 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                          | test_reference_is_timed_on_both_sides                                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                          | test_missing_reference_is_an_error                                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                          | test_custom_execution_must_explicitly_support_contract                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                          | test_candidate_timer_cannot_be_omitted                                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                          | test_timer_must_actually_invoke_reference                                |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_transposed_and_expanded                         |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_levels                                          |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_mutation_through_view                           |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_dispatch_stability                              |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_inference_tensor                                |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_scalar_and_empty                                |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_dtype_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos                                                                |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_list_output_size                                |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_edge_cases                                      |      1 |      0 |       0 |        1 |
| tests/test_add_rms_norm.py                                             | test_add_rms_norm                                                        |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                                    | test_addmv                                                               |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                                    | test_addmv_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all                                                                 |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_dim                                                             |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_dims                                                            |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_reduction_limits                                                |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_scalar_and_tail_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_grid_stride_accuracy                                            |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_stage_one_every_tile_accuracy                                   |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_stage_two_multitile_accuracy                                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_real_core_dim_and_ub_limits                                     |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_noncontiguous_accuracy                                          |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_empty_identity_without_launch                                   |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_floating_truth_accuracy                                         |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_dim_and_dims_exact_accuracy                                     |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_dim_nested_loops_accuracy                                       |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_dim_tail_masks_review                                           |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                                    | test_angle                                                               |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                                    | test_angle_backward_real                                                 |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                                    | test_angle_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_angle.py                                                    | test_angle_backward_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                                  | test_arcsinh                                                             |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                                  | test_arcsinh_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy                                            |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_default_storage_offset                     |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_resizes                                |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_aliases_input                          |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                  |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_complex                                         |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_zero_dim                                        |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_one_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_two_dim_identity                                |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_high_rank_identity                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_alias_semantics                                 |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_dtype_neutrality                                |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_zero_sized                                      |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_dispatch_stability                              |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py                                | test_batch_norm_backward_elemt                                           |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_                                                          |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_various_p                                                 |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli                                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar_tensor.py                                | test_bitwise_and_scalar_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                                      | test_bitwise_right_shift                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                                      | test_bitwise_right_shift_                                                |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                                | test_bucketize                                                           |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                                | test_bucketize_right                                                     |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                                | test_bucketize_int32                                                     |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                                | test_bucketize_boundary_cases                                            |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                                | test_bucketize_noncontiguous_input                                       |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                               | test_cast_Short                                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                               | test_cast_Short_complex_real_component                                   |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul                                                        |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_non_contiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_nan_inf                                                |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_empty_list                                     |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_non_tensor                                     |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_1d_matrix                                      |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_3d_tensor                                      |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_mismatched_dims                                |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_rejects_int_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                             | test_chain_matmul_out_rejects_wrong_dtype                                |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                                | test_clamp_min                                                           |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                                | test_clamp_min_                                                          |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_csr                                            |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_bsr                                            |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_mutation_through_view                          |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_unsupported_layouts                            |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_dispatch_stability                             |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_dispatch_sentinel                              |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_int32_indices                                  |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_batched                                        |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_empty_csr                                      |      1 |      0 |       0 |        1 |
| tests/test_conj_physical_.py                                           | test_conj_physical_                                                      |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d.py                                         | test_conv_depthwise3d                                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution                                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_empty_batch                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_noncontiguous_input                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_noncontiguous_weight                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_spatial_rank                                            |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_depthwise                                               |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_transposed                                              |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_bias_is_optional                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_groups                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_input_channel_mismatch                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_groups_do_not_divide_channels                           |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_empty_weight                                            |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_bias_shape_mismatch                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_rank_mismatch                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_stride                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_dilation                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_negative_padding                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_output_padding_too_large                                |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_kernel_larger_than_padded_input                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_dilated_kernel_larger_than_input                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_rejects_complex                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_autograd_input_is_detached                              |      1 |      0 |       0 |        1 |
| tests/test_copysign_.py                                                | test_copysign_                                                           |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_cross_attention_matches_reference                                   |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_cross_attention_mask_contract                                       |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_fully_masked_rows_are_exact_zero                                    |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_noncontiguous_qkv_and_mask                                          |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_cross_attention_validation_contract                                 |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_head_dimension_upper_bound                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                               | test_cudnn_convolution_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                               | test_cudnn_convolution_backward_shape_and_dtype                          |      1 |      0 |       0 |        1 |
| tests/test_cumsum_.py                                                  | test_cumsum_                                                             |      1 |      0 |       0 |        1 |
| tests/test_dgeglu.py                                                   | test_dgeglu                                                              |      1 |      0 |       0 |        1 |
| tests/test_digmma.py                                                   | test_digamma_                                                            |      1 |      0 |       0 |        1 |
| tests/test_dot.py                                                      | test_dot                                                                 |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_portable_abi                             |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_preserves_nibble_bytes_and_segment_order |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_noncontiguous_inputs                     |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_zero_out_features                        |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_rejects_invalid_contract                 |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_rejects_device_mismatch                  |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                                      | test_special_erf                                                         |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                                      | test_erf                                                                 |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                                      | test_erf_                                                                |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_                                                        |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_fast                                                    |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_backward_                                               |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_inplace_version                                         |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_lower_tail                                              |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_no_repeated_blocks                                      |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_far_left_tail                                           |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_consecutive_calls_advance_generator                     |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_accuracy_fake_quantize_per_tensor_affine                            |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_accuracy_fake_quantize_per_tensor_affine_tensor_qparams             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_accuracy_fake_quantize_per_tensor_affine_half_to_even               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_accuracy_fake_quantize_per_tensor_affine_noncontiguous              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_accuracy_fake_quantize_per_tensor_affine_empty                      |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_fake_quantize_per_tensor_affine_invalid_qparams                     |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_accuracy_fill_diagonal_                                             |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_accuracy_fill_diagonal__wrap                                        |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_accuracy_fill_diagonal__noncontiguous                               |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_fill_diagonal__wrap_rejects_out_of_bounds_strided_view              |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_accuracy_fill_diagonal__non_float                                   |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_fill_diagonal__rejects_tensors_with_fewer_than_two_dims             |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_fill_diagonal__rejects_unequal_higher_dimensions                    |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                                   | test_accuracy_flipud                                                     |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                                   | test_accuracy_flipud_non_float                                           |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                                   | test_accuracy_flipud_low_precision                                       |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                                   | test_accuracy_flipud_autograd                                            |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                                   | test_flipud_rejects_zero_dimensional_input                               |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                                   | test_accuracy_flipud_range                                               |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                                   | test_accuracy_flipud_identity_layout                                     |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                                   | test_accuracy_flipud_range_noncontiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_sign_special_values.py                              | test_sign_special_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_full.py                                                     | test_full                                                                |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py              | test_q_path                                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py              | test_kv_path                                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py              | test_combined                                                            |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_float                                        |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_duplicate                                    |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_int                                          |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_edge                                         |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_negative_dim                                 |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_scalar                                       |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_scalar_paths                                 |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal                                                       |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar_byte                                           |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_                                                      |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__byte                                                 |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__byte_scalar                                          |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar_                                               |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__byte                                          |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__float_range                                          |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_range                                            |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__float_scalar_params                                  |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_scalar_params                                    |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__same_value_extremes                                  |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__float_range                                   |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__int_range                                     |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_scalar_float_wrap                                |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                                      | test_gru                                                                 |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                                      | test_gru_data                                                            |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid_                                                        |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid__non_contiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid__special_values                                         |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid                                                         |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_same_tensors                                |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_tensors_same_shape                |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_view_of_same_storage                        |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_as_strided_views                            |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_dtypes                            |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_shapes_different_storages         |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_empty_tensors                               |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_chunk_views                                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_dtype_sweep                                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_dispatch_stability                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors                                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_weighted                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_weighted                       |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_non_uniform_bins                       |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins_multidim                     |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins_density_weighted             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_higher_dim_input                       |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_outliers                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_boundary_edges                         |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_dims                                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_weighted                           |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_weight_dtype_mismatch                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_resize                             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_dtype_mismatch                     |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_non_contiguous                     |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                                     | test_iand                                                                |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                                     | test_iand_scalar_int                                                     |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                                     | test_iand_scalar_bool                                                    |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                                   | test_im2col                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                             | test_index_select                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                             | test_index_select_non_contiguous_index                                   |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                             | test_index_select_empty_index_and_empty_input                            |      1 |      0 |       0 |        1 |
| tests/test_ior_scalar.py                                               | test_ior_scalar                                                          |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                                     | test_accuracy_isin                                                       |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                                     | test_accuracy_isin_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                                     | test_accuracy_isin_tensor_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                             | test_copy_logical_layout                                                 |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                             | test_copy_dtype_and_invalid_reshape                                      |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                             | test_prepared_launch_uses_public_api_and_fresh_arguments                 |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                             | test_shared_index_modes                                                  |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                             | test_shared_index_clamps_before_negative_wrap                            |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                             | test_saved_tensor_packing_keeps_tensor_identity                          |      1 |      0 |       0 |        1 |
| tests/test_kernel_utils.py                                             | test_shared_index_accepts_boolean_and_integer_masks                      |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu_backward_.py                                     | test_leaky_relu_backward_                                                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_generic_and_cached_binding_agree                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_current_tensors_and_unspecialized_values_are_not_frozen             |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_defaults_and_explicit_keyword_values_share_correct_plan             |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_unspecialized_integer_width_matches_generic                         |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_cached_binding_preserves_backend_tensor_specialization              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_custom_constexpr_uses_generic_fallback                              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_hooks_receive_current_arguments                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_replaced_kernel_cache_entry_refreshes_launch_constants              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_launch_plan_does_not_retain_input_tensors                           |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_offline_benchmark_clear_also_releases_launch_plans                  |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_cached_binding_requires_explicit_opt_in                             |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_unsupported_triton_uses_generic_binding                             |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_disabled_binding_does_not_enter_fast_path                           |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_cold_launch_uses_generic_path                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_cached_binding_preserves_custom_specialization_key                  |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_binding_plans_are_scoped_to_device                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                                  | test_mode_change_clears_cached_binding_plans                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                               | test_linalg_det_random                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                               | test_linalg_det_random_batch                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                               | test_linalg_det_positive_definite                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                               | test_linalg_det_negative_determinant                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                               | test_linalg_det_diagonal                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                               | test_linalg_det_singular                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                               | test_linalg_det_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                               | test_linalg_det_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                               | test_linalg_det_errors                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                               | test_linalg_det_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                               | test_linalg_det_out_errors                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_gems_path_active                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_vector                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_matrix                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_batched                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_underdetermined                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_underdetermined_blocked                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_underdetermined_matrix                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_tall_monolithic_edge                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_tall_blocked                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_rank_deficient                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_near_singular                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_driver_rejected                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_degenerate                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_square_wy                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                             | test_linalg_lstsq_underdetermined_wy                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_2d                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_3d                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_zero_sized                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_mixed_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_grad                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_double_grad                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_vecdot.py                                            | test_linalg_vecdot                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_vecdot.py                                            | test_linalg_vecdot_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_                                                                |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_large_inplace                                                   |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_noncontiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_unsupported_dtype_raises                                        |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                             | test_log_sigmoid_forward_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                             | test_log_sigmoid_forward_backward_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                             | test_log_sigmoid_forward_backward_special_values                         |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                             | test_log_sigmoid_forward_backward_outputs                                |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward_backward.py                             | test_log_sigmoid_forward_backward_reused_graph_unaligned_gradient        |      1 |      0 |       0 |        1 |
| tests/test_logical_xor.py                                              | test_logical_xor                                                         |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                                      | test_lt_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                                      | test_lt_scalar_                                                          |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                                      | test_lt__value_ranges                                                    |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                                      | test_lt_scalar__value_ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter_backward.py                                  | test_accuracy_masked_scatter_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter_backward.py                                  | test_accuracy_masked_scatter_backward_persistent                         |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                               | test_linalg_matrix_exp                                                   |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                               | test_linalg_matrix_exp_batch                                             |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                               | test_linalg_matrix_exp_identity                                          |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                               | test_linalg_matrix_exp_zero                                              |      1 |      0 |       0 |        1 |
| tests/test_mse_loss.py                                                 | test_mse_loss                                                            |      1 |      0 |       0 |        1 |
| tests/test_mvlgamma_.py                                                | test_special_multigammaln                                                |      1 |      0 |       0 |        1 |
| tests/test_mvlgamma_.py                                                | test_mvlgamma_                                                           |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                               | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                               | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                               | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                               | test_groupnorm_padded_batches                                            |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                               | test_disabled_outputs_launch_no_unused_kernel                            |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                                | test_nested_from_padded_tensor_3d                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                                | test_nested_from_padded_tensor_2d                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                                | test_nested_from_padded_tensor_sum_s                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                                | test_nested_from_padded_tensor_cache_invalidation                        |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                                | test_nested_from_padded_tensor_ragged_idx                                |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                                | test_nested_from_padded_tensor_backward_3d                               |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                                | test_nested_from_padded_tensor_backward_zero_length                      |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                                | test_nested_from_padded_tensor_backward_ragged_idx                       |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                                | test_nested_from_padded_tensor_backward_needs_input_grad                 |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                                  | test_nested_view_from_jagged_basic                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                                  | test_nested_view_from_jagged_batch_sizes                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                                  | test_nested_view_from_jagged_with_lengths                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                                  | test_nested_view_from_jagged_minmax_seqlen                               |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                                  | test_nested_view_from_jagged_ragged_idx                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                                  | test_nested_view_from_jagged_int32_offsets                               |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward.py                                       | test_nll_loss2d_forward                                                  |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                            | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                            | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                            | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                            | test_optional_and_fractional_norm                                        |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                            | test_inference_and_training_share_forward_reduction                      |      1 |      0 |       0 |        1 |
| tests/test_nuclear_norm.py                                             | test_nuclear_norm                                                        |      1 |      0 |       0 |        1 |
| tests/test_nuclear_norm.py                                             | test_nuclear_norm_batch                                                  |      1 |      0 |       0 |        1 |
| tests/test_nuclear_norm.py                                             | test_nuclear_norm_non_contiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_pad.py                                                      | test_pad                                                                 |      1 |      0 |       0 |        1 |
| tests/test_patch_util.py                                               | test_vllm_extension_legacy_and_stable_abi_fallback                       |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_gradient_ownership                                             |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_gradient_is_dense_writable_and_fresh                           |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_input_value_mutation_does_not_invalidate_zero_derivative            |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_inference_has_no_backward_plan_or_saved_input                       |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_backward_active_backend_stream                                 |      1 |      0 |       0 |        1 |
| tests/test_rand_like.py                                                | test_rand_like                                                           |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_dispatch_and_autograd                                    |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal                                                          |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_                                                         |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_functional                                      |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu                                                                |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_                                                               |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                               | test_replication_pad2d_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                               | test_replication_pad2d_backward_grad_input                               |      1 |      0 |       0 |        1 |
| tests/test_resolve_conj.py                                             | test_resolve_conj                                                        |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell                                              |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_zero_sized                                   |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_invalid_input                                |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_autograd_graph                               |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_keyword_arguments                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval                                               |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval                                       |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_sampling                                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_sampling                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_generator                                          |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_generator                                  |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval_is_side_effect_free                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_is_side_effect_free                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_aliasing                                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_aliasing                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_empty                                      |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_non_contiguous                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_invalid_args                                       |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_invalid_args                               |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_ascend                                       |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_ascend                               |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides_ascend                              |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides_ascend                      |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_stream_advances_ascend               |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_high_seed_ascend                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_replay_consistent_ascend              |      1 |      0 |       0 |        1 |
| tests/test_rwkv_mm_sparsity.py                                         | test_rwkv_mmsparsity                                                     |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward            |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward_mask       |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_c_contiguous_stride_normal                                          |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_c_contiguous_stride_with_zero_size                                  |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_f_contiguous_stride_normal                                          |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_f_contiguous_stride_with_zero_size                                  |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_ordered_stride_normal                                               |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_ordered_stride_with_zero_size                                       |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_stride_order                                                        |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_all_the_same_shape_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_all_the_same_shape1                                                 |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_all_the_same_shape2                                                 |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_all_the_same_stride_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_all_the_same_stride1                                                |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_all_the_same_stride2                                                |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_all_c_contiguous_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_all_c_contiguous1                                                   |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_heuristics_for_tile_size                                            |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_heuristics_for_num_warps                                            |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_compute_stride_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_compute_stride_transposed_is_not_viewable                           |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_compute_stride_keeps_transposed_layout                              |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_compute_stride_unit_dims_any_stride                                 |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_compute_stride_scalar_and_empty                                     |      1 |      0 |       0 |        1 |
| tests/test_shape_utils.py                                              | test_compute_stride_matches_torch_view                                   |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                                     | test_sinh                                                                |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                                     | test_sinh_large_values                                                   |      1 |      0 |       0 |        1 |
| tests/test_sinh.py                                                     | test_sinh_                                                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose2d.py                                    | test_slow_conv_transpose2d                                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose2d.py                                    | test_slow_conv_transpose2d_out_variant                                   |      1 |      0 |       0 |        1 |
| tests/test_softplus_backward.py                                        | test_vjp                                                                 |      1 |      0 |       0 |        1 |
| tests/test_softplus_backward.py                                        | test_softplus_parameters                                                 |      1 |      0 |       0 |        1 |
| tests/test_softplus_backward.py                                        | test_backward_mixed_dtype_contract                                       |      1 |      0 |       0 |        1 |
| tests/test_softplus_backward.py                                        | test_backward_integral_promotion                                         |      1 |      0 |       0 |        1 |
| tests/test_softplus_backward.py                                        | test_backward_scalar_precision                                           |      1 |      0 |       0 |        1 |
| tests/test_softplus_backward.py                                        | test_registered_forward_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_softplus_backward.py                                        | test_registered_backward_schema                                          |      1 |      0 |       0 |        1 |
| tests/test_softplus_backward.py                                        | test_out_partial_overlap                                                 |      1 |      0 |       0 |        1 |
| tests/test_softplus_backward.py                                        | test_pointwise_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_softplus_backward.py                                        | test_native_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                                 | test_sparse_compressed_tensor_explicit_size                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                                 | test_sparse_compressed_tensor_infer_size                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                                 | test_sparse_compressed_tensor_rejects_bad_layout                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                                 | test_sparse_compressed_tensor_infer_size_scans_past_the_grid_cap         |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                                 | test_sparse_resize_and_clear_nonempty                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                                 | test_sparse_resize_and_clear_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                                 | test_sparse_resize_and_clear_hybrid_input                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                                 | test_sparse_resize_and_clear_uncoalesced_input                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                                 | test_sparse_resize_and_clear_keeps_old_buffers_intact                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                                 | test_sparse_resize_and_clear_size_mismatch_raises                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                                 | test_sparse_resize_and_clear_non_coo_rejected                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                                 | test_sparse_resize_and_clear_leaf_requires_grad_rejected                 |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py                           | test_special_chebyshev_polynomial_t                                      |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py                           | test_special_chebyshev_polynomial_t_out_of_domain                        |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py                           | test_special_chebyshev_polynomial_t_degrees                              |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py                           | test_special_chebyshev_polynomial_t_tensor_degree                        |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py                           | test_special_chebyshev_polynomial_t_out                                  |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py                           | test_special_chebyshev_polynomial_t_rejects_unsupported_dtype            |      1 |      0 |       0 |        1 |
| tests/test_special_gammaln.py                                          | test_special_gammaln                                                     |      1 |      0 |       0 |        1 |
| tests/test_special_gammaln.py                                          | test_special_gammaln_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_gammaln.py                                          | test_special_gammaln_edge_cases                                          |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p                                                       |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_non_tensor                                            |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_negative                                              |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_nan_inf                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar_backward.py                                    | test_linalg_polar_backward                                               |      0 |      1 |       0 |        1 |
| tests/test_linalg_polar_backward.py                                    | test_linalg_polar_backward_partial_outputs                               |      0 |      1 |       0 |        1 |
| tests/test_linalg_polar_backward.py                                    | test_linalg_polar_backward_noncontiguous                                 |      0 |      1 |       0 |        1 |
| tests/test_linalg_polar_backward.py                                    | test_linalg_polar_backward_loss                                          |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                          |    484 |      4 |      74 |      562 |
|                       filepath                       |                                 function                                 | passed | failed | SUBTOTAL |
| ---------------------------------------------------- | ------------------------------------------------------------------------ | -----: | -----: | -------: |
| tests/test_special_ndtr.py                           | test_special_ndtr                                                        |      1 |      0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward                                            |      1 |      0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_edge                                       |      1 |      0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_non_contiguous                             |      1 |      0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_scalar                                     |      1 |      0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_needs_input_grad                           |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze_                                                            |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze__int_dtypes                                                 |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze__non_contiguous                                             |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze__expanded_stride_zero                                       |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze__storage_offset                                             |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze__rejects_out_of_range_dim                                   |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze__rejects_out_of_range_dims                                  |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze__rejects_duplicate_dims                                     |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze__rejects_inplace_on_grad_leaf                               |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze__backward                                                   |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze__dim                                                        |      1 |      0 |        1 |
| tests/test_squeeze_.py                               | test_squeeze__dims                                                       |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum                                                                 |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_full_reduction_fp16_partial_overflow                        |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_large_ascend_reduction_tile                                     |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_ascend_grid_stride                                              |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim                                                             |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_out                                                         |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_out                                                             |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_launch_grid_limit                                               |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_empty_output_does_not_launch                                |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_real_core_dim_limit                                         |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_forced_grid_stride                                          |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_grid_stride_noncontiguous_dtype                             |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_broadcast_gradient_core_dim                                 |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_full_reduction_forced_grid_stride                               |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_empty_review                                                |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_empty_review                                                    |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_out_noncontiguous_review                                        |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_partial_precision_review                                        |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_bool_counts_true                                            |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_narrow_int_accumulates_in_int64                             |      1 |      0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_out_preserves_strided_buffer                                |      1 |      0 |        1 |
| tests/test_take.py                                   | test_take                                                                |      1 |      0 |        1 |
| tests/test_take.py                                   | test_take_out                                                            |      1 |      0 |        1 |
| tests/test_take.py                                   | test_take_negative_index                                                 |      1 |      0 |        1 |
| tests/test_take.py                                   | test_take_out_of_bounds                                                  |      1 |      0 |        1 |
| tests/test_take.py                                   | test_take_noncontiguous                                                  |      1 |      0 |        1 |
| tests/test_take.py                                   | test_take_out_noncontiguous                                              |      1 |      0 |        1 |
| tests/test_take.py                                   | test_take_out_resizes_empty_tensor                                       |      1 |      0 |        1 |
| tests/test_take.py                                   | test_take_out_rejects_mismatched_dtype                                   |      1 |      0 |        1 |
| tests/test_take.py                                   | test_take_empty                                                          |      1 |      0 |        1 |
| tests/test_take.py                                   | test_take_multidim_index                                                 |      1 |      0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward                              |      1 |      0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_optional_grads               |      1 |      0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_noncontiguous                |      1 |      0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_empty                        |      1 |      0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_special_values               |      1 |      0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_is_differentiable            |      1 |      0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_invalid_shape                |      1 |      0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_all_grads_none_short_circuit |      1 |      0 |        1 |
| tests/test_triton_lang_helper.py                     | test_patch_missing_nearbyint_uses_rint                                   |      1 |      0 |        1 |
| tests/test_unfold_backward.py                        | test_unfold_backward                                                     |      1 |      0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index                                                        |      1 |      0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_with_none_and_tensor                                   |      1 |      0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_bad_index_dtype                                  |      1 |      0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_non_broadcastable_indices                        |      1 |      0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_empty_indices                                    |      1 |      0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_too_many_indices                                 |      1 |      0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_non_contiguous_input                                   |      1 |      0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_non_contiguous_input_with_none                         |      1 |      0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_zero_dim_index_negative                                |      1 |      0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa                                              |      1 |      0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa_downsampling                                 |      1 |      0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa_non_contiguous                               |      1 |      0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa_empty_and_singleton                          |      1 |      0 |        1 |
| tests/test_upsample_nearest3d_backward.py            | test_upsample_nearest3d_backward                                         |      1 |      0 |        1 |
| tests/test_upsample_nearest3d_backward.py            | test_upsample_nearest3d_backward_with_scales                             |      1 |      0 |        1 |
| tests/test_upsample_nearest3d_backward.py            | test_upsample_nearest3d_backward_grad_input                              |      1 |      0 |        1 |
| tests/test_var_mean.py                               | test_var_mean                                                            |      1 |      0 |        1 |
| tests/test_where_self_out.py                         | test_where_self                                                          |      1 |      0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_scalar                                                   |      1 |      0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_scalar_other                                             |      1 |      0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_out                                                      |      1 |      0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_out_cross_device                                         |      1 |      0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_strided_storage                             |      1 |      0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_boundaries                                  |      1 |      0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_scalar                                      |      1 |      0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_overlapping_output_rejected                 |      1 |      0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_graph_reloads_inputs                        |      1 |      0 |        1 |
| tests/test_where_self_out.py                         | test_where_invalid_broadcast_raises_runtime_error                        |      1 |      0 |        1 |
| tests/test_topk_backward.py                          | test_topk_backward                                                       |      0 |      1 |        1 |
| TOTAL                                                |                                                                          |     87 |      1 |       88 |
