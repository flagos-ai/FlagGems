|                                filepath                                |                                function                                 | passed | skipped | xfailed | SUBTOTAL |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | ------: | ------: | -------: |
| tests/core/test_benchmark_case_contract.py                             | test_case_list_contract_excludes_private_materialization_state          |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py                             | test_shapes_and_parameters_roundtrip                                    |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py                             | test_metadata_does_not_silently_stringify_non_json_objects              |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py                             | test_plan_defaults_are_not_shared                                       |      1 |       0 |       0 |        1 |
| tests/core/test_reference_geometry.py                                  | test_reference_keeps_view_geometry_and_values                           |      1 |       0 |       0 |        1 |
| tests/core/test_reference_geometry.py                                  | test_reference_keeps_lazy_conjugation                                   |      1 |       0 |       0 |        1 |
| tests/core/test_reference_geometry.py                                  | test_host_input_reference_is_independent_in_both_modes                  |      1 |       0 |       0 |        1 |
| tests/core/test_reference_geometry.py                                  | test_reference_accepts_zero_byte_storage                                |      1 |       0 |       0 |        1 |
| tests/core/test_reference_geometry.py                                  | test_reference_preserves_grad_requirement_without_input_history         |      1 |       0 |       0 |        1 |
| tests/core/test_reference_geometry.py                                  | test_reference_retains_existing_upcast_value_policy                     |      1 |       0 |       0 |        1 |
| tests/core/test_reference_geometry.py                                  | test_reference_none_remains_none                                        |      1 |       0 |       0 |        1 |
| tests/core/test_reference_geometry.py                                  | test_reference_preserves_cpu_sparse_fallback                            |      1 |       0 |       0 |        1 |
| tests/flagtune/test_inference_candidate_domain.py                      | test_run_proposer_filters_runtime_configs_outside_model_domain          |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual                                                |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_alias                                          |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_level                                          |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_non_float_dtypes                               |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_no_active_level                                |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_shape_mismatch                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_non_contiguous                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_double_dual_rejected                           |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_dispatch_stability                             |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_requires_grad_primal                           |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_reentry_guard_requires_inference_mode          |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_inference_mode                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override         |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_registration_wiring                            |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_non_dual                                     |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_level_ignored_for_non_dual                   |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_non_contiguous                               |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_offset_and_expanded                          |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_transposed                                   |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_dual_level0                                  |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_invalid_level_for_dual                       |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_dual_level_is_scoped                         |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_dual_strided                                 |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_requires_grad                                |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_no_grad_mode                                 |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_inference_tensor                             |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_mutation_through_view                        |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_mutation_through_tangent                     |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_dispatch_stability                           |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_return_structure                             |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_vf_binding                                   |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_dual_dtype_behavior                          |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_empty_and_size_one                           |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_registry_wiring                              |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_forward                               |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_forward_no_indices                    |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_int_output_size                       |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_nan                                   |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_ties                                  |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_all_negative                          |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_mixed_sign                            |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_all_zero                              |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                                  | test_addcdiv                                                            |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                                  | test_addcdiv_out                                                        |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                                  | test_addcdiv_backward                                                   |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                                  | test_addcdiv_backward_registered_dispatch                               |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                                  | test_addcdiv_backward_broadcast                                         |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                                  | test_addcdiv_backward_single_input                                      |      1 |       0 |       0 |        1 |
| tests/test_addr_.py                                                    | test_addr_                                                              |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                                     | test_amin                                                               |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                                     | test_amin_                                                              |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                                     | test_amin_backward                                                      |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                                     | test_amin_backward_ties                                                 |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                                     | test_amin_backward_registered_dispatch                                  |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                                     | test_amin_backward_noncontiguous_and_nan                                |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                             | test_arange                                                             |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                             | test_arange_start_dtype_inference                                       |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                             | test_arange_start_float_args_follow_default_dtype                       |      1 |       0 |       0 |        1 |
| tests/test_argmax.py                                                   | test_argmax                                                             |      1 |       0 |       0 |        1 |
| tests/test_argmax.py                                                   | test_argmax_non_inner_padding                                           |      1 |       0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                                   | test_ascend_core_count_is_cached_per_tensor_device                      |      1 |       0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                                   | test_ascend_core_count_uses_runtime_for_an_unindexed_device             |      1 |       0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                                   | test_ascend_core_count_keeps_the_callers_fallback                       |      1 |       0 |       0 |        1 |
| tests/test_atleast_1d.py                                               | test_atleast_1d                                                         |      1 |       0 |       0 |        1 |
| tests/test_atleast_1d.py                                               | test_atleast_1d_nan_inf                                                 |      1 |       0 |       0 |        1 |
| tests/test_bartlett_window.py                                          | test_bartlett_window                                                    |      1 |       0 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py                        | test_batch_norm_with_update_functional                                  |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py                            | test_binary_cross_entropy_backward                                      |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py                            | test_binary_cross_entropy_backward_weighted                             |      1 |       0 |       0 |        1 |
| tests/test_bitwise_not.py                                              | test_bitwise_not                                                        |      1 |       0 |       0 |        1 |
| tests/test_bitwise_not.py                                              | test_bitwise_not_                                                       |      1 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor                                                 |      1 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor_extremes                                        |      1 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor_                                                |      1 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor__extremes                                       |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char                                                          |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_strided                                                  |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_fractional                                               |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_requires_grad                                            |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_integer_limits                                           |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_negative_view                                            |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_csc                                     |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_csc_batched                             |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_bsc                                     |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_strided_ccol_1d                         |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_strided_ccol_multi_dim                  |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_empty                                   |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_zero_columns                            |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_input_not_mutated                       |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_rejects_non_column_compressed           |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_coo_falls_through_to_native             |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_dtype_of_index_storage                  |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_dispatch_stability                      |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_out_device_mismatch                     |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_out_writes_and_returns_out              |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_out_resizes                             |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_out_dtype_mismatch                      |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                        | test_accuracy_ccol_indices_copy_out_rejects_non_column_compressed       |      1 |       0 |       0 |        1 |
| tests/test_channel_shuffle.py                                          | test_channel_shuffle                                                    |      1 |       0 |       0 |        1 |
| tests/test_clamp_min_backward.py                                       | test_clamp_min_backward                                                 |      1 |       0 |       0 |        1 |
| tests/test_clamp_min_backward.py                                       | test_clamp_min_backward_expanded_grad                                   |      1 |       0 |       0 |        1 |
| tests/test_clamp_min_backward.py                                       | test_clamp_min_backward_noncontiguous_input                             |      1 |       0 |       0 |        1 |
| tests/test_clamp_min_backward.py                                       | test_clamp_min_backward_nan_and_boundary                                |      1 |       0 |       0 |        1 |
| tests/test_clamp_min_backward.py                                       | test_clamp_min_backward_rounded_bound                                   |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_csr                                           |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_bsr                                           |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_mutation_through_view                         |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_unsupported_layouts                           |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_dispatch_stability                            |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_dispatch_sentinel                             |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_int32_indices                                 |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_batched                                       |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_empty_csr                                     |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                                | test_conv_depthwise2d_backward_fp32                                     |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                                | test_conv_depthwise2d_backward_half                                     |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                                | test_conv_depthwise2d_backward_non_contiguous                           |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo                                    |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo_flags                              |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo_empty                              |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo_strided_inputs                     |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo_out                                |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo_rejects_zero_dim                   |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo_rejects_rank_mismatch              |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo_rejects_batch_mismatch             |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo_rejects_unsupported_dtype          |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo_rejects_positional_flags           |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo_rejects_invalid_flag_type          |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                          | test_convert_indices_from_csr_to_coo_rejects_out_dtype_mismatch         |      1 |       0 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                                    | test_cosine_embedding_loss                                              |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim                                               |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim_with_nan                                      |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim_bool                                          |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim                                               |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim_with_nan                                      |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim_bool                                          |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_dim0                                                 |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad                                                            |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_                                                           |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out                                                        |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_byte                                                   |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_value_ranges                                               |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad__value_ranges                                              |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_value_ranges                                           |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_params                                                     |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_params                                                 |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_broadcast                                                  |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_byte                                                       |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy                                                      |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_int                                                  |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_low_precision                                        |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_empty                                                |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_single_element                                       |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_value_ranges                                         |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_params                                               |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_broadcast                                            |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_ascend_strided_copy                                  |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_ascend_storage_word_views                            |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_ascend_grid_stride                                   |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_coo                                                  |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_matches_indices_formula                              |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_unsupported_layouts_raise                            |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_dispatch_stability                                   |      1 |       0 |       0 |        1 |
| tests/test_dropout_.py                                                 | test_dropout_                                                           |      1 |       0 |       0 |        1 |
| tests/test_dropout_.py                                                 | test_dropout__noop                                                      |      1 |       0 |       0 |        1 |
| tests/test_embedding.py                                                | test_embedding                                                          |      1 |       0 |       0 |        1 |
| tests/test_embedding.py                                                | test_embedding_backward                                                 |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_matches_reference                             |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_long_bags                                     |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_invalid_indices                               |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_fp32_coefficients                             |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_direct_table_operand                          |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_column_major_grad_output                      |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_noncontiguous_inputs                          |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                                     | test_embedding_spmdm_grad_validation                                    |      1 |       0 |       0 |        1 |
| tests/test_euclidean_dist.py                                           | test_euclidean_dist                                                     |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py               | test_fake_quantize_learnable_per_channel_affine                         |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py               | test_fake_quantize_learnable_per_channel_affine_grad_factor             |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py                | test_accuracy_fake_quantize_per_tensor_affine_cachemask                 |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py                | test_accuracy_fake_quantize_per_tensor_affine_cachemask_boundaries      |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py                | test_accuracy_fake_quantize_per_tensor_affine_cachemask_out             |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py                | test_accuracy_fake_quantize_per_tensor_affine_cachemask_noncontiguous   |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py                | test_accuracy_fake_quantize_per_tensor_affine_cachemask_empty           |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py                | test_fake_quantize_per_tensor_affine_cachemask_invalid_qparams          |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_tensor                                          |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_tensor_noncontiguous_and_special_values         |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_scalar_alternating_views                        |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_scalar                                          |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_scalar_dynamic_layout                           |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_scalar_special_values                           |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_scalar_double_input                             |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_scalar_unaligned_tail                           |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_scalar_complex                                  |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_scalar_negative_view                            |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_scalar_tensor                                          |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_scalar_tensor_dynamic_layout                           |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_scalar_tensor_real_special_values                      |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_scalar_tensor_wide_exponent                            |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_scalar_tensor_negative_view                            |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_scalar_tensor_double_endpoints                         |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_tensor_out                                      |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_scalar_out                                      |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_tensor_tensor_out_noncontiguous                        |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_out_rejects_non_double_output                          |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_tensor_scalar_backward                                             |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_scalar_tensor_backward                                             |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_out_storage_and_errors                                 |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_out_inference_mode                                     |      1 |       0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_list                                         |      1 |       0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_zero_tensor                                  |      1 |       0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_inf_tie                                      |      1 |       0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_inf_tie_large                                |      1 |       0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_nan                                          |      1 |       0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_non_contiguous                               |      1 |       0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_empty                                        |      1 |       0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_mixed_dtypes                                 |      1 |       0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_ord0_raises                                  |      1 |       0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_length_mismatch                              |      1 |       0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_int_rejected                                 |      1 |       0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp                                                              |      1 |       0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward                                                     |      1 |       0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_special_values                                      |      1 |       0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_expanded_grad                                       |      1 |       0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_dispatch_registration                               |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_                                                       |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw__tensor_lr                                             |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_amp                                                    |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_mixed_state                                            |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_channels_last                                          |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_many_tensors                                           |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_empty                                                  |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_invalid                                                |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_invalid_hyperparameter                                 |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_dispatch                                               |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_optimizer                                              |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_graph                                                  |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_launch_boundaries                                      |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_bias_correction                                        |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_invalid_lr_dtype                                       |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_bulk_validation                                        |      1 |       0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_storage_offsets                                        |      1 |       0 |       0 |        1 |
| tests/test_gather.py                                                   | test_gather                                                             |      1 |       0 |       0 |        1 |
| tests/test_gather.py                                                   | test_gather_strided_index                                               |      1 |       0 |       0 |        1 |
| tests/test_gather.py                                                   | test_gather_backward                                                    |      1 |       0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8                                                  |      1 |       0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_native                       |      1 |       0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_int8_extremes                |      1 |       0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_pipeline                     |      1 |       0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_changing_expert_rows         |      1 |       0 |       0 |        1 |
| tests/test_hardshrink.py                                               | test_hardshrink                                                         |      1 |       0 |       0 |        1 |
| tests/test_hardshrink.py                                               | test_hardshrink_out                                                     |      1 |       0 |       0 |        1 |
| tests/test_hardtanh_backward.py                                        | test_hardtanh_backward                                                  |      1 |       0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct                                          |      1 |       0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct_with_range                               |      1 |       0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct_with_weight                              |      1 |       0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct_with_density                             |      1 |       0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bins_tensor                                     |      1 |       0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bins_tensor_nonuniform                          |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac                                                            |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_out                                                        |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_boundary_x_zero                                            |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_boundary_a_one                                             |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_boundary_large_x                                           |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_extreme_asym                                               |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_extreme_asym_large                                         |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_inf_nan                                                    |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_extreme_ratios                                             |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_large_a_small_x                                            |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_series_cf_boundary                                         |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_asym_threshold                                             |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_large_a_moderate_x                                         |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_log_uniform                                                |      1 |       0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_composed_baseline_matches_torch                            |      1 |       0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy                                                         |      1 |       0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_                                                        |      1 |       0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_int32_dim0_views                                        |      1 |       0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner                                                              |      1 |       0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_1d_dot                                                       |      1 |       0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_scalar                                                       |      1 |       0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_matvec                                                       |      1 |       0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_empty_contraction                                            |      1 |       0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_2d                                                           |      1 |       0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_noncontiguous                                                |      1 |       0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_dtype_mismatch                                               |      1 |       0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_contraction_mismatch                                         |      1 |       0 |       0 |        1 |
| tests/test_is_nonzero.py                                               | test_is_nonzero                                                         |      1 |       0 |       0 |        1 |
| tests/test_is_nonzero.py                                               | test_is_nonzero_exception                                               |      1 |       0 |       0 |        1 |
| tests/test_isposinf.py                                                 | test_isposinf                                                           |      1 |       0 |       0 |        1 |
| tests/test_isposinf.py                                                 | test_isposinf_int                                                       |      1 |       0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm                                                  |      1 |       0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm                                                         |      1 |       0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_fp32_affine                                             |      1 |       0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_statistics                                       |      1 |       0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_large_m                                        |      1 |       0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_output_mask                                    |      1 |       0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_from_forward                                   |      1 |       0 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal_                                                        |      1 |       0 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal_scalar_                                                 |      1 |       0 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal__byte                                                   |      1 |       0 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal_scalar__byte                                            |      1 |       0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward                                        |      1 |       0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward_single_element                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward_noncontiguous                          |      1 |       0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward_uses_autograd_function                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward_requires_grad_mode                     |      1 |       0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward_empty                                  |      1 |       0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                            | test_linalg_inv_ex                                                      |      1 |       0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                            | test_linalg_inv_ex_singular                                             |      1 |       0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                            | test_linalg_inv_ex_check_errors                                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                         | test_linalg_lu_factor                                                   |      1 |       0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                         | test_linalg_lu_factor_out                                               |      1 |       0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                         | test_linalg_lu_factor_zero_pivot                                        |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_default_identity                       |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_well_separated_spectrum                |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_rank_deficient                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_nonempty_zero_matrix                   |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_shapes                                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_matches_adjoint                        |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_aah_svd_matches_hermitian              |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_tolerance_combinations                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_scalar_tolerance_types                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_legacy_float_tolerance                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance                |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_per_batch_tolerance                    |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_broadcast_tolerance                    |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_false                        |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_true                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_uses_lower_triangle          |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper         |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_order_33                     |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_shapes                       |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_general_large_shapes                   |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_general_dense_low_rank                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_dense_low_rank               |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_empty                                  |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_out                                    |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_tensor_tolerance_out                   |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_legacy_float_tolerance_out             |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance_out            |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_out_wrong_dtype                        |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_out_wrong_device                       |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_out_wrong_shape_warns_and_resizes      |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_fp64_rejected                          |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_no_native_fp64_k32                     |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_rejects_complex_tolerance              |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_ascend_slow_decay_spectrum             |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_nonsquare_tail_energy                  |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_nonsquare_lowrank                      |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_strict_threshold             |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_negative_tolerances                    |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_ascend_long_rectangular                |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_deflated_spectrum            |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_ascend_shape_boundaries                |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper_large   |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_extreme_scales                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_mixed_magnitude_batch                  |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_empty_validates_tolerances             |      1 |       0 |       0 |        1 |
| tests/test_linalg_svdvals.py                                           | test_linalg_svdvals                                                     |      1 |       0 |       0 |        1 |
| tests/test_linalg_svdvals.py                                           | test_linalg_svdvals_batch                                               |      1 |       0 |       0 |        1 |
| tests/test_linalg_svdvals.py                                           | test_linalg_svdvals_non_contiguous                                      |      1 |       0 |       0 |        1 |
| tests/test_log.py                                                      | test_log                                                                |      1 |       0 |       0 |        1 |
| tests/test_log_sigmoid.py                                              | test_log_sigmoid                                                        |      1 |       0 |       0 |        1 |
| tests/test_logical_and.py                                              | test_logical_and                                                        |      1 |       0 |       0 |        1 |
| tests/test_logical_and.py                                              | test_logical_and_                                                       |      1 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward                                        |      1 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_logsumexp_backward_matches_aten_composite                          |      1 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward_large_and_neg_inf                      |      1 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward_non_contiguous                         |      1 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward_empty_reduction                        |      1 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_logsumexp_backward_no_grad_input                                   |      1 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp                                                 |      1 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_logsumexp_backward_high_rank_and_duplicate_dims                    |      1 |       0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                                      | test_margin_ranking_loss                                                |      1 |       0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                                      | test_margin_ranking_loss_backward                                       |      1 |       0 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward                                                    |      1 |       0 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward_self_only                                          |      1 |       0 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward_other_only                                         |      1 |       0 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_with_indices                                            |      1 |       0 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_backward                                                |      1 |       0 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_with_indices_backward                                   |      1 |       0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum                                                            |      1 |       0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward                                                   |      1 |       0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_single_side                                       |      1 |       0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_ties                                              |      1 |       0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_nan                                               |      1 |       0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_signed_zero                                       |      1 |       0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_broadcast                                         |      1 |       0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_non_contiguous                                    |      1 |       0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_direct_entry                                      |      1 |       0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_zero_numel                                        |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_tensor                                                  |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar                                                  |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_scalar_tensor                                                  |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_scalar_scalar                                                  |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar_int                                              |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar_int_float_scalar                                 |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar_bool                                             |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_scalar_scalar_float                                            |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_tensor_                                                 |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar_                                                 |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar_inplace_tuning                                   |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_broadcast_shape                                                |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_large_tensor_scalar                                            |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_large_tensor_scalar_dtypes                                     |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_large_tensor_scalar_inplace                                    |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_grid_meta_review                                       |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_grid_stride_review                                     |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_noncontiguous_scalar_allocates_one_output                      |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_runtime_layouts_and_strided_output                             |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_inplace_strided_broadcast_once                                 |      1 |       0 |       0 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num_                                                        |      1 |       0 |       0 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num__low_precision                                          |      1 |       0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_backward                                                           |      1 |       0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_dispatch_and_compute                                               |      1 |       0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_saved_hooks_and_fresh_data                                         |      1 |       0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_constant_mask_scale_boundaries                                     |      1 |       0 |       0 |        1 |
| tests/test_negative.py                                                 | test_negative                                                           |      1 |       0 |       0 |        1 |
| tests/test_negative.py                                                 | test_negative_low_precision                                             |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_accuracy_nested_tensor_size                                        |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_dispatch_stability                              |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_from_strided_buffer                             |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_empty_nested                                    |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_scalar_nesting                                  |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_cpu_nested                                      |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_non_nested_error                                |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_registered_on_autograd_key                      |      1 |       0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter                                                          |      1 |       0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_                                                         |      1 |       0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_out                                                      |      1 |       0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_out_none                                                 |      1 |       0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_inplace_is_self                                          |      1 |       0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_rejects_out                                              |      1 |       0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_edge_values                                              |      1 |       0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_nan                                                      |      1 |       0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_infinity                                                 |      1 |       0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_small_values                                             |      1 |       0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero                                                            |      1 |       0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_backward                                                           |      1 |       0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_dispatch_and_compute                                               |      1 |       0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_leaf_not_modified                                                  |      1 |       0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_saved_hooks_and_fresh_data                                         |      1 |       0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_zero_gradient_ownership                                            |      1 |       0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_normal_inplace_generator_dense_grad_and_version                    |      1 |       0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_normal_inplace_zero_backward_active_stream                         |      1 |       0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot                                                            |      1 |       0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_inference_mode                                             |      1 |       0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_wide                                                       |      1 |       0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_offset_and_reuse                                           |      1 |       0 |       0 |        1 |
| tests/test_pad.py                                                      | test_pad                                                                |      1 |       0 |       0 |        1 |
| tests/test_pad.py                                                      | test_circular_padding_uses_cropped_region                               |      1 |       0 |       0 |        1 |
| tests/test_pad.py                                                      | test_circular_padding_negative_crop_on_strided_view                     |      1 |       0 |       0 |        1 |
| tests/test_patch_util.py                                               | test_vllm_extension_legacy_and_stable_abi_fallback                      |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition                                            |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_rejects_nonpositive_tiles                  |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_rejects_nonpositive_max_grid               |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_codegen_config_balance_grid_defaults_off                           |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_codegen_config_accepts_balance_grid_opt_in                         |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_covers_each_tile_once                      |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_generated_wrapper_source_and_runtime_partition       |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_cache_isolation                                      |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_real_kernel_covers_non_power_of_two_tail             |      1 |       0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_tensor                                                  |      1 |       0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_tensor_                                                 |      1 |       0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_scalar                                                  |      1 |       0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_scalar_                                                 |      1 |       0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_scalar                                                         |      1 |       0 |       0 |        1 |
| tests/test_randn.py                                                    | test_randn                                                              |      1 |       0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_dispatch_and_autograd                                   |      1 |       0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal                                                         |      1 |       0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_                                                        |      1 |       0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward                                                |      1 |       0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_functional                                     |      1 |       0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_noncontiguous                                  |      1 |       0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_fp64_division_keeps_input_precision                                |      1 |       0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_fp64_pointwise_backward_and_strided_upstream_gradient              |      1 |       0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu                                                               |      1 |       0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_                                                              |      1 |       0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward                                                      |      1 |       0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_boundary                                             |      1 |       0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_noncontiguous                                        |      1 |       0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_registered_fallthrough                               |      1 |       0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_nan_result                                           |      1 |       0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                               | test_replication_pad2d_backward                                         |      1 |       0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                               | test_replication_pad2d_backward_grad_input                              |      1 |       0 |       0 |        1 |
| tests/test_resolve_conj.py                                             | test_resolve_conj                                                       |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell                                             |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_non_contiguous                              |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_zero_sized                                  |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_invalid_input                               |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_autograd_graph                              |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_keyword_arguments                           |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval                                              |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval                                      |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_sampling                                    |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_sampling                            |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_generator                                         |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_generator                                 |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval_is_side_effect_free                          |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_is_side_effect_free                  |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_aliasing                                          |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_aliasing                                  |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_empty                                             |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_empty                                     |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_non_contiguous                                    |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_non_contiguous                            |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_invalid_args                                      |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_invalid_args                              |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_ascend                                      |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_ascend                              |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides_ascend                             |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides_ascend                     |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_stream_advances_ascend              |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_high_seed_ascend                    |      1 |       0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_replay_consistent_ascend             |      1 |       0 |       0 |        1 |
| tests/test_rwkv_mm_sparsity.py                                         | test_rwkv_mmsparsity                                                    |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward           |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward_mask      |      1 |       0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_add                                                 |      1 |       0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_multiply                                            |      1 |       0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_add_                                                |      1 |       0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_multiply_                                           |      1 |       0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_vjp                                                                |      1 |       0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_registered_forward_backward                                        |      1 |       0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_index_autograd                                                     |      1 |       0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_fresh_gradients                                           |      1 |       0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_saved_tensor_hook_layout                                  |      1 |       0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_supplied_gradient                                           |      1 |       0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_scatter_preserves_native_layout                             |      1 |       0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_forward_preserves_storage_layout                                   |      1 |       0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_output_inplace_mutation_then_backward                              |      1 |       0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_dense_fused_forward_with_strided_source                            |      1 |       0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_plan_cache_is_bounded                                       |      1 |       0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu                                                               |      1 |       0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_edge_cases                                                    |      1 |       0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_forward_backward_edge                                         |      1 |       0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_                                                              |      1 |       0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_backward                                                      |      1 |       0 |       0 |        1 |
| tests/kunlunxin/test_addr_backward_kl3.py                              | test_addr_backward_strided_single_launch_kl3                            |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_dense_transpose_detection_matches_torch                            |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_fp16_router_gemm_uses_ppu                                          |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_fp16_nt_router_gemm_without_aiu                                    |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_mm_reuses_column_major_gemv                                        |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_addmm_column_major_gemv_split_k                                    |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_split_reducer_uses_this_launch_metadata_without_rebuilding_configs |      0 |       1 |       0 |        1 |
| tests/test_act_quant.py                                                | test_act_quant_triton                                                   |      0 |       1 |       0 |        1 |
| tests/test_addcdiv.py                                                  | test_addcdiv_backward_fused_kernel_count                                |      0 |       1 |       0 |        1 |
| tests/test_addcdiv.py                                                  | test_addcdiv_backward_fp64_denominator                                  |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                                     | test_amin_fp8_full_reduction                                            |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                                     | test_amin__fp8_full_reduction                                           |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                                     | test_amin_backward_single_kernel                                        |      0 |       1 |       0 |        1 |
| tests/test_arange_start.py                                             | test_arange_start_const_runs_bitwise                                    |      0 |       1 |       0 |        1 |
| tests/test_arange_start.py                                             | test_arange_start_index_path_bitwise                                    |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                                   | test_argmax_all_nan_full_vocab                                          |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                                   | test_argmax_all_nan_mid_vocab                                           |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                                   | test_argmax_partial_nan_is_in_range                                     |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                                   | test_argmax_small_n_all_nan_is_in_range                                 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                                   | test_argmax_metax_wide_last_dim                                         |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                                   | test_argmax_metax_wide_fallback                                         |      0 |       1 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py                        | test_batch_norm_with_update_functional_no_running_stats                 |      0 |       1 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_complex                                                  |      0 |       1 |       0 |        1 |
| tests/test_conj_copy.py                                                | test_conj_copy                                                          |      0 |       1 |       0 |        1 |
| tests/test_conj_copy.py                                                | test_conj_copy_out                                                      |      0 |       1 |       0 |        1 |
| tests/test_conj_copy.py                                                | test_conj_copy_with_conj_bit                                            |      0 |       1 |       0 |        1 |
| tests/test_copy_.py                                                    | test_hopper_plane_copy                                                  |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator                                        |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_identity                               |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_out                                    |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_non_contiguous                         |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_fp64_precision                         |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_out_resizes                            |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_out_non_contiguous                     |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                              | test_cudnn_affine_grid_generator_out_rejects                            |      0 |       1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_fp8                                                        |      0 |       1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_fp64_scale                                                 |      0 |       1 |       0 |        1 |
| tests/test_embedding.py                                                | test_evas_embedding_row_shards                                          |      0 |       1 |       0 |        1 |
| tests/test_embedding.py                                                | test_embedding_dense_backward                                           |      0 |       1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py               | test_fake_quantize_learnable_per_channel_affine_transposed              |      0 |       1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                               | test_fill_mem_eff_dropout_mask_                                         |      0 |       1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                               | test_fill_mem_eff_dropout_mask__value_range                             |      0 |       1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                               | test_fill_mem_eff_dropout_mask__inplace                                 |      0 |       1 |       0 |        1 |
| tests/test_float_power.py                                              | test_float_power_scalar_tensor_out                                      |      0 |       1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_ords                                         |      0 |       1 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_float64_unsupported                                 |      0 |       1 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_native                                                 |      0 |       1 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_alignment_classes                                      |      0 |       1 |       0 |        1 |
| tests/test_glu_jvp.py                                                  | test_glu_jvp                                                            |      0 |       1 |       0 |        1 |
| tests/test_glu_jvp.py                                                  | test_glu_jvp_non_contiguous                                             |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_dtypes_tails                                     |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_changing_expert_rows                             |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_fp8_partial_n_tile                               |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_async                        |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_gemv_cache_tail              |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes               |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_fp8_encodings               |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation           |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups      |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes               |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_pipeline                    |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation           |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups      |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_changing_expert_rows        |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_specialized_paths           |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_gemv_long_runs              |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_rejects_bad_input           |      0 |       1 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_split_k_fallback            |      0 |       1 |       0 |        1 |
| tests/test_hygon_remainder_signed_divisors.py                          | test_hygon_remainder_signed_divisors                                    |      0 |       1 |       0 |        1 |
| tests/test_isposinf.py                                                 | test_isposinf_fp8                                                       |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_mthreads_outlier_mean                            |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_mthreads_vendor_dispatch                       |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_statistics_dtype_matches_aten                           |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_contract                                                 |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_strides                                                  |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_special_values                                           |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_real_shape                                               |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_errors                                                   |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_exact_segments                                           |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_core_shapes                                              |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_large_normalized_extents                                 |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_saved_statistics_backward                               |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_fp32_statistics                                  |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_nvidia_paths                                            |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_fp32_affine_noncontiguous                               |      0 |       1 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_empty_rows                                              |      0 |       1 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                         | test_linalg_lu_factor_zero_pivot_no_pivot_dense                         |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_float64_preserves_small_singular_value |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_float64_tolerance_precision            |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_official_dtype_contract                |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_tolerance_precision                    |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_fp64_critical_spectrum                 |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_ignores_strict_upper   |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_deflated               |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_extreme_scales         |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_critical_spectrum      |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_batched                |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_repeatable             |      0 |       1 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_device_guard                                      |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8                                                        |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_repeated_outputs                              |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_prequantized                                  |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_large_k_scales                                |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_skinny_epilogue                               |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_dense_reuse                                   |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_graph_updates                                          |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_scalar_graph_updates                          |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_empty                                                  |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_output_dtype                                           |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_independent_and_invalid_out                            |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_broadcast                                     |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_invalid_inputs_and_scales                              |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_scalar_shapes                                          |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_scaled_mm_interface                           |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_default_dtype                                 |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_invalid_epilogue                              |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_strided_epilogue                              |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_hopper_external_scales                                 |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_hopper_torch_interface                                 |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_hopper_torch_rowwise                                   |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_fp8                                                            |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_mthreads_fp8_overflow                                          |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_fp8_                                                           |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_contiguous_alias_expanded                                      |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_complex                                                |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_float_tensor                                           |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_int_tensor                                             |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_int_scalar                                             |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_hopper_broadcast_survives_monkeypatched_next_power_of_2        |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_metax_fp8_broadcast_signed_zero                                |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_metax_fp8_scalar_signed_zero                                   |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_metax_e5m2_overflow_rounding                                   |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_outer_broadcast_survives_int_only_next_power_of_2              |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_evas_mul_wide_integer                                              |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_basic                                                 |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_broadcast                                             |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_noncontiguous_and_selective                           |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_mixed_dtype                                           |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_complex                                               |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_registered_dispatch                                   |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_fused_kernel_count                                    |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_small_numel_wide_storage_span                                  |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_wide_nd_stride_after_narrow_layout                             |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_hopper_head_mul                                                    |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                                      | test_train_heads                                                        |      0 |       1 |       0 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num__dense_values                                           |      0 |       1 |       0 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num__subnormal_bit_exact                                    |      0 |       1 |       0 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num__noncontiguous_integer                                  |      0 |       1 |       0 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num__noncontiguous_complex                                  |      0 |       1 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_nondefault_stream                                                  |      0 |       1 |       0 |        1 |
| tests/test_negative.py                                                 | test_negative_fp8                                                       |      0 |       1 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_nondefault_stream                                                  |      0 |       1 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_c588_dispatch                                              |      0 |       1 |       0 |        1 |
| tests/test_randn.py                                                    | test_randn_large_output_offsets                                         |      0 |       1 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_single_kernel                                  |      0 |       1 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_single_kernel                                        |      0 |       1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_complex_rejected                            |      0 |       1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train                                             |      0 |       1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train                                     |      0 |       1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides                                    |      0 |       1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides                            |      0 |       1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_multi_device_ascend                 |      0 |       1 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_current_stream_and_hooks                                  |      0 |       1 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_scatter_operand_device_guard                                |      0 |       1 |       0 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_forward_contract                                        |      0 |       1 |       0 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_grid_balance_shapes                                     |      0 |       1 |       0 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_empty                                                   |      0 |       1 |       0 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_special_values                                          |      0 |       1 |       0 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_noncontiguous_uses_common_fallback                      |      0 |       1 |       0 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_public_path_record                                      |      0 |       1 |       0 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_inplace_keeps_alias                                     |      0 |       1 |       0 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_direct_backward_stays_common                            |      0 |       1 |       0 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_registrar_scope                                         |      0 |       1 |       0 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_supported_contiguous_uses_single_route                  |      0 |       1 |       0 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_large_noncontiguous_uses_generic_fallback               |      0 |       1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_empty_output                          |      0 |       0 |       1 |        1 |
| TOTAL                                                                  |                                                                         |    549 |     175 |       1 |      725 |
|                     filepath                     |                            function                            | passed | skipped | SUBTOTAL |
| ------------------------------------------------ | -------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_slice_scatter.py                      | test_slice_scatter                                             |      1 |       0 |        1 |
| tests/test_slice_scatter.py                      | testslice_scatter_with_self_overlapping_input                  |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py              | test_slow_conv_transpose3d                                     |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py              | test_slow_conv_transpose3d_bias                                |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py              | test_slow_conv_transpose3d_strided_bias                        |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py              | test_slow_conv_transpose3d_output_padding_dilation             |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py              | test_slow_conv_transpose3d_scalar_stride                       |      1 |       0 |        1 |
| tests/test_sort.py                               | test_sort                                                      |      1 |       0 |        1 |
| tests/test_sort.py                               | test_packed_merge_reuses_int64_index_buffer                    |      1 |       0 |        1 |
| tests/test_sort.py                               | test_sort_stable                                               |      1 |       0 |        1 |
| tests/test_sort.py                               | test_sort_stable_odd_hiddensize                                |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py | test_sparse_compressed_tensor_with_dims                        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py | test_sparse_compressed_tensor_with_dims_zero_nnz               |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py | test_sparse_compressed_tensor_with_dims_fill_matches_validated |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_single_diagonal                                   |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_multiple_diagonals                                |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_various_offsets                                   |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_non_square                                        |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_empty                                             |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_layouts                                           |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_1d_scalar_promotion                               |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_offsets_dtype                                     |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_duplicate_offsets                                 |      1 |       0 |        1 |
| tests/test_special_i0.py                         | test_special_i0                                                |      1 |       0 |        1 |
| tests/test_special_i0.py                         | test_special_i0_out                                            |      1 |       0 |        1 |
| tests/test_special_log_softmax.py                | test_special_log_softmax                                       |      1 |       0 |        1 |
| tests/test_special_log_softmax.py                | test_special_log_softmax_large_n                               |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py  | test_special_scaled_modified_bessel_k1                         |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py  | test_special_scaled_modified_bessel_k1_out                     |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py  | test_special_scaled_modified_bessel_k1_edge_cases              |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_broadcast                                    |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_out                                          |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_tensor_scalar                                |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_tensor_scalar_out                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_scalar_tensor                                |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_scalar_tensor_out                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_special_values                               |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_numerical_regimes                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_negative_noninteger_q                        |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_integer_promotion                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_half_bfloat16_promotion                      |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_rejects_native_low_precision                 |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_out_exact_alias                              |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_out_partial_overlap_rejected                 |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_out_casts_after_float_compute                |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_q_gradient                                   |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_x_gradient_is_not_implemented                |      1 |       0 |        1 |
| tests/test_sspaddmm.py                           | test_sspaddmm                                                  |      1 |       0 |        1 |
| tests/test_sspaddmm.py                           | test_sspaddmm_out                                              |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_tensor_tensor                                         |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_tensor_scalar                                         |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_tensor_tensor_                                        |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_tensor_scalar_                                        |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_scalar_scalar                                         |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_contract_rejects_integer_alpha_before_writes          |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_contract_uses_result_dtype_for_alpha                  |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_contract_allows_only_cpu_scalars_across_devices       |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_contract_rejects_bool_subtraction                     |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_integral_alpha_range_before_writes                    |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_integral_alpha_range_boundary                         |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_integral_alpha_uses_promoted_dtype_for_inplace        |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_integral_alpha_scalar_abi_before_dispatch             |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_inplace_cpu_scalar_destination_stays_on_cpu           |      1 |       0 |        1 |
| tests/test_sym_size.py                           | test_sym_size                                                  |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                         | test_te_rmsnorm_fwd                                            |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                         | test_te_rmsnorm_fwd_n1                                         |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                         | test_te_rmsnorm_bwd                                            |      1 |       0 |        1 |
| tests/test_threshold_backward_.py                | test_threshold_backward_                                       |      1 |       0 |        1 |
| tests/test_transpose_copy.py                     | test_accuracy_transpose_copy_complex                           |      1 |       0 |        1 |
| tests/test_transpose_copy.py                     | test_accuracy_transpose_copy                                   |      1 |       0 |        1 |
| tests/test_transpose_copy.py                     | test_accuracy_transpose_copy_scalar                            |      1 |       0 |        1 |
| tests/test_transpose_copy.py                     | test_accuracy_transpose_copy_non_contiguous                    |      1 |       0 |        1 |
| tests/test_transpose_copy.py                     | test_accuracy_transpose_copy_same_dim_does_not_alias           |      1 |       0 |        1 |
| tests/test_transpose_copy.py                     | test_transpose_copy_invalid_dims                               |      1 |       0 |        1 |
| tests/test_transpose_copy.py                     | test_accuracy_transpose_copy_float8                            |      1 |       0 |        1 |
| tests/test_triu_backward.py                      | test_triu_backward                                             |      1 |       0 |        1 |
| tests/test_triu_backward.py                      | test_triu_backward_noncontiguous                               |      1 |       0 |        1 |
| tests/test_triu_backward.py                      | test_triu_backward_empty                                       |      1 |       0 |        1 |
| tests/test_triu_backward.py                      | test_triu_backward_rejects_low_rank                            |      1 |       0 |        1 |
| tests/test_triu_backward.py                      | test_triu_backward_plan_uses_queried_sm_count                  |      1 |       0 |        1 |
| tests/test_triu_backward.py                      | test_triu_backward_registered_dispatch                         |      1 |       0 |        1 |
| tests/test_triu_backward.py                      | test_triu_backward_keeps_cpu_autograd                          |      1 |       0 |        1 |
| tests/test_triu_backward.py                      | test_triu_backward_grid_decomposition                          |      1 |       0 |        1 |
| tests/test_unfold_copy.py                        | test_unfold_copy                                               |      1 |       0 |        1 |
| tests/test_unsafe_index.py                       | test_unsafe_index                                              |      1 |       0 |        1 |
| tests/test_unsafe_index.py                       | test_unsafe_index_with_none_and_tensor                         |      1 |       0 |        1 |
| tests/test_unsafe_index.py                       | test_unsafe_index_error_bad_index_dtype                        |      1 |       0 |        1 |
| tests/test_unsafe_index.py                       | test_unsafe_index_error_non_broadcastable_indices              |      1 |       0 |        1 |
| tests/test_unsafe_index.py                       | test_unsafe_index_error_empty_indices                          |      1 |       0 |        1 |
| tests/test_unsafe_index.py                       | test_unsafe_index_error_too_many_indices                       |      1 |       0 |        1 |
| tests/test_unsafe_index.py                       | test_unsafe_index_non_contiguous_input                         |      1 |       0 |        1 |
| tests/test_unsafe_index.py                       | test_unsafe_index_non_contiguous_input_with_none               |      1 |       0 |        1 |
| tests/test_unsafe_index.py                       | test_unsafe_index_zero_dim_index_negative                      |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d.py                 | test_upsample_bicubic2d                                        |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                  | test_upsample_linear1d_boundaries                              |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                  | test_upsample_linear1d_backward                                |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                  | test_upsample_linear1d_backward_bfloat16_cancellation          |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py      | test_upsample_trilinear3d_backward                             |      1 |       0 |        1 |
| tests/test_vdot.py                               | test_vdot                                                      |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_broadcast                                  |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_large_reduction                            |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward                                            |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_closed_form                                |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_all_true_or_false                          |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_stride_zero_grad                           |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_zero_grad                                  |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_empty                                      |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_rejects_non_bool_condition                 |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_inplace_operand                            |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_forward_backward_reaches_gems                       |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_forward_only_condition_has_no_grad                  |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_keeps_cpu_autograd                         |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_same_shape_stride_zero_operand_values      |      1 |       0 |        1 |
| tests/test_where_backward.py                     | test_where_backward_transposed_operand_values                  |      1 |       0 |        1 |
| tests/test_sort.py                               | test_sort_scalar                                               |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_empty                                                |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_invalid_dim                                          |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_singleton_does_not_alias_input                       |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_singleton_noncontiguous_input                        |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_rejects_oversized_logical_extent                     |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_preserves_signed_zero_bits                           |      0 |       1 |        1 |
| tests/test_sort.py                               | test_mthreads_fp32_merge_matches_native_nan_and_signed_zero    |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_nan_ordering_is_path_independent                     |      0 |       1 |        1 |
| tests/test_sort.py                               | test_hygon_radix32_preserves_nan_and_signed_zero               |      0 |       1 |        1 |
| tests/test_sort.py                               | test_metax_radix_preserves_nan_and_signed_zero                 |      0 |       1 |        1 |
| tests/test_sort.py                               | test_metax_dense_int64_merge_large_row_ties                    |      0 |       1 |        1 |
| tests/test_sort.py                               | test_hygon_long_wide_int64_key_path                            |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w                            |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_out_of_domain              |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_out                        |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_small_int                  |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_rejects_fp8                |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_out_small_int              |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_out_rejects_fp8            |      0 |       1 |        1 |
| tests/test_sub.py                                | test_sub_complex_complex                                       |      0 |       1 |        1 |
| tests/test_sub.py                                | test_sub_complex_float_tensor                                  |      0 |       1 |        1 |
| tests/test_sub.py                                | test_sub_complex_int_tensor                                    |      0 |       1 |        1 |
| tests/test_sub.py                                | test_sub_complex_int_scalar                                    |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                         | test_te_rmsnorm_fwd_vs_te                                      |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                         | test_te_rmsnorm_bwd_vs_te                                      |      0 |       1 |        1 |
| tests/test_triu_backward.py                      | test_triu_backward_wired_into_autograd                         |      0 |       1 |        1 |
| tests/test_upsample_linear1d.py                  | test_upsample_linear1d                                         |      0 |       1 |        1 |
| TOTAL                                            |                                                                |    115 |      28 |      143 |
