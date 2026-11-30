|                       filepath                       |                                 function                                  | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_reference_only.py                    | test_benchmark_runs_original_baseline_once                                |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_backward_reference_uses_original_grad_semantics                      |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_skip_native_is_not_a_pass_or_failure                                 |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_reference_failure_is_not_passed                                      |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_capability_failures_are_recorded_individually_and_later_cases_run    |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_failure_categories_do_not_guess_api_or_dtype_support                 |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_capability_failure_does_not_continue_after_sync_failure              |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_reference_interrupt_propagates_and_leaves_unexecuted_cases           |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_capability_failure_before_invocation_keeps_zero_call_count           |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_source_skip_preserves_node_semantics_and_unexecuted_records          |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_unsupported_custom_runner_cannot_execute_candidate                   |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_conflicting_modes_are_rejected                                       |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_reference_report_replaces_stale_data_and_preserves_case_skips        |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_reference_unknown_case_selection_fails                               |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_partial_calls_before_pytest_skip_do_not_claim_complete_readiness     |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_reference_mode_cannot_run_correctness_pytest                         |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                    | test_reference_only_defaults_to_core_without_changing_normal_defaults     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                  | ModelSourceTests.test_defaults_and_once_only                              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                  | ModelSourceTests.test_explicit_sources_including_empty_are_preserved      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                  | ModelSourceTests.test_manifest_schema_and_wheel_data                      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                  | ModelSourceTests.test_version_preferences_preserved                       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                        | test_status_uses_stderr_and_flush                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                        | test_exception_chain_redacts_url_secrets                                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                        | test_status_closed_stream_does_not_fail                                   |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py               | test__saturate_weight_to_fp16                                             |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py               | test__saturate_weight_to_fp16_extreme_values                              |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py               | test__saturate_weight_to_fp16_boundary                                    |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py               | test__saturate_weight_to_fp16_nan                                         |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                    | test_accuracy_adaptive_avg_pool2d_forward                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                    | test_accuracy_adaptive_avg_pool2d_boundary_layout                         |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                    | test_accuracy_adaptive_avg_pool2d_out                                     |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                    | test_accuracy_adaptive_avg_pool2d_out_layout                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                    | test_accuracy_adaptive_avg_pool2d_out_resizes                             |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args                                      |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_invalid_indices                      |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_invalid_metadata                     |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_dispatch                             |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_zero_compressed_axis                 |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_zero_axis_metadata                   |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_zero_axis_invalid_indices            |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_empty_plain_stride                   |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_zero_batch_compressed_stride         |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py        | test_validate_sparse_bsc_tensor_args_large_batch                          |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                 | test_arccos                                                               |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                 | test_arccos_                                                              |      1 |      0 |       0 |        1 |
| tests/test_arm_w4a8_g128.py                          | test_w4a8_g128_packer_rejects_invalid_contracts                           |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                             | test_atleast_1d                                                           |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                             | test_atleast_1d_nan_inf                                                   |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_elemt.py                       | test_batch_norm_elemt                                                     |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                              | test_bernoulli_                                                           |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                              | test_bernoulli_various_p                                                  |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                              | test_bernoulli                                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                            | test_bitwise_not                                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                            | test_bitwise_not_                                                         |      1 |      0 |       0 |        1 |
| tests/test_cdist_forward.py                          | test_cdist_forward                                                        |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                  | test_clamp                                                                |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                  | test_clamp_                                                               |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                            | test_concatenate                                                          |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                            | test_concatenate_empty_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc_backward.py                      | test_conv_tbc_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_copysign_.py                              | test_copysign_                                                            |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                  | test_cross                                                                |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                  | test_cross_default_dim                                                    |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                  | test_cross_noncontiguous_input_and_out                                    |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                  | test_cross_rejects_different_input_ranks                                  |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                 | test_cummax                                                               |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                 | test_cummax_with_nan                                                      |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                 | test_cummaxmin_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                              | test_cast_Long                                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                              | test_cast_Long_strided                                                    |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                       | test_diagonal_scatter                                                     |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                       | test_diagonal_scatter_offset                                              |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                       | test_diagonal_scatter_negative_offset                                     |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                       | test_diagonal_scatter_non_last_dims                                       |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                       | test_diagonal_scatter_large_offset                                        |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                       | test_diagonal_scatter_non_square                                          |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                               | test_dropout_                                                             |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                               | test_dropout__noop                                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                        | test_embedding_spmdm_matches_embedding_bag                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                        | test_embedding_spmdm_index_dtypes                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                        | test_embedding_spmdm_noncontiguous_inputs                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                        | test_embedding_spmdm_validation                                           |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                   | test_special_exp2                                                         |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                   | test_exp2                                                                 |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                   | test_exp2_                                                                |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                    | test_diag_embed_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                    | test_diag_embed_backward_bridge                                           |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py                    | test_diag_embed_backward_use_gems_entry                                   |      1 |      0 |       0 |        1 |
| tests/test_fft.py                                    | test_fft                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                 | test_accuracy_fliplr                                                      |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                 | test_accuracy_fliplr_non_float                                            |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                 | test_accuracy_fliplr_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                 | test_fliplr_rejects_inputs_with_fewer_than_two_dims                       |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                  | test_fractional_max_pool2d                                                |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                  | test_fractional_max_pool2d_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable_backward.py      | test_convolution_overrideable_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd                                                                  |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_out                                                              |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_special_values                                                   |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_empty                                                            |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_noncontiguous_broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                    | test_glu                                                                  |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                    | test_glu_backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                             | test_native_group_norm                                                    |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                             | test_group_norm                                                           |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                             | test_group_norm_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid_backward.py                   | test_hardsigmoid_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                               | test_gradient_array                                                       |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                               | test_gradient_scalarint                                                   |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                               | test_gradient_scalararray                                                 |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                               | test_gradient_scalarrayint                                                |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                               | test_gradient_tensorarray                                                 |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                               | test_gradient_tensorarrayint_promotion                                    |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                               | test_gradient_output_order_and_negative_dim                               |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                               | test_gradient_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                               | test_gradient_int_promotion                                               |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                               | test_gradient_quadratic_exactness                                         |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                               | test_gradient_error_paths                                                 |      1 |      0 |       0 |        1 |
| tests/test_igamma_.py                                | test_igamma_                                                              |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                               | test_special_gammaincc                                                    |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                               | test_igammac_                                                             |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                          | test_cosh_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                          | test_cosh_backward_expanded_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                          | test_cosh_backward_noncontiguous_input                                    |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                          | test_cosh_backward_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                 | test_isreal                                                               |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                 | test_isreal_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                 | test_isreal_non_contiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                 | test_isreal_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                 | test_isreal_conj_bit                                                      |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                               | test_isposinf                                                             |      1 |      0 |       0 |        1 |
| tests/test_lcm.py                                    | test_lcm                                                                  |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                            | test_less_equal_                                                          |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                            | test_less_equal_scalar_                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                            | test_less_equal__byte                                                     |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                            | test_less_equal_scalar__byte                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                             | test_linalg_det_random                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                             | test_linalg_det_random_batch                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                             | test_linalg_det_positive_definite                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                             | test_linalg_det_negative_determinant                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                             | test_linalg_det_diagonal                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                             | test_linalg_det_singular                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                             | test_linalg_det_empty                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                             | test_linalg_det_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                             | test_linalg_det_errors                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                             | test_linalg_det_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                             | test_linalg_det_out_errors                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_gems_path_active                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_vector                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_matrix                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_batched                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_underdetermined                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_underdetermined_blocked                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_underdetermined_blocked_fp64                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_underdetermined_matrix                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_broadcast                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_tall_monolithic_edge                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_tall_blocked                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_tall_blocked_fp64                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_rank_deficient                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_near_singular                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_fp64                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_driver_rejected                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_degenerate                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_complex_fallback                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_square_wy                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_square_wy_fp64                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_underdetermined_wy                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                    | test_linalg_matrix_sqrth                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                    | test_linalg_matrix_sqrth_noncontiguous_and_lower_triangle                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                    | test_linalg_matrix_sqrth_invalid_input                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                    | test_linalg_matrix_sqrth_out                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                    | test_linalg_matrix_sqrth_out_resize                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test_linalg_solve_ex                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test_linalg_solve_ex_batched                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test__linalg_solve_ex                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test__linalg_solve_ex_batched                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test__linalg_solve_ex_left_false                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test__linalg_solve_ex_vector_rhs                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test__linalg_solve_ex_broadcast_batches                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test__linalg_solve_ex_row_pivoting                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test__linalg_solve_ex_singular                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test__linalg_solve_ex_complex                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test__linalg_solve_ex_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test__linalg_solve_ex_dtype_mismatch                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                        | test__linalg_solve_ex_aux_outputs_usable                                  |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                 | test_linear_2d_with_bias                                                  |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                 | test_linear_2d_without_bias                                               |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                 | test_linear_3d_with_bias                                                  |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                 | test_linear_1d_with_bias                                                  |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                            | test_log_normal_                                                          |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                            | test_logical_and                                                          |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                            | test_logical_and_                                                         |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                      | test_amp_update_scale_                                                    |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                      | test_amp_update_scale__growth_walk                                        |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                      | test_amp_update_scale__backoff_then_recover                               |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                      | test_amp_update_scale__intervals                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor_ex.py                   | test_linalg_ldl_factor_ex                                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool3d_backward.py           | test_adaptive_avg_pool3d_backward_grad_input                              |      1 |      0 |       0 |        1 |
| tests/test_addcdiv.py                                | test_addcdiv                                                              |      1 |      0 |       0 |        1 |
| tests/test_addcdiv.py                                | test_addcdiv_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args                               |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_invalid_indices               |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_invalid_metadata              |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_empty_nonunit_stride          |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_batch_compressed_stride  |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_nonempty_plain_stride         |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_dispatch                      |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_compressed_axis          |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_axis_metadata            |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_axis_invalid_indices     |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_large_batch                   |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                | test_minimum                                                              |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                  | test_moe_load_balance_loss_matches_reference                              |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                  | test_tle_path_with_irregular_large_shape                                  |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                  | test_noncontiguous_logits_and_mask                                        |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                  | test_all_masked_tokens_return_zero                                        |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                  | test_default_top_k_is_two                                                 |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                  | test_moe_load_balance_loss_validation                                     |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward                                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_empty_batch                           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_nan_and_inf                           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_large_class_watchdog_path             |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_large_class_full_target               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_large_class_duplicate                 |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_large_class_duplicate_tail            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_large_class_empty_prefix              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_large_class_bucket_boundaries         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_many_rows_target_length_reduce        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_invalid_target_values_raise           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_invalid_after_distant_sentinel_raises |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_invalid_target_metadata_raises        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_invalid_input_shape_raises            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_backward                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_backward_dtypes                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py         | test_multilabel_margin_loss_forward_backward_single_kernel                |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian                                                            |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_large_flat                                                 |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_hygon_flat_above_block_limit                               |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_dim                                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_large_radix_path                                           |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_all_nan_rows                                               |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_dim_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_dim_values_large_int                                       |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_dim_values_non_contiguous_out                              |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_out_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_dim_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_bool_unsupported                                           |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_byte_boundaries                                            |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_out_byte_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_dim_byte_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                              | test_nanmedian_dim_values_byte_boundaries                                 |      1 |      0 |       0 |        1 |
| tests/test_native_norm.py                            | test_native_norm                                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_3d                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_2d                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_sum_s                                      |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_cache_invalidation                         |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py              | test_nested_from_padded_tensor_ragged_idx                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                | test_nested_to_padded_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                | test_nested_to_padded_tensor_padding                                      |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                | test_nested_to_padded_tensor_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                | test_nested_to_padded_tensor_output_size                                  |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                              | test_nextafter                                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                              | test_nextafter_                                                           |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                              | test_nextafter_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                              | test_nextafter_out_none                                                   |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                              | test_nextafter_inplace_is_self                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                              | test_nextafter_rejects_out                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                              | test_nextafter_edge_values                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                              | test_nextafter_nan                                                        |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                              | test_nextafter_infinity                                                   |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                              | test_nextafter_small_values                                               |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                | test_nonzero                                                              |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                             | test_accuracy_not_equal_                                                  |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                             | test_accuracy_not_equal_scalar_                                           |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                       | test_mkldnn_rnn_layer                                                     |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                       | test_mkldnn_rnn_layer_direct_wrapper                                      |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                       | test_mkldnn_rnn_layer_direct_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_single                                |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_multi                                 |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_infers_terminal_total_L               |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_empty_output                          |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_noncontiguous_dense                   |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_float64_preserves_bits                |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_float16_preserves_bits                |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_validation                            |      1 |      0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_revalidates_mutated_offsets           |      1 |      0 |       0 |        1 |
| tests/test_permute_copy.py                           | test_permute_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_default                                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_no_opmath                                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_int_to_float                                          |      1 |      0 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_always_bool                                           |      1 |      0 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_complex_to_long                                       |      1 |      0 |       0 |        1 |
| tests/test_pointwise_type_promotion.py               | test_type_promotion_bool_to_long                                          |      1 |      0 |       0 |        1 |
| tests/test_prelu_kernel_backward.py                  | test_prelu_kernel_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_prelu_kernel_backward.py                  | test_prelu_kernel_backward_per_channel                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_lstm.py                         | test_accuracy_quantized_lstm                                              |      1 |      0 |       0 |        1 |
| tests/test_quantized_lstm.py                         | test_accuracy_quantized_lstm_bidirectional                                |      1 |      0 |       0 |        1 |
| tests/test_quantized_lstm.py                         | test_accuracy_quantized_lstm_no_bias                                      |      1 |      0 |       0 |        1 |
| tests/test_randint_like.py                           | test_randint_like                                                         |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d.py                       | test_reflection_pad1d                                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d.py                       | test_reflection_pad1d_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_relu6_.py                                 | test_relu6_                                                               |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d.py                      | test_replication_pad2d                                                    |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d.py                      | test_replication_pad2d_out                                                |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d.py                      | test_replication_pad2d_3d_input                                           |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                 | test_resize                                                               |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                 | test_resize_                                                              |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                | test_deg2rad                                                              |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                | test_deg2rad_                                                             |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                | test_deg2rad_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                | test_deg2rad_out_byte                                                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise_functional.py            | test_rrelu_with_noise_functional                                          |      1 |      0 |       0 |        1 |
| tests/test_scalar_tensor.py                          | test_scalar_tensor                                                        |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm                                                    |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_fp8_core                                           |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_fp8_encodings                                      |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_scale_before_output_cast                           |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_reduction_addressing                               |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_lengths                                               |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_offsets                                               |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_lengths                                      |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_lengths_out                                           |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_offsets_out                                           |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_lengths_out                                  |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_offsets_out                                  |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_offsets                                      |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_indices_unsupported                                   |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                                | test_sigmoid                                                              |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                                | test_sigmoid_                                                             |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                                | test_sigmoid_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_slice_backward.py                         | test_slice_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_slice_backward.py                         | test_slice_backward_oob_end                                               |      1 |      0 |       0 |        1 |
| tests/test_slice_backward.py                         | test_slice_backward_oob_start                                             |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                         | test_smooth_l1_loss                                                       |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                         | test_smooth_l1_loss_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                         | test_smooth_l1_loss_backward_scalar_grad_output                           |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                         | test_smooth_l1_loss_backward_beta_zero_equal_inputs_cuda_behavior         |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                         | test_smooth_l1_loss_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                         | test_smooth_l1_loss_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                         | test_smooth_l1_loss_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                         | test_smooth_l1_loss_out_reduced                                           |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                         | test_smooth_l1_loss_functional                                            |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                         | test_smooth_l1_loss_negative_beta                                         |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                         | test_smooth_l1_loss_backward_negative_beta                                |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_softshrink_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                   | test_sparse_sampled_addmm                                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                   | test_sparse_sampled_addmm_large                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                   | test_sparse_sampled_addmm_out                                             |      1 |      0 |       0 |        1 |
| tests/test_special_bessel_j1.py                      | test_special_bessel_j1                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_entr.py                           | test_special_entr                                                         |      1 |      0 |       0 |        1 |
| tests/test_batch_norm.py                             | test_native_batch_norm                                                    |      1 |      0 |       0 |        1 |
| tests/test_batch_norm.py                             | test_batch_norm                                                           |      1 |      0 |       0 |        1 |
| tests/test_batch_norm.py                             | test_batch_norm_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_non_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_negative                                               |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_nan_inf                                                |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_small_values                                           |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1                                           |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_out                                       |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_u.py | test_special_shifted_chebyshev_polynomial_u                               |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_u.py | test_special_shifted_chebyshev_polynomial_u_scalar_n                      |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_u.py | test_special_shifted_chebyshev_polynomial_u_                              |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                           | test_logcumsumexp                                                         |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                           | test_logcumsumexp_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                           | test_logcumsumexp_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                           | test_logcumsumexp_backward_autograd_chain                                 |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                           | test_logcumsumexp_backward_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                           | test_logcumsumexp_backward_negative_and_middle_dim                        |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                           | test_logcumsumexp_backward_wide_range                                     |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                           | test_logcumsumexp_backward_zero_length                                    |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                           | test_logcumsumexp_backward_scalar_input                                   |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                           | test_logcumsumexp_backward_use_gems_entry                                 |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                               | test_rnn_relu                                                             |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                               | test_rnn_relu_direct_wrapper                                              |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                               | test_rnn_relu_direct_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                               | test_rnn_relu_large_hidden                                                |      1 |      0 |       0 |        1 |
| tests/test_sum_to_size.py                            | test_sum_to_size                                                          |      1 |      0 |       0 |        1 |
| tests/test_sum_to_size.py                            | test_sum_to_size_extreme                                                  |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | test_linspace                                                             |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_dtype_and_endpoints                         |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_cpu_allocation_options                      |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_default_and_meta_device                     |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_invalid_zero_endpoints                      |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_existing_step_rejection                     |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_no_fill_launch_and_fresh_output             |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_meta_endpoints                              |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_meta_endpoint_rank_validation               |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_meta_allocation_options                     |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                               | TestGenericLinspaceEmpty.test_meta_sparse_layout_rejected                 |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                         | test_typed_pointer                                                        |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                         | test_typed_pointer_reinterpret_with_offset                                |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                         | test_typed_pointer_as_is                                                  |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                         | test_strided_buffer_slice                                                 |      1 |      0 |       0 |        1 |
| tests/test_threshold.py                              | test_threshold                                                            |      1 |      0 |       0 |        1 |
| tests/test_threshold.py                              | test_threshold_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices                                                         |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices                                                         |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_default_options                                         |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_default_options                                         |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_sparse_int64_extremes                                   |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_sparse_int64_extremes                                   |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_far_offset_fast_paths                                   |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_far_offset_fast_paths                                   |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_int32_emitted_value_boundary                            |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_int32_emitted_value_boundary                            |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_rejects_unrepresentable_int32_value                     |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_rejects_unrepresentable_int32_value                     |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_invalid_arguments                                       |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_invalid_arguments                                       |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_rejects_size_overflow                                   |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_rejects_size_overflow                                   |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_rejects_allocation_size_overflow                        |      1 |      0 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_rejects_allocation_size_overflow                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                        | test_model_loaded_once_per_version                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                        | test_proposer_cache_separates_outer_package_versions                      |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                          | test_w4a8_g128_matches_reference                                          |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                          | test_w4a8_g128_decode_is_repeatable                                       |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_int8.py                    | test_rms_norm_w8a16_int8                                                  |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_int8.py                    | test_rms_norm_w8a16_int8_ragged_shapes                                    |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_w8a16_fp8                                                       |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_w8a16_fp8_grouped_scale_nvidia                                  |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_w8a16_fp8_row_scale                                             |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_edges                                                       |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_all_encodings                                               |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_empty                                                       |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_strides_graph_and_ties                                      |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_validation                                                  |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_partition_tails                                             |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_single_group_scales                                         |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_ascend                                                      |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_edges_ascend                                                |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_maximum_row_ascend                                          |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_all_finite_encodings_ascend                                 |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_graph_replay_changed_inputs_ascend                          |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_large_cutoff_ties_and_zero_scale_ascend                     |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_unaligned_storage_and_current_stream_ascend                 |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_large_k_ascend                                              |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_over_sort_capacity_ascend                                   |      0 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_output_dtype_and_strides_ascend                             |      0 |      0 |       1 |        1 |
| tests/test_addbmm_.py                                | test_accuracy_addbmm_                                                     |      0 |      1 |       0 |        1 |
| TOTAL                                                |                                                                           |    420 |      1 |      26 |      447 |
|                     filepath                      |                               function                               | passed | skipped | SUBTOTAL |
| ------------------------------------------------- | -------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_trunc_divide.py                        | test_trunc_div                                                       |      1 |       0 |        1 |
| tests/test_trunc_divide.py                        | test_trunc_divide_                                                   |      1 |       0 |        1 |
| tests/test_trunc_divide.py                        | test_trunc_divide_scalar_scalar                                      |      1 |       0 |        1 |
| tests/test_trunc_divide.py                        | test_trunc_divide_tensor_int                                         |      1 |       0 |        1 |
| tests/test_trunc_divide.py                        | test_trunc_divide_tensor_scalar_int                                  |      1 |       0 |        1 |
| tests/test_trunc_divide.py                        | test_trunc_div_scalar_tensor_int                                     |      1 |       0 |        1 |
| tests/test_uniform.py                             | test_uniform_                                                        |      1 |       0 |        1 |
| tests/test_uniform.py                             | test_uniform                                                         |      1 |       0 |        1 |
| tests/test_uniform.py                             | test_uniform_rejects_inverted_interval                               |      1 |       0 |        1 |
| tests/test_uniform.py                             | test_uniform_upper_bound_zero                                        |      1 |       0 |        1 |
| tests/test_unsafe_index.py                        | test_unsafe_index                                                    |      1 |       0 |        1 |
| tests/test_unsafe_index.py                        | test_unsafe_index_with_none_and_tensor                               |      1 |       0 |        1 |
| tests/test_unsafe_index.py                        | test_unsafe_index_error_bad_index_dtype                              |      1 |       0 |        1 |
| tests/test_unsafe_index.py                        | test_unsafe_index_error_non_broadcastable_indices                    |      1 |       0 |        1 |
| tests/test_unsafe_index.py                        | test_unsafe_index_error_empty_indices                                |      1 |       0 |        1 |
| tests/test_unsafe_index.py                        | test_unsafe_index_error_too_many_indices                             |      1 |       0 |        1 |
| tests/test_unsafe_index.py                        | test_unsafe_index_non_contiguous_input                               |      1 |       0 |        1 |
| tests/test_unsafe_index.py                        | test_unsafe_index_non_contiguous_input_with_none                     |      1 |       0 |        1 |
| tests/test_unsafe_index.py                        | test_unsafe_index_zero_dim_index_negative                            |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py               | test_upsample_bicubic2d_aa                                           |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py               | test_upsample_bicubic2d_aa_backward                                  |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                   | test_upsample_linear1d_boundaries                                    |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                   | test_upsample_linear1d_backward                                      |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                   | test_upsample_linear1d_backward_bfloat16_cancellation                |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d.py            | test_upsample_nearest_exact2d                                        |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d.py            | test_upsample_nearest_exact2d_out                                    |      1 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py | test_batch_norm_gather_stats_with_counts                             |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy                                      |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_dtype_mapping                        |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_values                               |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_noncontiguous                        |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_transposed                           |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_high_rank_noncontiguous              |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_expanded                             |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_storage_offset                       |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_1d_strided                           |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_independent_storage                  |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_conj                                 |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_empty                                |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_zero_dim                             |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                   | test_accuracy_view_as_real_copy_error_paths                          |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward                             |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_requires_contiguous         |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_rejects_invalid_dim         |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_empty_reduction             |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_special_norms               |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py | test_weight_norm_differentiable_backward_double_backward             |      1 |       0 |        1 |
| tests/test_zeros_like.py                          | test_zeros_like                                                      |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims_                                                       |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__negative_dims                                         |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__non_contiguous                                        |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__scalar_and_empty                                      |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__aliasing                                              |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__version_counter                                       |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__version_counter_identity                              |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__invalid_dims                                          |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__expanded_overlap                                      |      1 |       0 |        1 |
| tests/test_swapdims_.py                           | test_swapdims__int_dtypes                                            |      1 |       0 |        1 |
| tests/test_linalg_cholesky.py                     | test_linalg_cholesky                                                 |      1 |       0 |        1 |
| tests/test_linalg_cholesky.py                     | test_linalg_cholesky_upper                                           |      1 |       0 |        1 |
| tests/test_linalg_cholesky.py                     | test_linalg_cholesky_batch                                           |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                | test_bitwise_right_shift_                                            |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                | test_bitwise_right_shift__shapes                                     |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                | test_bitwise_right_shift__ranges                                     |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                | test_bitwise_right_shift__counts                                     |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                | test_bitwise_right_shift__broadcast                                  |      1 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                | test_bitwise_right_shift__bools                                      |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                          | test_te_rmsnorm_fwd                                                  |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                          | test_te_rmsnorm_fwd_n1                                               |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                          | test_te_rmsnorm_fwd_vs_te                                            |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                          | test_te_rmsnorm_bwd                                                  |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                          | test_te_rmsnorm_bwd_vs_te                                            |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution                                      |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_kernel_size                          |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_padding_stride                       |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_default_stride                       |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_bias                                 |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_out                                  |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_noncontiguous                        |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_backward                             |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_special_values                       |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_unsupported_dtype                    |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_invalid_input_shape                  |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_invalid_weight_shape                 |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_negative_padding                     |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_negative_stride                      |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_non_tensor_weight                    |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py          | test_nnpack_spatial_convolution_nonsquare_kernel                     |      1 |       0 |        1 |
| tests/test_cast_Double.py                         | test_cast_Double                                                     |      1 |       0 |        1 |
| tests/test_cast_Double.py                         | test_cast_Double_strided                                             |      1 |       0 |        1 |
| tests/test_cast_Double.py                         | test_cast_Double_special_values                                      |      1 |       0 |        1 |
| tests/test_cast_Double.py                         | test_cast_Double_integer_limits                                      |      1 |       0 |        1 |
| tests/test_cast_Double.py                         | test_cast_Double_autograd                                            |      1 |       0 |        1 |
| tests/test_cast_Double.py                         | test_cast_Double_complex                                             |      1 |       0 |        1 |
| tests/test_cast_Double.py                         | test_cast_Double_negative_view                                       |      1 |       0 |        1 |
| tests/test_cast_Double.py                         | test_cast_Double_cpu                                                 |      1 |       0 |        1 |
| tests/test_cast_Double.py                         | test_cast_Double_sparse                                              |      1 |       0 |        1 |
| tests/test_cast_Float.py                          | test_cast_Float                                                      |      1 |       0 |        1 |
| tests/test_cast_Float.py                          | test_cast_Float_strided                                              |      1 |       0 |        1 |
| tests/test_cast_Float.py                          | test_cast_Float_special_values                                       |      1 |       0 |        1 |
| tests/test_cast_Float.py                          | test_cast_Float_integer_limits                                       |      1 |       0 |        1 |
| tests/test_cast_Float.py                          | test_cast_Float_autograd                                             |      1 |       0 |        1 |
| tests/test_cast_Float.py                          | test_cast_Float_complex                                              |      1 |       0 |        1 |
| tests/test_cast_Float.py                          | test_cast_Float_negative_view                                        |      1 |       0 |        1 |
| tests/test_cast_Float.py                          | test_cast_Float_cpu                                                  |      1 |       0 |        1 |
| tests/test_cast_Float.py                          | test_cast_Float_sparse                                               |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                      | test_linalg__powsum                                                  |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                      | test_linalg__powsum_dtype_and_public_api                             |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                      | test_linalg__powsum_integer_input_with_float_dtype                   |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                      | test_linalg__powsum_complex                                          |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                      | test_linalg__powsum_empty                                            |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                      | test_linalg__powsum_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                      | test_linalg__powsum_scalar                                           |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                      | test_linalg__powsum_special_values                                   |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                      | test_linalg__powsum_invalid_dim                                      |      1 |       0 |        1 |
| tests/test_frac.py                                | test_frac                                                            |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_1d                                            |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_1d_dilation                                   |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_2d                                            |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_large_kernel                                  |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_2d_dilation                                   |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_2d_asymmetric                                 |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_3d                                            |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_3d_dilation                                   |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_1d_asymmetric                                 |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_3d_asymmetric                                 |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_channel_counts_2d                             |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_channel_counts_1d_3d                          |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_pointwise_escape                              |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_scalar_params                                 |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_output_shape                                  |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_output_shape_grid                             |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_non_contiguous_input                          |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_non_contiguous_weight                         |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_interface                                     |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_edge_cases                                    |      1 |       0 |        1 |
| tests/test_cudnn_convolution.py                   | test_cudnn_convolution_invalid_ndim                                  |      1 |       0 |        1 |
| tests/test_w8a8_block_fp8_matmul.py               | test_w8a8_block_fp8_matmul                                           |      1 |       0 |        1 |
| tests/test_randn.py                               | test_randn                                                           |      1 |       0 |        1 |
| tests/test_randn.py                               | test_randn_large_output_offsets                                      |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_broadcast                                          |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_out                                                |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_tensor_scalar                                      |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_tensor_scalar_out                                  |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_scalar_tensor                                      |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_scalar_tensor_out                                  |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_special_values                                     |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_numerical_regimes                                  |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_negative_noninteger_q                              |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_integer_promotion                                  |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_half_bfloat16_promotion                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_rejects_native_low_precision                       |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_out_exact_alias                                    |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_out_partial_overlap_rejected                       |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_out_casts_after_float_compute                      |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_q_gradient                                         |      1 |       0 |        1 |
| tests/test_special_zeta.py                        | test_special_zeta_x_gradient_is_not_implemented                      |      1 |       0 |        1 |
| tests/test_enable_api.py                          | test_enable                                                          |      1 |       0 |        1 |
| tests/test_enable_api.py                          | test_enable_with_exclude                                             |      1 |       0 |        1 |
| tests/test_enable_api.py                          | test_only_enable                                                     |      1 |       0 |        1 |
| tests/test_enable_api.py                          | test_only_enable_with_yaml                                           |      1 |       0 |        1 |
| tests/test_enable_api.py                          | test_only_enable_default                                             |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler                                                    |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_oh_ne_iw                                           |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_nearest_half_integer                               |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_dim_one_reflection                                 |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_5d                                                 |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_5d_varied_output                                   |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_out_of_range_grid                                  |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_empty_output                                       |      1 |       0 |        1 |
| tests/test_grid_sampler.py                        | test_grid_sampler_error_paths                                        |      1 |       0 |        1 |
| tests/test_neg.py                                 | test_neg                                                             |      1 |       0 |        1 |
| tests/test_neg.py                                 | test_neg_                                                            |      1 |       0 |        1 |
| tests/test_bmm.py                                 | test_bmm                                                             |      1 |       0 |        1 |
| tests/test_bmm.py                                 | test_bmm_out                                                         |      1 |       0 |        1 |
| tests/test_bmm.py                                 | test_bmm_empty_dimensions                                            |      1 |       0 |        1 |
| tests/test_bmm.py                                 | test_bmm_out_empty_dimensions                                        |      1 |       0 |        1 |
| tests/test_bmm.py                                 | test_bmm_empty_dimensions_reject_mismatch                            |      1 |       0 |        1 |
| tests/test_diff.py                                | test_diff                                                            |      1 |       0 |        1 |
| tests/test_diff.py                                | test_diff_3d                                                         |      1 |       0 |        1 |
| tests/test_diff.py                                | test_diff_prepend_append                                             |      1 |       0 |        1 |
| tests/test_diff.py                                | test_diff_second_order_rounding                                      |      1 |       0 |        1 |
| tests/test_index_copy_.py                         | test_index_copy                                                      |      1 |       0 |        1 |
| tests/test_index_copy_.py                         | test_index_copy_                                                     |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros                                                       |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_inherits_metadata                                     |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_source_is_not_read_or_mutated                         |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_dtype_override                                        |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_explicit_device                                       |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_sparse_layout                                         |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_size_argument_forms                                   |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_bool_extent                                           |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_out                                                   |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_out_resizes_buffer                                    |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_out_writes_through_strided_buffer                     |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_empty_source_still_supplies_defaults                  |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_rejects_non_tensor_self                               |      1 |       0 |        1 |
| tests/test_new_zeros.py                           | test_new_zeros_rejects_non_sequence_size                             |      1 |       0 |        1 |
| tests/test_where_self_out.py                      | test_where_self                                                      |      1 |       0 |        1 |
| tests/test_where_self_out.py                      | test_where_self_scalar                                               |      1 |       0 |        1 |
| tests/test_where_self_out.py                      | test_where_self_scalar_other                                         |      1 |       0 |        1 |
| tests/test_where_self_out.py                      | test_where_self_out                                                  |      1 |       0 |        1 |
| tests/test_where_self_out.py                      | test_where_self_out_cross_device                                     |      1 |       0 |        1 |
| tests/test_where_self_out.py                      | test_where_uniform_condition_strided_storage                         |      1 |       0 |        1 |
| tests/test_where_self_out.py                      | test_where_uniform_condition_boundaries                              |      1 |       0 |        1 |
| tests/test_where_self_out.py                      | test_where_uniform_condition_scalar                                  |      1 |       0 |        1 |
| tests/test_where_self_out.py                      | test_where_invalid_broadcast_raises_runtime_error                    |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py   | test_upsample_nearest_exact1d_backward                               |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py   | test_upsample_nearest_exact1d_backward_with_scale                    |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py   | test_upsample_nearest_exact1d_backward_grad_input                    |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py   | test_upsample_nearest_exact1d_backward_empty                         |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py   | test_upsample_nearest_exact1d_backward_uint8                         |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py   | test_upsample_nearest_exact1d_backward_invalid_size                  |      1 |       0 |        1 |
| tests/test_log2.py                                | test_log2                                                            |      1 |       0 |        1 |
| tests/test_log2.py                                | test_log2_forward_requires_grad                                      |      1 |       0 |        1 |
| tests/test_log2.py                                | test_log2_backward                                                   |      1 |       0 |        1 |
| tests/test_log2.py                                | test_log2_backward_special_values                                    |      1 |       0 |        1 |
| tests/test_log2.py                                | test_log2_backward_non_contiguous                                    |      1 |       0 |        1 |
| tests/test_log2.py                                | test_log2_backward_permuted_3d                                       |      1 |       0 |        1 |
| tests/test_log2.py                                | test_log2_                                                           |      1 |       0 |        1 |
| tests/test_lstm.py                                | test_lstm                                                            |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py            | test_cudnn_attention_backward                                        |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py            | test_cudnn_attention_backward_dropout_pos_rejected                   |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py            | test_cudnn_attention_backward_dropout_neg_degrades_to_zero           |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py            | test_cudnn_attention_backward_attn_bias_shapes                       |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py            | test_cudnn_attention_backward_dual_dim_bias                          |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py            | test_cudnn_attention_backward_onesided_cumseq_rejected               |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py            | test_cudnn_attention_backward_varlen_rejected                        |      1 |       0 |        1 |
| tests/test_cudnn_attention_backward.py            | test_cudnn_attention_backward_value_head_dim                         |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                     | test_cumsum_backward                                                 |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                     | test_cumsum_backward_autograd_chain                                  |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                     | test_cumsum_backward_non_contiguous                                  |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                     | test_cumsum_backward_middle_and_negative_dim                         |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                     | test_cumsum_backward_empty                                           |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                     | test_cumsum_backward_scalar_input                                    |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                     | test_cumsum_backward_use_gems_entry                                  |      1 |       0 |        1 |
| tests/test_dreglu.py                              | test_dreglu                                                          |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py  | test_empty_per_channel_affine_quantized                              |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py  | test_empty_per_channel_affine_quantized_axis                         |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py  | test_empty_per_channel_affine_quantized_float_zero_points            |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py  | test_empty_per_channel_affine_quantized_device_default_cpu           |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py  | test_empty_per_channel_affine_quantized_memory_format                |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py  | test_empty_per_channel_affine_quantized_requires_quantized_dtype     |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py  | test_empty_per_channel_affine_quantized_rejects_bad_qparams          |      1 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py  | test_empty_per_channel_affine_quantized_rejects_string_memory_format |      1 |       0 |        1 |
| tests/test_float_power.py                         | test_float_power_tensor_tensor                                       |      1 |       0 |        1 |
| tests/test_float_power.py                         | test_float_power_tensor_tensor_noncontiguous_and_special_values      |      1 |       0 |        1 |
| tests/test_float_power.py                         | test_float_power_tensor_scalar                                       |      1 |       0 |        1 |
| tests/test_float_power.py                         | test_float_power_scalar_tensor                                       |      1 |       0 |        1 |
| tests/test_float_power.py                         | test_float_power_tensor_tensor_out                                   |      1 |       0 |        1 |
| tests/test_float_power.py                         | test_float_power_tensor_scalar_out                                   |      1 |       0 |        1 |
| tests/test_float_power.py                         | test_float_power_scalar_tensor_out                                   |      1 |       0 |        1 |
| tests/test_float_power.py                         | test_float_power_tensor_tensor_out_noncontiguous                     |      1 |       0 |        1 |
| tests/test_float_power.py                         | test_float_power_out_rejects_non_double_output                       |      1 |       0 |        1 |
| tests/test_gelu.py                                | test_gelu                                                            |      1 |       0 |        1 |
| tests/test_gelu.py                                | test_gelu_backward                                                   |      1 |       0 |        1 |
| tests/test_gelu.py                                | test_gelu_                                                           |      1 |       0 |        1 |
| tests/test_cat.py                                 | test_cat                                                             |      1 |       0 |        1 |
| tests/test_cat.py                                 | test_cat_empty_tensor                                                |      1 |       0 |        1 |
| tests/test_cat.py                                 | test_cat_out_matches_reference                                       |      1 |       0 |        1 |
| tests/test_cat.py                                 | test_cat_single_input_is_a_copy                                      |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                      | test__linalg_eigvals                                                 |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                      | test__linalg_eigvals_complex                                         |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                      | test__linalg_eigvals_batched                                         |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                      | test_linalg_eigvals                                                  |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                      | test_linalg_eigvals_out                                              |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                      | test_linalg_eigvals_out_resize                                       |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                      | test_linalg_eigvals_out_dtype_mismatch                               |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                      | test_linalg_eigvals_out_non_contiguous                               |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                      | test_linalg_eigvals_out_float64                                      |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d                                                    |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward                                           |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward_public_entry                              |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward_unbatched                                 |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward_non_contiguous_grad_output                |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward_conflicting_indices                       |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_backward_dispatch                                  |      1 |       0 |        1 |
| tests/test_max_unpool2d.py                        | test_max_unpool2d_rejects_indices_shape_mismatch                     |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean                                                         |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_dim                                                     |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_multi_dim                                               |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_dim_out                                                 |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_edge                                                    |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_empty_and_dtype                                         |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_zero_sized_free_dimensions                              |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_real_input_complex_output                               |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_dtype_downcast                                          |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_invalid_dims                                            |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_out_resizes_and_returns_out                             |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_out_dtype_downcast                                      |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_out_rejects_explicit_dtype_mismatch                     |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_out_rejects_device_mismatch                             |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_complex_input                                           |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_complex_and_autograd                                    |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_backward_all_nan_slice                                  |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_out_rejects_autograd                                    |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_complex_input_real_dtype                                |      1 |       0 |        1 |
| tests/test_nanmean.py                             | test_nanmean_backward_dim                                            |      1 |       0 |        1 |
| tests/test_per_token_group_quant_fp8.py           | test_per_token_group_quant_fp8                                       |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py            | test_sparse_broadcast_to_copy_identity                               |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py            | test_sparse_broadcast_to_copy_prepend                                |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py            | test_sparse_broadcast_to_copy_expand_sparse_dim                      |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py            | test_sparse_broadcast_to_copy_uncoalesced                            |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py            | test_sparse_broadcast_to_copy_materialises_fresh_storage             |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py            | test_sparse_broadcast_to_copy_out                                    |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                   | test_upsample_linear1d                                               |      0 |       1 |        1 |
| tests/test_zeros_like.py                          | test_zeros_like_launch_core_dim_limit                                |      0 |       1 |        1 |
| tests/test_zeros_like.py                          | test_zeros_like_factory_capped_grid_exact                            |      0 |       1 |        1 |
| tests/test_zeros_like.py                          | test_zeros_like_ascend_review_options                                |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                       | test_scaled_mm_v2                                                    |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                       | test_scaled_mm_v2_bias                                               |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                       | test_scaled_mm_v2_vs_torch                                           |      0 |       1 |        1 |
| tests/test_bmm.py                                 | test_bmm_w8a8_fp8                                                    |      0 |       1 |        1 |
| tests/test_diff.py                                | test_diff_slow_path_bounds                                           |      0 |       1 |        1 |
| tests/test_diff.py                                | test_diff_fast_path_tail                                             |      0 |       1 |        1 |
| tests/test_diff.py                                | test_diff_strided_input                                              |      0 |       1 |        1 |
| tests/test_diff.py                                | test_diff_empty_boundaries                                           |      0 |       1 |        1 |
| tests/test_diff.py                                | test_diff_zero_order_copy                                            |      0 |       1 |        1 |
| tests/test_diff.py                                | test_diff_large_second_order                                         |      0 |       1 |        1 |
| tests/test_diff.py                                | test_diff_graph_replay                                               |      0 |       1 |        1 |
| tests/test_diff.py                                | test_diff_launch_boundaries                                          |      0 |       1 |        1 |
| tests/test_where_self_out.py                      | test_where_uniform_condition_overlapping_output_rejected             |      0 |       1 |        1 |
| tests/test_where_self_out.py                      | test_where_uniform_condition_graph_reloads_inputs                    |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py            | test_cudnn_attention_backward_scale                                  |      0 |       1 |        1 |
| tests/test_gelu.py                                | test_gelu_ascend_config                                              |      0 |       1 |        1 |
| tests/test_gelu.py                                | test_gelu_tile_boundaries                                            |      0 |       1 |        1 |
| tests/test_gelu.py                                | test_gelu_finite_edge_accuracy                                       |      0 |       1 |        1 |
| tests/test_gelu.py                                | test_gelu_layout_and_storage                                         |      0 |       1 |        1 |
| tests/test_gelu.py                                | test_gelu_public_api_accuracy                                        |      0 |       1 |        1 |
| tests/test_gelu.py                                | test_gelu_forward_backward_against_autograd                          |      0 |       1 |        1 |
| tests/test_gelu.py                                | test_gelu_more_than_65535_tiles                                      |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                | test_scaled_grouped_mm_v2                                            |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                | test_scaled_grouped_mm_v2_tensor_wise                                |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                | test_scaled_grouped_mm_v2_out_dtype_default                          |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                | test_scaled_grouped_mm_v2_use_fast_accum                             |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                | test_scaled_grouped_mm_v2_rejects_bias                               |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                | test_scaled_grouped_mm_v2_matches_native                             |      0 |       1 |        1 |
| TOTAL                                             |                                                                      |    307 |      32 |      339 |
