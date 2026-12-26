|                           filepath                            |                                  function                                   | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------------------- | --------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_runtime.py                                | tests/ppu/test_gemm_runtime.py                                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_training_cli_requires_config_and_variant                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_training_cli_rejects_unsafe_variant                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_training_cli_rejects_negative_progress_interval                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_status_and_disabled_progress_have_explicit_output_contract             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_training_rejects_same_platform_with_different_architectures            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_training_exports_platform_identity_and_retained_architecture           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_routed_training_separates_model_dtype_groups                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_routed_training_excludes_unsupported_rows                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_routed_training_does_not_export_empty_or_failed_collection             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_collection_rows_are_flattened_to_streaming_training_jsonl              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_mul_collection_rows_reuse_derived_variant_inputs                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_collection_failure_uses_workload_not_model_input_dimensions            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_collection_failure_reports_missing_workload_dimensions                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_generic_config_timing_serialization_uses_triton_quantile_order         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_generic_config_progress_interval_handles_environment_values            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_worker_log_forwarding_buffers_partial_lines                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                         | test_worker_environment_contains_device_and_database_overrides              |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_addmv_kl3.py                             | test_addmv_empty_backward_nonfinite                                         |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                           | test_acosh__fp8                                                             |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                           | test_acosh_backward_fused_kernel_count                                      |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                           | test_acosh_inplace_backward_registered_dispatch                             |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                           | test_acosh_inplace_fused_forward_kernel_count                               |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                           | test_acosh_inplace_backward_fused_kernel_count                              |      0 |      0 |       1 |        1 |
| tests/test_addr.py                                            | test_addr_backward_fused_kernel_count                                       |      0 |      0 |       1 |        1 |
| tests/test_arange.py                                          | test_arange_fp64_scalar_bits                                                |      0 |      0 |       1 |        1 |
| tests/test_arctan_.py                                         | test_arctan_range_fp8                                                       |      0 |      0 |       1 |        1 |
| tests/test_arctan_.py                                         | test_arctan_special_values_fp8                                              |      0 |      0 |       1 |        1 |
| tests/test_cauchy_backward_.py                                | test_zero_backward_cached_launch_uses_forward_stream                        |      0 |      0 |       1 |        1 |
| tests/test_conj.py                                            | test_conj                                                                   |      0 |      0 |       1 |        1 |
| tests/test_conj.py                                            | test__conj                                                                  |      0 |      0 |       1 |        1 |
| tests/test_conj.py                                            | test__conj_returns_zero_copy_conjugate_view                                 |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_fp16_input_weight_same_shape                          |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_fp16_unaligned_input                                  |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                            | test_copy_singleton_nonunit_stride                                          |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                            | test_copy_inplace_float8_e8m0fnu                                            |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                            | test_copy_inplace_float8_e8m0fnu_to_float32                                 |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                            | test_copy_functional_float8                                                 |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                            | test_thead_copy_runtime_row_strides                                         |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                  | test_accuracy_cslt_sparse_mm                                                |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                  | test_accuracy_cslt_sparse_mm_with_alpha                                     |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                  | test_accuracy_cslt_sparse_mm_transpose                                      |      0 |      0 |       1 |        1 |
| tests/test_erfinv_.py                                         | test_erfinv__fp8                                                            |      0 |      0 |       1 |        1 |
| tests/test_erfinv_.py                                         | test_erfinv_fp8_range                                                       |      0 |      0 |       1 |        1 |
| tests/test_erfinv_.py                                         | test_erfinv__fp8_range                                                      |      0 |      0 |       1 |        1 |
| tests/test_flipud.py                                          | test_accuracy_flipud_complex                                                |      0 |      0 |       1 |        1 |
| tests/test_flipud.py                                          | test_accuracy_flipud_noncontiguous                                          |      0 |      0 |       1 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh__unsupported_dtype                                            |      0 |      0 |       1 |        1 |
| tests/test_hygon_flash_dropout.py                             | test_hygon_native_dropout_backward                                          |      0 |      0 |       1 |        1 |
| tests/test_hygon_flash_dropout.py                             | test_hygon_dropout_capability_guards                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_residual_f64                                                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_no_tle_fallback                                                        |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_dtype_and_endpoints                           |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_cpu_allocation_options                        |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_default_and_meta_device                       |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_invalid_zero_endpoints                        |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_existing_step_rejection                       |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_no_fill_launch_and_fresh_output               |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_endpoints                                |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_endpoint_rank_validation                 |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_allocation_options                       |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_sparse_layout_rejected                   |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4                                            |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4_nonfinite                                  |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4_stable_lu                                  |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4_pathological                               |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_rejects_complex                                                 |      0 |      0 |       1 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_complex                                                 |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_rejects_mismatched_k_before_launch                       |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_valid_dimensions_match_reference                         |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_matches_fp64_and_keeps_default_configs                   |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_registered_aten_path                                     |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_tuned_linear_capture_and_two_replays                                   |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_parameter_metadata_and_values_preserved                                |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_selection_exclusion_branches                                    |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_selection_metadata_rejections                                          |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_tuned_numerical_boundaries                                             |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_tuned_nonfinite_inputs                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8.py                                         | test_mm_w8a8_mthreads_long_k_tail                                           |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8.py                                         | test_mm_w8a8_mthreads_long_k_fp32                                           |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_special_values                                        |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_storage_offset                                        |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_fallback                                              |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_scalar_delegates                                      |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_metadata_delegates                                    |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_nondefault_stream                                                      |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_neg_graph_operator_registration                                        |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_neg_compiled_cuda_graph_replays_new_values                             |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_neg_nan_payloads_and_signaling_bits                                    |      0 |      0 |       1 |        1 |
| tests/test_normal_backward.py                                 | test_nondefault_stream                                                      |      0 |      0 |       1 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_lazy_conj_bit_forwarded                                        |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_int64_index                                           |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multiprocess                                     |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_tensor_tensor                                      |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_tensor_scalar                                      |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_broadcast                                          |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_mixed_real_complex                                 |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_tensor_tensor                                            |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_tensor_scalar                                            |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_broadcast                                                |      0 |      0 |       1 |        1 |
| tests/test_real.py                                            | test_real_autograd_view_relation                                            |      0 |      0 |       1 |        1 |
| tests/test_real.py                                            | test_real_conjugate_nonleaf_inplace_view_replay                             |      0 |      0 |       1 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_current_stream_and_hooks                                      |      0 |      0 |       1 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                 | test_reference_is_timed_on_both_sides                                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                 | test_missing_reference_is_an_error                                          |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                 | test_custom_execution_must_explicitly_support_contract                      |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                 | test_candidate_timer_cannot_be_omitted                                      |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py                 | test_timer_must_actually_invoke_reference                                   |      1 |      0 |       0 |        1 |
| tests/test__list_to_tensor.py                                 | test_accuracy__list_to_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test__transformer_encoder_layer_fwd.py                  | test__transformer_encoder_layer_fwd                                         |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh                                                                  |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_int_promote                                                      |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_special_values                                                   |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh__integer_rejects                                                 |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_inplace_strided                                                  |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_backward_registered_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_backward_special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_backward_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_backward_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_backward_                                                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_inplace_backward_special_values                                  |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_inplace_backward_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_inplace_rejects_leaf_without_writing                             |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_inplace_rejects_expanded_write                                   |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_inplace_version                                                  |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                           | test_acosh_inplace_backward_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d_backward.py                    | test_adaptive_max_pool2d_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_addbmm_.py                                         | test_accuracy_addbmm_                                                       |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                            | test_addr                                                                   |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                            | test_addr_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                            | test_addr_backward_registered_dispatch                                      |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                            | test_addr_backward_broadcast_input                                          |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                            | test_addr_backward_single_input                                             |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                            | test_addr_backward_noncontiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                            | test_addr_backward_empty_dimensions                                         |      1 |      0 |       0 |        1 |
| tests/test_alpha_dropout_.py                                  | test_alpha_dropout_                                                         |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                          | test_arange                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                          | test_arange_default_floating_dtype                                          |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                          | test_arange_scalar_conversion_and_length                                    |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                         | test_arctan                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                         | test_arctan_                                                                |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                         | test_arctan_byte_promote                                                    |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                         | test_arctan__integer_rejects                                                |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                         | test_arctan_range                                                           |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                         | test_arctan_int_promote                                                     |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                         | test_arctan_broadcast                                                       |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                         | test_arctan_noncontig                                                       |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                         | test_arctan_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                         | test_arctan_zero_size                                                       |      1 |      0 |       0 |        1 |
| tests/test_ascend_routed_operator_launches.py                 | test_launch_uses_each_tensor_device                                         |      1 |      0 |       0 |        1 |
| tests/test_ascend_routed_operator_launches.py                 | test_rsub_uses_a_positive_grid_without_core_metadata                        |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__range                                                           |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__inplace_identity                                                |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__noncontiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__zero_size                                                       |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__ascend_poles_and_signed_zero                                    |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__ascend_dynamic_view                                             |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__ascend_grid_stride                                              |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__ascend_reject_overlapping_writes                                |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__ascend_strided_launch_reuse                                     |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__ascend_crossover                                                |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__ascend_strided_guards                                           |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__ascend_wave_boundary                                            |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__reject_before_mutation                                          |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__reject_integer                                                  |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__saved_values_and_negative_gradient                              |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                          | test_atanh__saved_output_version                                            |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_.py                                        | test_baddbmm_                                                               |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_update_stats.py                         | test_batch_norm_update_stats                                                |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                            | test_binary_cross_entropy                                                   |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                            | test_binary_cross_entropy_weight                                            |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                            | test_binary_cross_entropy_out                                               |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                            | test_binary_cross_entropy_boundary                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                             | test_bitwise_left_shift_                                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                             | test_bitwise_left_shift__shapes                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                             | test_bitwise_left_shift__ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                             | test_bitwise_left_shift__counts                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                             | test_bitwise_left_shift__broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                             | test_bitwise_left_shift__bools                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                       | test_bitwise_xor_scalar_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                       | test_bitwise_xor_scalar_tensor_extremes                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                       | test_bitwise_xor_scalar_tensor_bounds                                       |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod                                                         |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_int_bool                                                |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_sequence_form                                           |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_row_order                                               |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_nan_inf                                                 |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_rejects_empty_list                                      |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_rejects_multidim_input                                  |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_rejects_mixed_device                                    |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_rejects_mixed_dtype                                     |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_rejects_non_tensor                                      |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                  | test_cartesian_prod_backward_mixed_requires_grad                            |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                | test_cauchy_backward_                                                       |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                | test_cauchy_backward__leaf_error_preserves_input                            |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                | test_cauchy_backward_strided_storage                                        |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                | test_backward_real_dispatch                                                 |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                | test_backward_uses_gems_compute                                             |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                | test_zero_backward_results_are_independent                                  |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                | test_zero_backward_accumulates_into_existing_leaf_grad                      |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                | test_zero_backward_active_backend_stream                                    |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                                | test_registered_cauchy__gradient                                            |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_real                                                             |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_complex                                                          |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_real_low_precision                                               |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_real_value_ranges                                                |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_real_low_precision_value_ranges                                  |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_complex_value_ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_real_dtype_extremes                                              |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_real_memory_format                                               |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_int_and_bool                                                     |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_int16_exhaustive                                                 |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_fp64_and_complex128                                              |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_fp8_exhaustive                                                   |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                           | test_chalf_edge_layouts_and_log                                             |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                       | test_clamp_min                                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                       | test_clamp_min_                                                             |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                          | test_col2im                                                                 |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                          | test_col2im_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                          | test_col2im_backward_large_rows                                             |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                          | test_col2im_backward_expanded_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d.py                                | test_conv_depthwise2d                                                       |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d                                                       |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_bias                                                  |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_dilation                                              |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_groups                                                |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_output_padding                                        |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_strided_operands                               |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_functional_dispatch                            |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_empty_batch                                    |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_aligned_stride_two                             |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_bounded_workspace                              |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_nonfinite_padding                              |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_spatial_tails                                  |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_depth_padding_nonfinite                        |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_filter_panels                                  |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_plane_boundaries                               |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_long_plane_nonfinite                           |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                | test_conv_transpose3d_ascend_shared_halo                                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_inplace_same_dtype                                                |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_flat_grid_cap_stays_in_bounds                                     |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_inplace_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_inplace_dtype_fallback                                            |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_inplace_mixed_dtype_triton                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_functional_same_dtype                                             |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_functional_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_contiguous_boundaries_exact                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_empty_exact                                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_noncontiguous_source_exact                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_noncontiguous_destination_exact                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_dtype_conversion_matches_cpu                                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_broadcast_sources_exact                                           |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_unaligned_storage_offset_exact                                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_preserves_special_values_exact                                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_across_devices_exact                                              |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_across_devices_is_refused_when_re_entered                         |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_identical_alias_is_a_no_op                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_functional_shapes_exact                                           |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_functional_strided_template_exact                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_functional_cross_dtype_exact                                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_splits_when_wider_than_pointwise_can_index                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_flat_grid_never_exceeds_core_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_capped_grid_covers_every_tile                                     |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_flat_kernel_offset_widths_agree                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_real_large_input_exact                                            |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_ascend_review_lazy_bits                                           |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_ascend_review_overlap                                             |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_ascend_review_lazy_same_storage                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_ascend_review_component_capped_offsets                            |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_rejects_expanded_destination                                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                            | test_copy_capped_grid_unaligned_tail                                        |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                   | test_cosh_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                   | test_cosh_backward_expanded_grad                                            |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                   | test_cosh_backward_noncontiguous_input                                      |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                   | test_cosh_backward_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                          | test_cummax                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                          | test_cummax_with_nan                                                        |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                          | test_cummaxmin_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                            | test_cumulative_trapezoid                                                   |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                            | test_cumulative_trapezoid_large                                             |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                            | test_cumulative_trapezoid_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                            | test_cumulative_trapezoid_dx                                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_backward.py                               | test_diagonal_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                            | test_dimI_coo_all_sparse                                                    |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                            | test_dimI_coo_hybrid                                                        |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                            | test_dimI_matches_indices_formula                                           |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                            | test_dimI_empty                                                             |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                            | test_dimI_single_entry                                                      |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                            | test_dimI_uncoalesced                                                       |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                            | test_dimI_nan_inf_values_ignored                                            |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                            | test_dimI_dense_raises                                                      |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                            | test_dimI_compressed_layouts_raise                                          |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                            | test_dimI_dispatch_stability                                                |      1 |      0 |       0 |        1 |
| tests/test_dreglu.py                                          | test_dreglu                                                                 |      1 |      0 |       0 |        1 |
| tests/test_elu_backward_out.py                                | test_elu_backward_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_elu_backward_out.py                                | test_elu_backward_out_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                 | test_embedding_spmdm_matches_embedding_bag                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                 | test_embedding_spmdm_index_dtypes                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                 | test_embedding_spmdm_noncontiguous_inputs                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                 | test_embedding_spmdm_validation                                             |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                         | test_erfinv                                                                 |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                         | test_erfinv_                                                                |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                         | test_erfinv_low_precision                                                   |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                         | test_erfinv_range                                                           |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                         | test_erfinv_int_promotion_range                                             |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                         | test_erfinv_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                         | test_erfinv__range                                                          |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                         | test_erfinv_boundary_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_eye.py                                             | test_eye                                                                    |      1 |      0 |       0 |        1 |
| tests/test_eye.py                                             | test_eye_m                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                 | test_accuracy_fake_quantize_per_tensor_affine                               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                 | test_accuracy_fake_quantize_per_tensor_affine_tensor_qparams                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                 | test_accuracy_fake_quantize_per_tensor_affine_half_to_even                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                 | test_accuracy_fake_quantize_per_tensor_affine_noncontiguous                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                 | test_accuracy_fake_quantize_per_tensor_affine_empty                         |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                 | test_fake_quantize_per_tensor_affine_invalid_qparams                        |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                  | test_accuracy_fill_diagonal_                                                |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                  | test_accuracy_fill_diagonal__wrap                                           |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                  | test_accuracy_fill_diagonal__noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                  | test_fill_diagonal__wrap_rejects_out_of_bounds_strided_view                 |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                  | test_accuracy_fill_diagonal__non_float                                      |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                  | test_fill_diagonal__rejects_tensors_with_fewer_than_two_dims                |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                  | test_fill_diagonal__rejects_unequal_higher_dimensions                       |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                          | test_accuracy_flipud                                                        |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                          | test_accuracy_flipud_non_float                                              |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                          | test_accuracy_flipud_low_precision                                          |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                          | test_accuracy_flipud_autograd                                               |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                          | test_flipud_rejects_zero_dimensional_input                                  |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                          | test_accuracy_flipud_range                                                  |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                          | test_accuracy_flipud_identity_layout                                        |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                          | test_accuracy_flipud_range_noncontiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py                  | test_foreach_clamp_max_scalar_list_independent_views                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py                  | test_foreach_clamp_max_scalar_list_views                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py                  | test_foreach_clamp_max_scalar_list_special                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py                  | test_foreach_clamp_max_scalar_list_rejected                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py                  | test_foreach_clamp_max_scalar_list_zero_tails                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py                  | test_foreach_clamp_max_scalar_list_interleaved_rows                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py                  | test_foreach_clamp_max_scalar_list_batched_views                            |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py                  | test_foreach_clamp_max_scalar_list_long_view                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py                  | test_foreach_clamp_max_scalar_list_preflight                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py                  | test_foreach_clamp_max_scalar_list_partial_update                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py                  | test_foreach_clamp_max_scalar_list_grad                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam                                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_                                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_amsgrad_history                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_grad_scale                                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_preserves_inputs_with_grad_scale                            |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm                                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_no_weight                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_aten_dispatch                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_backward_multidim                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_multidim_autograd                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_backward_no_weight                                      |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                             | test_glu                                                                    |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                             | test_glu_backward                                                           |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                      | test_native_group_norm                                                      |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                      | test_group_norm                                                             |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                      | test_group_norm_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window                                                         |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic                                                |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic_alpha                                          |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic_alpha_beta                                     |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh_                                                              |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh__explicit                                                     |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh__special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_histc_backward.py                                  | test_histc_nondifferentiable                                                |      1 |      0 |       0 |        1 |
| tests/test_igamma_backward.py                                 | test_igamma_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_copy.py                                      | test_index_copy_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward                                |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward_int16                          |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward_broadcast                      |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward_large_grad                     |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                     | test_is_all_true                                                            |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                     | test_accuracy_is_all_true_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                        | test_isneginf                                                               |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                        | test_isneginf_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss                                                                |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_int_reduction                                                  |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_broadcast                                                      |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_empty                                                          |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_functional                                                     |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_invalid_reduction                                              |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal                                                             |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_byte                                                        |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_byte                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_float_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_int_range                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_same_value_extremes                                         |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_float_range                                          |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_int_range                                            |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_float_params                                         |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_int_params                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                 | test_linalg_cholesky                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                 | test_linalg_cholesky_upper                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                 | test_linalg_cholesky_batch                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_batched                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_partial_grads                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_fewer_reflectors                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_noncontiguous                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_single_reflector                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_empty                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward_matches_native                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward_forward_unchanged                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_common                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_large                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_out_parameter                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_linalg_matrix_power_out                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_out_missing_raises                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_invalid_shape_rejected                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_lower_left                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_upper_left                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_right                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_unitriangular                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_batched                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_batched_multiblock                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_grid_above_core_count                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_linalg_solve_triangular_out                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_empty                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_large_n_f64                                                            |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                        | test_linspace                                                               |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                     | test_log_normal_                                                            |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                     | test_log_normal__empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_positive_definite                                               |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_batch                                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_negative_and_singular                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_tiny_nonzero_pivots                                             |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_noncontiguous_and_exported_api                                  |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_ascend_pivot_signs                                              |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_rejects_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_errors                                                          |      1 |      0 |       0 |        1 |
| tests/test_logspace.py                                        | test_logspace                                                               |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_int                                                     |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_2d                                                              |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_3d                                                              |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_rank_cases                                                      |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_noncontiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_large_k                                                         |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_mismatched_dtype                                                |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_incompatible_shapes                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_scalar_operand                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_integral_input                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_registered_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_grad                                                            |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_resizes_buffer                                              |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_rank_cases                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_wrong_dtype                                                 |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                      | test_max_pool1d                                                             |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                      | test_max_pool1d_default_stride                                              |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                               | test_mse_loss_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                               | test_mse_loss_backward_scalar_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num                                                             |      1 |      0 |       0 |        1 |
| tests/test_native_channel_shuffle.py                          | test_native_channel_shuffle                                                 |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_backward                                                               |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_dispatch_and_compute                                                   |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_saved_hooks_and_fresh_data                                             |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_negative_contiguous_gradients_with_storage_offsets                     |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_forward_and_backward_match_native_zero_sign_and_nan_bits               |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_backward_has_gradient_with_respect_to_incoming_gradient                |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_fake_tensor_never_reads_storage                                    |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_functionalization_preserves_inplace_update                         |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_direct_meta_metadata_and_gradient                                  |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_graph_keeps_higher_order_gradient                                  |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_without_block_pointer_api                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                  | test_nested_tensor_from_tensor_list                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                  | test_dispatch_reaches_gems_impl                                             |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py                | test_new_zeros_with_same_feature_meta                                       |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py                | test_new_zeros_with_same_feature_meta_invalid_batch_dims                    |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_coo_plain                                                          |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_coo_hybrid                                                         |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_matches_values_formula                                             |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_empty                                                              |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_single_entry                                                       |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_uncoalesced                                                        |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_zero_values_still_count                                            |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_layouts                                                 |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_batched                                                 |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_zero_nnz                                                |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_dense_raises                                                       |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_dispatch_stability                                                 |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_backward                                                               |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_dispatch_and_compute                                                   |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_saved_hooks_and_fresh_data                                             |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradient_ownership                                                |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_tensor_parameter_dtype_and_zero_derivative                             |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_mixed_tensor_parameter_output_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_derivatives_are_fresh_and_outputs_do_not_alias                    |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradients_have_dense_writable_storage                             |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_inference_does_not_prepare_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradients_on_active_backend_stream                                |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_normal_input_mutation                                                  |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T                                                                |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_shares_storage                                                 |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_low_rank_distinct_object                                       |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_strided_and_expanded                                           |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_autograd                                                       |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_rejects_non_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_outer.py                                           | test_outer                                                                  |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_registers_operators_to_torch_ops_namespace                             |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_idempotent_multiple_calls                                              |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_callable                                                  |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_with_clamp_callable                                       |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_rms_norm_callable                                                      |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_dtypes                                                    |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_shapes                                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_with_non_tensor_input                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_input_num1                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_input_num2                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_input_num3                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_missing_output_dtype_promotion_rules                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_output_num                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_missing_input_info                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_tensor_inputs1                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_tensor_inputs2                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_outputs1                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_outputs2                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_illegal_dtypes                                         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_multiple_outputs                                       |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_without_non_tensor_args                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_non_tensor_args                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multiple_outputs                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_broadcasting                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_broadcasting2                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_predefined_out                                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_some_predefined_out1                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_some_predefined_out2                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_bool_input_and_output                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer                                        |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_expand                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_different_stride_order                           |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_gsl                                                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_0d_task                                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_zero_sized_task_unary                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_zero_sized_task_binary                                |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multithread                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_real_inputs_bypass                                             |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_forward                                       |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_no_grad_with_grad_inputs                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_optional_affine                               |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_large_normalized_shape                        |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_noncontiguous_fallback                        |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_rejects_mismatched_metadata                   |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_rejects_mismatched_device                     |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_validates_normalized_shape                    |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward_optional_affine                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward_residual_only                        |      1 |      0 |       0 |        1 |
| tests/test_randint_like.py                                    | test_randint_like                                                           |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_uses_flag_gems_view_path                                          |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_complex_view_semantics                                            |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_noncontiguous_complex_view                                        |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_non_complex_returns_input                                         |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_float8_returns_input                                              |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_conjugate_view_version_tracking                                   |      1 |      0 |       0 |        1 |
| tests/test_reglu.py                                           | test_reglu                                                                  |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_output_dtype_mismatch                  |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_input_takes_input_options              |      1 |      0 |       0 |        1 |
| tests/test_resize_output.py                                   | test_resize_output                                                          |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_forward_modes                                                 |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_comprehensive_forward_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_large_hidden                                                  |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_dropout_one                                                   |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_data                                                          |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_data_dispatch                                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__custom_bounds                                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__inplace                                                         |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__training                                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_rwkv_ka_fusion.py                                  | test_accuracy_rwkv_kafusion                                                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable.py | test_scaled_dot_product_fused_attention_overrideable                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_vjp                                                                    |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_registered_forward_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_index_autograd                                                         |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_fresh_gradients                                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_saved_tensor_hook_layout                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_vjp                                                     |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_native_unsupported_gradient_shape                       |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_invalid_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_supplied_gradient                                              |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_repeated_destinations_vjp                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_indices                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_transposed_scatter_layout                                              |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_frozen_larger_source                                                   |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_shape                                                  |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter                                                         |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter_with_self_overlapping_input                             |      1 |      0 |       0 |        1 |
| tests/test_signbit.py                                         | test_signbit                                                                |      1 |      0 |       0 |        1 |
| tests/test_signbit.py                                         | test_signbit_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_skip_layer_norm.py                                 | test_skip_layernorm                                                         |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool3d_backward.py                  | test_accuracy_fractional_max_pool3d_backward                                |      0 |      1 |       0 |        1 |
| TOTAL                                                         |                                                                             |    515 |      1 |     103 |      619 |
|                     filepath                      |                           function                           | passed | skipped | SUBTOTAL |
| ------------------------------------------------- | ------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_slow_conv_transpose2d_backward.py      | test_slow_conv_transpose2d_backward                          |      1 |       0 |        1 |
| tests/test_softshrink.py                          | test_softshrink                                              |      1 |       0 |        1 |
| tests/test_softshrink.py                          | test_softshrink_out                                          |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py     | test_sparse_compressed_tensor_unsafe                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py     | test_sparse_compressed_tensor_unsafe_requires_layout         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py     | test_sparse_compressed_tensor_unsafe_skips_index_validation  |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                | test_sparse_sampled_addmm                                    |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                | test_sparse_sampled_addmm_large                              |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                | test_sparse_sampled_addmm_out                                |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py      | test_special_chebyshev_polynomial_u_guard_scalar             |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py      | test_special_chebyshev_polynomial_u_guard_tensor             |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py       | test_special_hermite_polynomial_he                           |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py       | test_special_hermite_polynomial_he_scalar_x                  |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py       | test_special_hermite_polynomial_he_scalar_scalar             |      1 |       0 |        1 |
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
| tests/test_sparse_compressed_tensor_unsafe.py     | test_sparse_compressed_tensor_unsafe_dtype                   |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py      | test_special_chebyshev_polynomial_u                          |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py      | test_special_chebyshev_polynomial_u_small_int                |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py      | test_special_chebyshev_polynomial_u_rejects_fp8              |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py      | test_special_chebyshev_polynomial_u_tensor_n                 |      0 |       1 |        1 |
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
| TOTAL                                             |                                                              |    111 |      22 |      133 |
