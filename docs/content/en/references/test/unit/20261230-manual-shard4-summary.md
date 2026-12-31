|                         filepath                          |                                             function                                              | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_dynamic_override.py                       | test_override_call_count_snapshots_and_all_skip_restore                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_basic_override                                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_multiple_overrides                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_restore_single_op                                                      |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_restore_all                                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_context_manager                                                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_list_overrides                                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_override_from_file                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_override_batch_from_files                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_override_nonexistent_file                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_override_missing_function                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_restore_without_override                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_operator_with_kwargs                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_concurrent_registries                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_override_special_ops                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_parse_override_spec_colon                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_parse_override_spec_equals                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_parse_override_spec_invalid                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_load_override_config_yaml                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_load_override_config_json                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_load_override_config_missing_file                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestIntegrationScenarios.test_ab_testing_scenario                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestIntegrationScenarios.test_progressive_override                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestPytestIntegration.test_override_option_registered                                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestPytestIntegration.test_override_applied_through_cli                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestPytestIntegration.test_override_config_file_applied_through_cli                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestPytestIntegration.test_no_override_leaves_default_implementation                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestPytestIntegration.test_missing_operator_is_available_during_collection                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_pytest_parser_accepts_the_plugin                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_missing_candidate_aborts                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_missing_run_aborts                                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_unknown_unused_operator_fails_and_is_removed             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_ascend_registration_allows_privateuse1_override          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_kunlunxin_python_shim_override_only_for_cudnn_batch_norm |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_unused_candidate_makes_pytest_fail                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_direct_call_and_restore_work                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestUnimplementedOperatorOverride.test_repeated_override_restores_original_state                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestUnimplementedOperatorOverride.test_exception_restores_existing_and_removes_added_operator     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestUnimplementedOperatorOverride.test_file_candidate_for_missing_operator                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_computes_requested_metrics_and_preserves_duplicate_shapes                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_reads_v2_rows_and_rounds_only_serialized_metrics                                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_private_rows_map_platform_key_to_public_model_column                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_v3_requires_identical_benchmark_protocols                                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_v3_protocol_is_preserved_in_comparison_output                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_rejects_ambiguous_or_incompatible_source_rows                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_keeps_invalid_measurements_but_omits_derived_metrics                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_cli_writes_baseline_and_ours_columns                                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_rejects_cross_platform_comparison                                                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_comparison_requires_platform_identity                                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_non_mm_dimensions_are_preserved_in_csv_and_jsonl                                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_rejects_different_workload_dimension_schemas                                                 |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                        | test_adaptive_avg_pool3d                                                                          |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                        | test_adaptive_avg_pool3d_public                                                                   |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                        | test_adaptive_avg_pool3d_out                                                                      |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                        | test_adaptive_avg_pool3d_4d_input                                                                 |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                        | test_adaptive_avg_pool3d_dispatch_kernels                                                         |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                        | test_adaptive_avg_pool3d_out_4d_input                                                             |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                        | test_adaptive_avg_pool3d_public_out_overload                                                      |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                        | test_adaptive_avg_pool3d_public_out_overload_4d_input                                             |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                        | test_adaptive_avg_pool3d_public_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_contiguous                                                               |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_non_contiguous                                                           |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_transposed_and_expanded                                                  |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_levels                                                                   |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_mutation_through_view                                                    |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_dispatch_stability                                                       |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_inference_tensor                                                         |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_scalar_and_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                  | test_accuracy__fw_primal_dtype_dispatch                                                           |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                 | test__pin_memory                                                                                  |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                 | test__pin_memory_registered_on_cpu_key                                                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_value_range                                                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_wide_values                                                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_accumulate_matches                                                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_stored_layout                                                         |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_hybrid_coo                                                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_strided_storage                                                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_special_values                                                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_out                                                                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_out_stored_layout                                                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_rejects_dense_self                                                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_rejects_dense_mask                                                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_rejects_size_mismatch                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_rejects_sparse_dim_mismatch                                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_rejects_invalid_accumulate                                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_rejects_dense_out                                                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_dispatch                                                              |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_non_dual                                                               |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_level_ignored_for_non_dual                                             |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_non_contiguous                                                         |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_offset_and_expanded                                                    |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_transposed                                                             |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_level0                                                            |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_invalid_level_for_dual                                                 |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_level_is_scoped                                                   |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_strided                                                           |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_requires_grad                                                          |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_no_grad_mode                                                           |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_inference_tensor                                                       |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_mutation_through_view                                                  |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_mutation_through_tangent                                               |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dispatch_stability                                                     |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_return_structure                                                       |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_vf_binding                                                             |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_dtype_behavior                                                    |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_empty_and_size_one                                                     |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_registry_wiring                                                        |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_forward                                                         |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_forward_no_indices                                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_int_output_size                                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_nan                                                             |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_ties                                                            |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_all_negative                                                    |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_mixed_sign                                                      |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_empty_output                                                    |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_all_zero                                                        |      1 |      0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_out                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward                                                                             |      1 |      0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_registered_dispatch                                                         |      1 |      0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_broadcast                                                                   |      1 |      0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_broadcast_bfloat16_rounding                                                 |      1 |      0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_single_input                                                                |      1 |      0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_fused_kernel_count                                                          |      1 |      0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_fp64_denominator                                                            |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                        | test_addr                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                        | test_addr_backward                                                                                |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                        | test_addr_backward_registered_dispatch                                                            |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                        | test_addr_backward_broadcast_input                                                                |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                        | test_addr_backward_single_input                                                                   |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                        | test_addr_backward_noncontiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                        | test_addr_backward_empty_dimensions                                                               |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                        | test_addr_backward_fused_kernel_count                                                             |      1 |      0 |       0 |        1 |
| tests/test_allclose.py                                    | test_allclose                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale_                                                                            |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale__growth_walk                                                                |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale__backoff_then_recover                                                       |      1 |      0 |       0 |        1 |
| tests/test_amp_update_scale_.py                           | test_amp_update_scale__intervals                                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_byte_promote                                                                          |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos__integer_rejects                                                                      |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_range                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_int_promote                                                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_broadcast                                                                             |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_noncontig                                                                             |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_special_values                                                                        |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                      | test_arccos_zero_size                                                                             |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_out                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_byte_promote                                                                         |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_range                                                                                |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_int_promote                                                                          |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_broadcast                                                                            |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_noncontig                                                                            |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_special_values                                                                       |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_zero_size                                                                            |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py              | test_ascend_only_uses_the_native_raw_stream_for_native_torch_npu                                  |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py              | test_ascend_registry_loads_native_only_exports_on_the_native_runtime                              |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_integer_rejects                                                                    |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_range                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_integer                                                                                |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_all_integer                                                                            |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_special_values                                                                         |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_boundary_values                                                                        |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_noncontiguous                                                                          |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_zero_size                                                                              |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_range                                                                              |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_noncontiguous                                                                      |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                       | test_atan2_out_zero_size                                                                          |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_complex                                                                  |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_zero_dim                                                                 |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_one_dim                                                                  |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_two_dim_identity                                                         |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_high_rank_identity                                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_non_contiguous                                                           |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_alias_semantics                                                          |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_dtype_neutrality                                                         |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_zero_sized                                                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_dispatch_stability                                                       |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_.py                                    | test_baddbmm_                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py         | test_batch_norm_gather_stats_with_counts                                                          |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py               | test_binary_cross_entropy_backward                                                                |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py               | test_binary_cross_entropy_backward_weighted                                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift.py                          | test_bitwise_left_shift                                                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar                                                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar_extremes                                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar_tensor_bounds                                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar_                                                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar__tensor_bounds                                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar__extremes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                          | test_bitwise_xor_scalar__bool_edge                                                                |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm                                                                             |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_empty                                                                       |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_aligned                                                                             |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_einsum_shapes                                                                       |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_rejects_non_int8                                                                    |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_output_arguments                                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_strided                                                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_special_values                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_complex_layout                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_complex_noncontiguous_grad                                                         |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_autograd                                                                           |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_bsc                                                                             |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_batched                                                                         |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_int32_buffer                                                                    |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_alias_and_mutation                                                              |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_unsupported_layout_raises                                                       |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices.py                                | test_ccol_indices_dense_and_coo_rejected                                                          |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward                                                                                |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward_saturation                                                                     |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward__leaf_error_preserves_input                                                    |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu__backward_saturation                                                                    |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_backward_real_dispatch                                                                       |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_backward_uses_gems_compute                                                                   |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_inplace_saved_version_is_checked                                                             |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_cached_numeric_backward_uses_new_gradients                                                   |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_numeric_backward_cached_launch_uses_forward_stream                                           |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_inplace_saved_result_layout                                                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper                                                                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_layouts                                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_batch_strides                                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_empty                                                                  |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward_expanded_grad                                                             |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward_noncontiguous_input                                                       |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward_nan_and_boundary                                                          |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward_bound_rounds_to_dtype                                                     |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                          | test_clamp_max_backward_empty                                                                     |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_large_key_space                                                                     |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_coalesced_input                                                                     |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_value_ranges                                                                        |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_nan_inf                                                                             |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_rejects_dense_input                                                                 |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_rejects_csr_input                                                                   |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_rejects_fp8_input                                                                   |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_value_ranges                                                                       |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_nan_inf                                                                            |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_dense_dims                                                                         |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_out_dense_dims                                                                     |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_coalesced_input                                                            |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_out_rejects_wrong_dtype_and_shape                                                  |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_dense_input                                                                |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_csr_input                                                                  |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_fp8_input                                                                  |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_registered_reduction                                                                 |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_cast_before_reduce                                                         |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex128_reduction_low_precision_rounding                                                  |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_mean_integer_dtype_guard                                                             |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_scalar_and_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_multiple_dims                                                              |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_sum_public_out_flags_and_stride                                                      |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_sum_out_resize_and_input_alias                                                       |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_sum_empty_zero_stride_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_real_input_complex_sum_out_infers_dtype                                                      |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_multiple_partial_stages                                                    |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_nonfinite_device_contract                                                  |      1 |      0 |       0 |        1 |
| tests/test_complex_reduction.py                           | test_complex_reduction_legal_graph_replay                                                         |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_constant_pad_nd                                                                              |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_constant_pad_nd_non_contiguous                                                               |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_constant_pad_nd_zero_value                                                                   |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_constant_pad_nd_partial_dims                                                                 |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_integer_padding_scalar_is_exact                                                              |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_scalar_empty_padding_returns_independent_storage                                             |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_padding_fp64_fill_keeps_scalar_bits                                                          |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_pad_entry_keeps_wide_integer_fill                                                            |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_wide_integer_padding_strided_legal_crop                                                      |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                             | test_registered_padding_scalar_payload                                                            |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d.py                            | test_conv_depthwise3d                                                                             |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo                                                              |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_flags                                                        |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_empty                                                        |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_strided_inputs                                               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_zero_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_rank_mismatch                                        |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_batch_mismatch                                       |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_unsupported_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_positional_flags                                     |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_invalid_flag_type                                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py             | test_convert_indices_from_csr_to_coo_rejects_out_dtype_mismatch                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                    | test_convolution_overrideable                                                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                    | test_convolution_overrideable_transposed                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                    | test_convolution_overrideable_out                                                                 |      1 |      0 |       0 |        1 |
| tests/test_copysign_backward.py                           | test_copysign_backward                                                                            |      1 |      0 |       0 |        1 |
| tests/test_copysign_backward.py                           | test_copysign_backward_signed_zeros                                                               |      1 |      0 |       0 |        1 |
| tests/test_copysign_backward.py                           | test_copysign_backward_scalar                                                                     |      1 |      0 |       0 |        1 |
| tests/test_copysign_backward.py                           | test_copysign_backward_expanded_grad                                                              |      1 |      0 |       0 |        1 |
| tests/test_copysign_backward.py                           | test_copysign_backward_grad_other_is_zero                                                         |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross_default_dim                                                                            |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross_noncontiguous_input_and_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross_rejects_different_input_ranks                                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_extreme                                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_out_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_unit_dim                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py        | test_cudnn_affine_grid_generator_backward_out_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu                                                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_dilation                                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_asymmetric                                                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_3d                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_1d                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_no_bias                                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_bias_shapes                                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_boundary                                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_default_args                                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_scalar_args                                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_out                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_out_no_bias                                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_out_default_args                                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                      | test_cudnn_convolution_relu_out_scalar_args                                                       |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                      | test_cummax                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                      | test_cummax_with_nan                                                                              |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                      | test_cummaxmin_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                      | test_cummaxmin_backward_grid_cap                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid_large                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid_dim                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid_dx                                                                      |      1 |      0 |       0 |        1 |
| tests/test_dgeglu.py                                      | test_dgeglu                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward                                                                    |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward_autograd                                                           |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward_misaligned_storage_offset                                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward_identical_dims_raise                                               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward_empty_diagonal                                                     |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                   | test_diagonal_scatter_backward_use_gems_entry                                                     |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                  | test_accuracy_dim_arange                                                                          |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                  | test_accuracy_dim_arange_multi_dim                                                                |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                  | test_accuracy_dim_arange_empty                                                                    |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                  | test_accuracy__dim_arange_error_behavior                                                          |      1 |      0 |       0 |        1 |
| tests/test_dreglu.py                                      | test_dreglu                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor                                                                          |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_views                                                                    |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_invalid_size                                                             |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_negative_dimension_message                                               |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_pin_memory_ignored                                                       |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_non_strided_layout_rejected                                              |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dtype_matrix                                                         |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_resizes_mismatched_out                                               |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_non_contiguous_gapped                                                |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_transposed_view                                                      |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_complex_gapped                                                       |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_zero_size                                                            |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_cpu                                                                  |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_cpu_non_contiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_zero_tensor_rejected                                                 |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_requires_grad_rejected                                               |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_meta                                                                 |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_negative_size                                                        |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_registered_dispatch_path                                                 |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_registered_dispatch_path                                             |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dispatch_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dispatch_complex                                                     |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dispatch_complex_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dispatch_zero_tensor_rejected                                        |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_downstream_dispatch                                                      |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_inplace_view_rejected                                                    |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                         | test_efficientzerotensor_out_dispatch_resize_growth                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized                                                                       |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_memory_format                                                         |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_device_default_cpu                                                    |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_out_matches_reference                                                 |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_requires_quantized_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_rejects_string_memory_format                                          |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_registered_in_full_config                                             |      1 |      0 |       0 |        1 |
| tests/test_erfc_backward.py                               | test_erfc_backward_bit_exact                                                                      |      1 |      0 |       0 |        1 |
| tests/test_erfc_backward.py                               | test_erfc_backward_autograd                                                                       |      1 |      0 |       0 |        1 |
| tests/test_erfc_backward.py                               | test_erfc_backward_non_contiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_erfc_backward.py                               | test_erfc_backward_dispatch                                                                       |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                 | test_exponential                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                 | test_exponential_moments                                                                          |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                 | test_exponential_far_left_tail                                                                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py  | test_accuracy_fake_quantize_per_channel_affine_cachemask                                          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py  | test_accuracy_fake_quantize_per_channel_affine_cachemask_half_to_even                             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py  | test_accuracy_fake_quantize_per_channel_affine_cachemask_noncontiguous                            |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py  | test_accuracy_fake_quantize_per_channel_affine_cachemask_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout_                                                                       |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__identity                                                              |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__p_one_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__p_one_strided                                                         |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__empty_returns_input                                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__noncontiguous                                                         |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__invalid_probability                                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__requires_two_dimensions                                               |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal_                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__wrap                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__noncontiguous                                                        |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__wrap_rejects_out_of_bounds_strided_view                                       |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__non_float                                                            |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__rejects_tensors_with_fewer_than_two_dims                                      |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__rejects_unequal_higher_dimensions                                             |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                        | test_flip_backward                                                                                |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                        | test_flip_backward_empty_or_singleton                                                             |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                        | test_flip                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                        | test_flip_with_non_dense_input                                                                    |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                        | test_flip_4d_multi_axis_forward_and_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_with_nan                                                                                |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_range                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_broadcast                                                                               |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_nan_injection_grid                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_special_values                                                                          |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out_range                                                                               |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out_broadcast                                                                           |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out_strided                                                                             |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_empty_and_zero_dim                                                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_independent_views                                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_views                                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_special                                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_rejected                                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_zero_tails                                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_interleaved_rows                                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_batched_views                                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_long_view                                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_preflight                                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_partial_update                                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_clamp_max_scalar_list_.py              | test_foreach_clamp_max_scalar_list_grad                                                           |      1 |      0 |       0 |        1 |
| tests/test_full.py                                        | test_full                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_full.py                                        | test_full_float64_preserves_scalar_bits                                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_q_path                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_kv_path                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_combined                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy                                                                               |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy_int                                                                           |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy_high_rank                                                                     |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                              | test_fw_primal_copy_out_high_rank                                                                 |      1 |      0 |       0 |        1 |
| tests/test_geglu.py                                       | test_geglu                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                                     | test_glu_jvp                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                                     | test_glu_jvp_non_contiguous                                                                       |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_grid_sampler_2d_backward                                                                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_accuracy_grid_sampler_2d_backward_grad_input_only                                            |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_accuracy_grid_sampler_2d_backward_grad_grid_only                                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_grid_sampler_2d_backward_out_of_range_grid                                                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_grid_sampler_2d_backward_bicubic_raises                                                      |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                    | test_grid_sampler_2d_backward_reflection_boundaries                                               |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                         | test_gru                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                         | test_gru_data                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                  | test_hardshrink                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                  | test_hardshrink_out                                                                               |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_backward.py                           | test_hardtanh_backward                                                                            |      1 |      0 |       0 |        1 |
| tests/test_histc_backward.py                              | test_histc_nondifferentiable                                                                      |      1 |      0 |       0 |        1 |
| tests/test_igamma.py                                      | test_igamma                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_im2col_backward.py                             | test_im2col_backward                                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_functional                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_multi_index                                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_none_slot                                                            |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_bool_mask                                                            |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_negative_index                                                       |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_matches_autograd_grad                                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_no_index_identity                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                    | test_index_put_impl_backward_separated_axes                                                       |      1 |      0 |       0 |        1 |
| tests/test_inplace_fused_experts.py                       | test_inplace_fused_experts_accuracy                                                               |      1 |      0 |       0 |        1 |
| tests/test_inplace_fused_experts.py                       | test_inplace_fused_experts_matches_outplace                                                       |      1 |      0 |       0 |        1 |
| tests/test_irshift.py                                     | test_irshift                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_irshift.py                                     | test_irshift_edge_cases                                                                           |      1 |      0 |       0 |        1 |
| tests/test_isinf.py                                       | test_isinf                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                               | test_kaiser_window                                                                                |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                               | test_kaiser_window_periodic                                                                       |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                               | test_kaiser_window_beta                                                                           |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                               | test_kaiser_window_degenerate_lengths                                                             |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                               | test_kaiser_window_default_device                                                                 |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                               | test_kaiser_window_only_strided_layout                                                            |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                               | test_kaiser_window_negative_length                                                                |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                               | test_kaiser_window_requires_float_dtype                                                           |      1 |      0 |       0 |        1 |
| tests/test_lcm.py                                         | test_lcm                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_lcm.py                                         | test_lcm_low_precision                                                                            |      1 |      0 |       0 |        1 |
| tests/test_lcm.py                                         | test_lcm_signed_minimum                                                                           |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                        | test_lerp                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                        | test_lerp_                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                        | test_lerp_scalar                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                        | test_lerp_scalar_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                        | test_lerp_tensor_backward                                                                         |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                        | test_lerp_scalar_backward                                                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_generic_and_cached_binding_agree                                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_current_tensors_and_unspecialized_values_are_not_frozen                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_defaults_and_explicit_keyword_values_share_correct_plan                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_unspecialized_integer_width_matches_generic                                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_cached_binding_preserves_backend_tensor_specialization                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_custom_constexpr_uses_generic_fallback                                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_hooks_receive_current_arguments                                                              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_replaced_kernel_cache_entry_refreshes_launch_constants                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_launch_plan_does_not_retain_input_tensors                                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_offline_benchmark_clear_also_releases_launch_plans                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_cached_binding_requires_explicit_opt_in                                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_unsupported_triton_uses_generic_binding                                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_disabled_binding_does_not_enter_fast_path                                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_cold_launch_uses_generic_path                                                                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_cached_binding_preserves_custom_specialization_key                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_binding_plans_are_scoped_to_device                                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                     | test_mode_change_clears_cached_binding_plans                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward                                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_partial_grad                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_noncontiguous                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_large_reduction                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_empty                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_complex                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                       | test_linalg_cross_backward_reused_graph_unaligned_gradient                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py         | test_linalg_householder_product_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py         | test_linalg_householder_product_backward_batched                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py         | test_linalg_householder_product_backward_partial_grads                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py         | test_linalg_householder_product_backward_fewer_reflectors                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py         | test_linalg_householder_product_backward_noncontiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py         | test_linalg_householder_product_backward_single_reflector                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py         | test_linalg_householder_product_backward_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward                                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward_single_input                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward_noncontiguous                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward_large                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward_conditioning                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward_residuals                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_2d                                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_3d                                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_broadcast                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_zero_sized                                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_mixed_dtype                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_complex                                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_grad                                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                               | test_linalg_matmul_double_grad                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                            | test_accuracy_linalg_multi_dot                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                            | test_accuracy_linalg_multi_dot_out                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                            | test_accuracy_linalg_multi_dot_out_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                            | test_error_linalg_multi_dot_requires_two_tensors                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_slogdet.py                              | test_linalg_slogdet                                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                               | test_linalg_vander                                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                               | test_linalg_vander_with_N                                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                               | test_linalg_vander_complex                                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                               | test_linalg_vander_with_N_complex                                                                 |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_value_ranges                                                                           |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_noncontiguous                                                                          |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p__value_ranges                                                                          |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward_expanded_grad                                                                 |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward_special_values                                                                |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward_matches_aten_rounding                                                         |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward_via_torch_dispatch                                                            |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward_fused_kernel_count                                                            |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward                                                                         |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward_out                                                                     |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward_out_noncontiguous                                                       |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward_contiguous_buffer                                                       |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward_out_contiguous_buffer                                                   |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward_via_autograd                                                            |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                                 | test_logical_and                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                                 | test_logical_and_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_accuracy_logsumexp_backward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_logsumexp_backward_matches_aten_composite                                                    |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_accuracy_logsumexp_backward_large_and_neg_inf                                                |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_accuracy_logsumexp_backward_non_contiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_accuracy_logsumexp_backward_empty_reduction                                                  |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_logsumexp_backward_no_grad_input                                                             |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_accuracy_logsumexp                                                                           |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_logsumexp_backward_high_rank_and_duplicate_dims                                              |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                   | test_lu_unpack                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                   | test_lu_unpack_unpack_data_false                                                                  |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                   | test_lu_unpack_unpack_pivots_false                                                                |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                   | test_lu_unpack_batched                                                                            |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                   | test_lu_unpack_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                   | test_lu_unpack_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                   | test_lu_unpack_backward_entry                                                                     |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                   | test_lu_unpack_backward_batched                                                                   |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                   | test_lu_unpack_backward_nondifferentiable_outputs                                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                   | test_lu_unpack_backward_dispatch                                                                  |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_scalar                                                                           |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_scalar_                                                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_mutual_broadcast_and_wide_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_precise_scalar_and_complex                                                       |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_inplace_view_preserves_outside_storage                                           |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_graph_reads_changed_scalar_and_mask                                              |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_tensor_checked_conversion_before_writes                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_fp64_scalar_overflow_checked                                                     |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_legal_tensor_checked_conversions                                                 |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_negative_floating_scalar_to_uint8_rejected                                       |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_complex_lazy_views                                                               |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                 | test_masked_fill_complex_aliasing_device_scalar_is_snapshotted                                    |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_2d                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_3d                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_rank_cases                                                                            |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_empty                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_noncontiguous                                                                         |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_large_k                                                                               |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_mismatched_dtype                                                                      |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_incompatible_shapes                                                                   |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_scalar_operand                                                                        |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_integral_input                                                                        |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_registered_dispatch                                                                   |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_grad                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_out                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_out_resizes_buffer                                                                    |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_out_rank_cases                                                                        |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_out_noncontiguous                                                                     |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                      | test_matmul_out_wrong_dtype                                                                       |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_propagates_nan                                                                           |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_propagates_nan_multicluster                                                              |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_uncontiguous                                                                             |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_dim                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_dim_big_shape                                                                            |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_dim_unaligned_columns                                                                    |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_full_reduction                                                                  |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_full_reduction_ties                                                             |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_dim                                                                             |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_dim_noncontiguous                                                               |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_dim_noncontiguous_autograd                                                      |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_dim_ties                                                                        |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_dim_nan                                                                         |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_full_reduction_nan                                                              |      1 |      0 |       0 |        1 |
| tests/test_max.py                                         | test_max_backward_autograd_dispatch                                                               |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d_backward                                                                        |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d_backward_public_entry                                                           |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d_backward_unbatched                                                              |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d_backward_non_contiguous_grad_output                                             |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d_backward_conflicting_indices                                                    |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d_backward_dispatch                                                               |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d_rejects_indices_shape_mismatch                                                  |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                        | test_mish                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                        | test_mish_                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                        | test_mish_backward                                                                                |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_repeated_values                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_byte_boundaries                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_run_boundaries                                                                          |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_adjacent_values                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_many_rows                                                                               |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_histogram_launch_boundary                                                               |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_byte_histogram_launch_boundary                                                          |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_small_rows_launch_boundary                                                              |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_large_radix_launch_boundary                                                             |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_autograd                                                                       |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_matches_value_selecting_helper                                                 |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_gradient_attribution                                                           |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_repeated_values                                                                |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_expanded_grad                                                                  |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_dim0_noncontiguous                                                             |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_empty_rows                                                                     |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_large_tile_grid                                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_existing_registration_uses_candidate                     |      0 |      1 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_exclude_matches_dispatch_name_after_backend_rename       |      0 |      1 |       0 |        1 |
| tests/flagtune/test_pretune.py                            | test_report_conversion_requires_platform_identity                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_environment_snapshot_records_model_resolution_controls                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_operator_yaml_compiles_shape_dispatch_and_benchmark_contract                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mul_operator_yaml_compiles_broadcast_and_scalar_variants                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mul_shape_loader_aligns_optional_rhs_before_count                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mul_executor_uses_variant_specific_tensor_and_scalar_arguments                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mul_keeps_legacy_contract_dispatch                                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_route_platform_matches_default_manifest_catalog                                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mm_executor_resolves_route_before_tuner_lookup                                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mm_executor_keeps_non_adapted_route_out_of_model_binding                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_worker_routes_actual_tensors_once_before_binding                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_hopper_atomic_splitk_is_a_model_route                                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_operator_yaml_rejects_device_placement_policy                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_operator_yaml_rejects_arbitrary_invocation                                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_shared_safe_references_cover_fields_shapes_and_invoke_args                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_shared_safe_references_reject_forward_dependencies_and_calls                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_operator_yaml_rejects_unknown_identity_namespace                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_public_operator_resolution_reports_missing_callable                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_load_new_shape_spec_with_optional_count                                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_load_legacy_shape_desc_without_count                                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_shape_validation_is_strict                                                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_variant_resolution_follows_public_mm_priority                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mm_variant_filter_is_deferred_until_tensor_routing                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mm_parent_percentage_limit_applies_to_raw_recipes                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_percentage_shape_limit_rejects_zero_resolved_shapes                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_max_shapes_parser_accepts_counts_and_percentages                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_max_shapes_parser_rejects_invalid_limits                                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_count_sort_requires_count                                                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_random_sort_is_reproducible                                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_cli_defaults_and_sort_parser                                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_intermediate_cleanup_is_strictly_scoped_to_run_directory                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_merge_sqlite_shards_preserves_existing_rows                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_write_outputs_keeps_structured_jsonl_and_flat_csv                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_worker_success_and_failure_rows_use_platform_key                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_generic_scheduler_prepares_cases_from_operator_yaml                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_public_batch_api_returns_input_order_and_fail_fast_state                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_public_batch_api_rejects_unknown_or_misaligned_input_dtypes                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_sqlite_url_classification                                                                    |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_nnpack_spatial_convolution_xpu.py    | test_nnpack_spatial_convolution_backward_bias_only                                                |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_nnpack_spatial_convolution_xpu.py    | test_nnpack_spatial_convolution_weight_grad_cancellation                                          |      0 |      0 |       1 |        1 |
| tests/test__sparse_mask_projection.py                     | test_sparse_mask_projection_rejects_fp8                                                           |      0 |      0 |       1 |        1 |
| tests/test_act_quant.py                                   | test_act_quant_triton                                                                             |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                      | test_arccos_range_fp8                                                                             |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                      | test_arccos_special_values_fp8                                                                    |      0 |      0 |       1 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_out_noncontiguous                                                                    |      0 |      0 |       1 |        1 |
| tests/test_arctanh.py                                     | test_arctanh_fp8_rejects                                                                          |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                           | test_beam_search_score                                                                            |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                           | test_beam_search_score_                                                                           |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8                                                                                     |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_graph_replay                                                                        |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_einsum_graph_full_range                                                             |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_mthreads_bmm_w8a8_channel_dispatch                                                           |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_bmm_w8a8_rejects_mixed_fp8_int8                                                              |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_keyword_config                                                              |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                    | test_channel_int8_bmm_input_contract                                                              |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                           | test_complex_sum_strided_view_input_and_out                                                       |      0 |      0 |       1 |        1 |
| tests/test_complex_reduction.py                           | test_metax_complex64_global_product                                                               |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_dynamic                                            |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_sum_only                                           |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_cached_runtime_shape                               |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_negative_views                                     |      0 |      0 |       1 |        1 |
| tests/test_fp8_einsum.py                                  | test_accuracy_fp8_einsum                                                                          |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_issue_precision                                                                  |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_long_vector_layouts                                                              |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_long_vector_cancellation                                                         |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_zero_alpha_ignores_nonfinite_inputs                                              |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_long_vector_out_alias                                                            |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                       | test_hygon_addmm_long_vector_zero_strides                                                         |      0 |      0 |       1 |        1 |
| tests/test_log1p.py                                       | test_log1p_float8                                                                                 |      0 |      0 |       1 |        1 |
| tests/test_masked_fill.py                                 | test_metax_masked_fill_broadcast_expands_input                                                    |      0 |      0 |       1 |        1 |
| tests/test_masked_fill.py                                 | test_metax_masked_fill_preserves_dtype_precision                                                  |      0 |      0 |       1 |        1 |
| tests/test_masked_fill.py                                 | test_metax_masked_fill_rejects_invalid_arguments                                                  |      0 |      0 |       1 |        1 |
| tests/test_max.py                                         | test_max_propagates_nan_raw_elem_guard                                                            |      0 |      0 |       1 |        1 |
| tests/test_max.py                                         | test_max_all_neg_inf                                                                              |      0 |      0 |       1 |        1 |
| tests/test_max.py                                         | test_max_int                                                                                      |      0 |      0 |       1 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d_kunlunxin_dispatch                                                              |      0 |      0 |       1 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d_backward_non_int64_indices                                                      |      0 |      0 |       1 |        1 |
| tests/test_max_unpool2d.py                                | test_max_unpool2d_backward_zero_spatial_output                                                    |      0 |      0 |       1 |        1 |
| tests/test_metax_index_offset.py                          | test_metax_index_large_state_stride                                                               |      0 |      0 |       1 |        1 |
| tests/test_mode.py                                        | test_mode_histogram16_batch_boundary                                                              |      0 |      0 |       1 |        1 |
| tests/test_mode.py                                        | test_mode_ascend_dispatch                                                                         |      0 |      0 |       1 |        1 |
| TOTAL                                                     |                                                                                                   |    658 |      2 |      81 |      741 |
|                        filepath                         |                                 function                                  | passed | skipped | SUBTOTAL |
| ------------------------------------------------------- | ------------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_mul_scalar.py                                | test_mul_scalar_float                                                     |      1 |       0 |        1 |
| tests/test_mul_scalar.py                                | test_mul_scalar_int                                                       |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_mv                                                                   |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_mv_backward                                                          |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_mv_backward_selective_gradient                                       |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_mv_backward_empty_matrix_vector_gradient_is_zero                     |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_mv_backward_single_kernel                                            |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_mv_backward_undefined_gradcheck                                      |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_backward                                                             |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_dispatch_and_compute                                                 |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_saved_hooks_and_fresh_data                                           |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_nondefault_stream                                                    |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_overload_tie_gradient                                                |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_global_nanmedian_special_values                                      |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward_masks.py          | test_batch_norm_backward_stats_and_output_mask                            |      1 |       0 |        1 |
| tests/test_ne.py                                        | test_ne                                                                   |      1 |       0 |        1 |
| tests/test_ne.py                                        | test_ne_scalar                                                            |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_basic                      |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_int64_sizes                |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_empty_and_scalar_paths     |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_zero_components            |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_int32_truncation           |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_non_contiguous_raw_read    |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_dtype_error                |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_dim_error                  |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_constructs_nested_tensor   |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_dispatch_and_repeatability |      1 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py            | test_nested_tensor_from_tensor_list                                       |      1 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py            | test_dispatch_reaches_gems_impl                                           |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_basic                                        |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_batch_sizes                                  |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_with_lengths                                 |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_minmax_seqlen                                |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_ragged_idx                                   |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_int32_offsets                                |      1 |       0 |        1 |
| tests/test_nll_loss2d.py                                | test_nll_loss2d                                                           |      1 |       0 |        1 |
| tests/test_nll_loss2d.py                                | test_nll_loss2d_backward                                                  |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution                                           |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_kernel_size                               |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_padding_stride                            |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_default_stride                            |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_bias                                      |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_out                                       |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_noncontiguous                             |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_backward                                  |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_special_values                            |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_unsupported_dtype                         |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_invalid_input_shape                       |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_invalid_weight_shape                      |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_negative_padding                          |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_negative_stride                           |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_non_tensor_weight                         |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_nonsquare_kernel                          |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_                                                              |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_float_float_                                                  |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_float_tensor                                                  |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_tensor_float                                                  |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_honors_generator                                              |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_tensor_tensor                                                 |      1 |       0 |        1 |
| tests/test_nuclear_norm.py                              | test_nuclear_norm                                                         |      1 |       0 |        1 |
| tests/test_nuclear_norm.py                              | test_nuclear_norm_batch                                                   |      1 |       0 |        1 |
| tests/test_nuclear_norm.py                              | test_nuclear_norm_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_accuracy_orgqr                                                       |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_k_cases                                                        |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_invalid_shapes                                                 |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_complex_is_explicitly_unsupported                              |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_accuracy_orgqr_out                                                   |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_out_multiple_noncontiguous_batch_dimensions                    |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_out_casts_only_final_result                                    |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_out_stride_alias_dtype_and_device_contract                     |      1 |       0 |        1 |
| tests/test_pad_enum.py                                  | test__pad_enum_constant                                                   |      1 |       0 |        1 |
| tests/test_pad_enum.py                                  | test__pad_enum_reflect                                                    |      1 |       0 |        1 |
| tests/test_pad_enum.py                                  | test__pad_enum_replicate                                                  |      1 |       0 |        1 |
| tests/test_pad_enum.py                                  | test__pad_enum_circular                                                   |      1 |       0 |        1 |
| tests/test_pdist_backward.py                            | test_pdist_backward                                                       |      1 |       0 |        1 |
| tests/test_pdist_backward.py                            | test_pdist_backward_p1                                                    |      1 |       0 |        1 |
| tests/test_pdist_backward.py                            | test_pdist_backward_pinf                                                  |      1 |       0 |        1 |
| tests/test_pdist_backward.py                            | test_pdist_backward_general                                               |      1 |       0 |        1 |
| tests/test_pixel_unshuffle.py                           | test_pixel_unshuffle                                                      |      1 |       0 |        1 |
| tests/test_pixel_unshuffle.py                           | test_pixel_unshuffle_out                                                  |      1 |       0 |        1 |
| tests/test_polar.py                                     | test_polar                                                                |      1 |       0 |        1 |
| tests/test_prelu.py                                     | test_prelu                                                                |      1 |       0 |        1 |
| tests/test_quantile.py                                  | test_quantile                                                             |      1 |       0 |        1 |
| tests/test_quantile.py                                  | test_quantile_dim                                                         |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d                                                 |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out                                             |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_padding_neutral                                 |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_all_padding_window                              |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_non_contiguous                              |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_storage_offset                              |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_resizes_and_adopts_quant_params             |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_is_input                                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_rejects_mismatched_out                      |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_rejects_wrong_device                        |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_invalid_params                                  |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_invalid_shapes                                  |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_empty_batch                                     |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_non_contiguous_input                            |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_quant_params                                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_unit_length                                     |      1 |       0 |        1 |
| tests/test_randn.py                                     | test_randn                                                                |      1 |       0 |        1 |
| tests/test_randn.py                                     | test_randn_large_output_offsets                                           |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_uses_flag_gems_view_path                                        |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_complex_view_semantics                                          |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_noncontiguous_complex_view                                      |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_non_complex_returns_input                                       |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_float8_returns_input                                            |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_autograd_view_relation                                          |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_conjugate_view_version_tracking                                 |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_conjugate_nonleaf_inplace_view_replay                           |      1 |       0 |        1 |
| tests/test_reglu.py                                     | test_reglu                                                                |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat                                                               |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_scalar_repeat_has_fresh_storage                                      |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward                                                      |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_leading_dims_round_between_sums                      |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_zero_repeat                                          |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_single_kernel                                        |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_scalar_repeat_retains_backward_and_fresh_storage                     |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy                                          |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_noncontiguous_input                      |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_storage_offset                           |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_independent_storage                      |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_zero_dim                                 |      1 |       0 |        1 |
| tests/test_resolve_conj.py                              | test_resolve_conj                                                         |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell                                               |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_non_contiguous                                |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_zero_sized                                    |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_invalid_input                                 |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_complex_rejected                              |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_autograd_graph                                |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_keyword_arguments                             |      1 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu                                                                |      1 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu_                                                               |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_runtime_tuple_keys_preserve_nested_abi_without_values                |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_do_not_keep_tensor_storage_alive                   |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_include_dtype_and_alignment                        |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_pointwise_schema_preserves_explicit_constexpr_arguments              |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps                            |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_all_negative_logits        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_weights_match_output       |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_forward                                               |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_backward                                              |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_lengths                                               |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_offsets                                               |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_backward_lengths                                      |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_lengths_out                                           |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_offsets_out                                           |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_backward_lengths_out                                  |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_backward_offsets_out                                  |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_backward_offsets                                      |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_indices_unsupported                                   |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_c_contiguous_stride_normal                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_c_contiguous_stride_with_zero_size                                   |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_f_contiguous_stride_normal                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_f_contiguous_stride_with_zero_size                                   |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_ordered_stride_normal                                                |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_ordered_stride_with_zero_size                                        |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_stride_order                                                         |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_shape_empty                                             |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_shape1                                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_shape2                                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_stride_empty                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_stride1                                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_stride2                                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_c_contiguous_empty                                               |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_c_contiguous1                                                    |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_heuristics_for_tile_size                                             |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_heuristics_for_num_warps                                             |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_contiguous                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_transposed_is_not_viewable                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_keeps_transposed_layout                               |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_unit_dims_any_stride                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_scalar_and_empty                                      |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_matches_torch_view                                    |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_broadcast_unbroadcastable_raises_runtime_and_value_error             |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_vjp                                                                  |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_registered_forward_backward                                          |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_pointwise_autograd                                                   |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_prepared_fresh_gradients                                             |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_prepared_current_stream_and_hooks                                    |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_prepared_saved_tensor_hook_layout                                    |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_sin_supplied_gradient                                                |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_prepared_rejects_incompatible_gradient_metadata                      |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_native_low_precision_cos_rounding                                    |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_recursive_higher_derivatives_match_native                            |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_mixed_layout_rounding                                                |      1 |       0 |        1 |
| tests/test_slice_scatter.py                             | test_slice_scatter                                                        |      1 |       0 |        1 |
| tests/test_slice_scatter.py                             | testslice_scatter_with_self_overlapping_input                             |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d_backward.py              | test_slow_conv_dilated3d_backward                                         |      1 |       0 |        1 |
| tests/test_sobol_engine_initialize_state_.py            | test_sobol_engine_initialize_state_                                       |      1 |       0 |        1 |
| tests/test_sort.py                                      | test_sort                                                                 |      1 |       0 |        1 |
| tests/test_sort.py                                      | test_packed_merge_reuses_int64_index_buffer                               |      1 |       0 |        1 |
| tests/test_sort.py                                      | test_sort_stable                                                          |      1 |       0 |        1 |
| tests/test_sort.py                                      | test_sort_stable_odd_hiddensize                                           |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                         | test_sparse_bsr_tensor_explicit_size                                      |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                         | test_sparse_bsr_tensor_infer_size                                         |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                         | test_sparse_bsr_tensor_blocksize                                          |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                         | test_sparse_bsr_tensor_rejects_wrong_layout                               |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_explicit_size                                      |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_infer_size                                         |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_infer_size_trailing_empty_rows                     |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_aliases_values                                     |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_rejects_dtype_mismatch                             |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_roundtrip_to_csr                                   |      1 |       0 |        1 |
| tests/test_sparse_mask_backward.py                      | test_sparse_mask_backward                                                 |      1 |       0 |        1 |
| tests/test_sparse_mask_backward.py                      | test_sparse_mask_backward_non_contiguous                                  |      1 |       0 |        1 |
| tests/test_sparse_mask_backward.py                      | test_sparse_mask_backward_needs_input_grad                                |      1 |       0 |        1 |
| tests/test_sparse_mask_backward.py                      | test_sparse_mask_backward_uncoalesced_sparse_self                         |      1 |       0 |        1 |
| tests/test_sparse_mask_backward.py                      | test_sparse_mask_dispatch_gradient                                        |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_addmm.py              | test_sparse_semi_structured_addmm                                         |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_addmm.py              | test_sparse_semi_structured_addmm_with_alpha_beta                         |      1 |       0 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai                                                      |      1 |       0 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai_small_int                                            |      1 |       0 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai_out                                                  |      1 |       0 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai_out_small_int                                        |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_v.py            | test_special_chebyshev_polynomial_v                                       |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_v.py            | test_special_chebyshev_polynomial_v_small_int                             |      1 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv                                                       |      1 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv_out                                                   |      1 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv_                                                      |      1 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv_small_int                                             |      1 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv_out_small_int                                         |      1 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv__small_int                                            |      1 |       0 |        1 |
| tests/test_special_i0e.py                               | test_special_i0e                                                          |      1 |       0 |        1 |
| tests/test_special_i0e.py                               | test_special_i0e_out                                                      |      1 |       0 |        1 |
| tests/test_special_log_ndtr.py                          | test_special_log_ndtr                                                     |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_small_int                                 |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1                                           |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_out                                       |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_out_rejects_integral_out                  |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_zero_pole                                 |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_value_ranges                              |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_int_grid                                  |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_positive_grids                            |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_scalar_params                             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_out_grid                                  |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_out_zero_pole                             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_noncontiguous                             |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py    | test_special_shifted_chebyshev_polynomial_t                               |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py    | test_special_shifted_chebyshev_polynomial_t_scalar_n                      |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py                  | test_special_xlog1py_backward                                             |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py                  | test_special_xlog1py_backward_edge                                        |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py                  | test_special_xlog1py_backward_non_contiguous                              |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py                  | test_special_xlog1py_backward_scalar                                      |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py                  | test_special_xlog1py_backward_needs_input_grad                            |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_config_round_trip                                                    |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_benchmark_round_trip                                                 |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_reload_existing_db_via_automap                                       |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_blob_mode_round_trip                                                 |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_parallel_connections_initialize_wal                                  |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_connection_retries_transient_lock                                    |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_connection_stops_retrying_at_deadline                                |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_connection_preserves_non_lock_error                                  |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_connection_rejects_file_database_without_wal                         |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_connection_preserves_memory_journal_mode                             |      1 |       0 |        1 |
| tests/test_stack_backward.py                            | test_stack_backward                                                       |      1 |       0 |        1 |
| tests/test_stack_backward.py                            | test_stack_backward_nonuniform_requires_grad                              |      1 |       0 |        1 |
| tests/test_stack_backward.py                            | test_torch_stack_dispatches_to_gems                                       |      1 |       0 |        1 |
| tests/test_stack_backward.py                            | test_torch_stack_cpu_autograd_isolated                                    |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_unsupported_shell_input_dtype                                   |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_finite_extremes                                                 |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_window_promotes_low_precision_input                             |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft                                                                 |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_center                                                          |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_torch_dispatch                                                  |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_real_output_and_complex_window_promotion                        |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_gradients                                                       |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_padding_and_promotion_gradients                                 |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_empty_signal_gradients                                          |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_lazy_views                                                      |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_chunked_forward_and_backward                                    |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_nonfinite                                                       |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_nonfinite_window_support                                        |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_empty_batch_or_signal_follows_native                            |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_invalid_inputs                                                  |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_center_rejects_explicit_align                                   |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_default_align_odd_window_native_boundary                        |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_fused_complex_window_gradients                                  |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_center_fused_complex_window_gradients                           |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_empty_batch_gradients                                           |      1 |       0 |        1 |
| tests/test_stft.py                                      | test_stft_center_empty_batch_gradients                                    |      1 |       0 |        1 |
| tests/test_swapaxes.py                                  | test_swapaxes                                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                                  | test_swapaxes_negative_dims                                               |      1 |       0 |        1 |
| tests/test_swapaxes.py                                  | test_swapaxes_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_swapaxes.py                                  | test_swapaxes_scalar_and_empty                                            |      1 |       0 |        1 |
| tests/test_swapaxes.py                                  | test_swapaxes_storage_offset_preserved                                    |      1 |       0 |        1 |
| tests/test_swapaxes.py                                  | test_swapaxes_shares_storage                                              |      1 |       0 |        1 |
| tests/test_swapaxes.py                                  | test_swapaxes_autograd                                                    |      1 |       0 |        1 |
| tests/test_swapaxes.py                                  | test_swapaxes_invalid_axes                                                |      1 |       0 |        1 |
| tests/test_swapaxes.py                                  | test_swapaxes_dispatch_reaches_gems_impl                                  |      1 |       0 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim                                                       |      1 |       0 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim_dtypes                                                |      1 |       0 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim_none                                                  |      1 |       0 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim_noncontiguous                                         |      1 |       0 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim_out                                                   |      1 |       0 |        1 |
| tests/test_threshold.py                                 | test_threshold                                                            |      1 |       0 |        1 |
| tests/test_threshold.py                                 | test_threshold_backward                                                   |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_complex                                      |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy                                              |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_scalar                                       |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_non_contiguous                               |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_same_dim_does_not_alias                      |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_transpose_copy_invalid_dims                                          |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_float8                                       |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_backward_basic                                             |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_backward_reduction                                         |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_backward_expand_broadcast                                  |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_backward_expand_rounding                                   |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_backward_noncontiguous_and_selective                       |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_backward_registered_dispatch                               |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_backward_fused_kernel_count                                |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_basic                                                      |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_with_reduction                                             |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_broadcast                                                  |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_large_reduction                                            |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_out                                                        |      1 |       0 |        1 |
| tests/test_trilinear.py                                 | test_trilinear_backward_regressions                                       |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_div                                                            |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_divide_                                                        |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_divide_scalar_scalar                                           |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_divide_tensor_int                                              |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_divide_tensor_scalar_int                                       |      1 |       0 |        1 |
| tests/test_trunc_divide.py                              | test_trunc_div_scalar_tensor_int                                          |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward                                                     |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_end_to_end                                          |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_expanded_grad                                       |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_empty                                               |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_odd_lengths_direct                                  |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_rng_contract                                        |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_version_counter                                     |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_inplace_on_clone                                    |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_kernel_ran                                          |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_rejected_call_preserves_data                        |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_rejected_call_does_not_advance_rng                  |      1 |       0 |        1 |
| tests/test_uniform_backward.py                          | test_uniform_backward_version_increments_exactly_once                     |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_acc_false                                           |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_acc_true                                            |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_index_dtype                                         |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_error_all_none                                      |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_error_too_many_indices                              |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_mixed_none_and_tensor                               |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py                     | test_upsample_bicubic2d_aa                                                |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py                     | test_upsample_bicubic2d_aa_backward                                       |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                         | test_upsample_linear1d_boundaries                                         |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                         | test_upsample_linear1d_backward                                           |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                         | test_upsample_linear1d_backward_bfloat16_cancellation                     |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py         | test_upsample_nearest_exact1d_backward                                    |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py         | test_upsample_nearest_exact1d_backward_with_scale                         |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py         | test_upsample_nearest_exact1d_backward_grad_input                         |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py         | test_upsample_nearest_exact1d_backward_empty                              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py         | test_upsample_nearest_exact1d_backward_uint8                              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py         | test_upsample_nearest_exact1d_backward_invalid_size                       |      1 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py           | test_validate_sparse_bsc_tensor_args                                      |      1 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py           | test_validate_sparse_bsc_tensor_args_invalid_indices                      |      1 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py           | test_validate_sparse_bsc_tensor_args_invalid_metadata                     |      1 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py           | test_validate_sparse_bsc_tensor_args_dispatch                             |      1 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py           | test_validate_sparse_bsc_tensor_args_zero_compressed_axis                 |      1 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py           | test_validate_sparse_bsc_tensor_args_zero_axis_metadata                   |      1 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py           | test_validate_sparse_bsc_tensor_args_zero_axis_invalid_indices            |      1 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py           | test_validate_sparse_bsc_tensor_args_empty_plain_stride                   |      1 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py           | test_validate_sparse_bsc_tensor_args_zero_batch_compressed_stride         |      1 |       0 |        1 |
| tests/test_validate_sparse_bsc_tensor_args.py           | test_validate_sparse_bsc_tensor_args_large_batch                          |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_direct                                               |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_end_to_end                                           |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_lazy_negative                                        |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_complex_negative_view                                |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_bridge_wired                                         |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_sparse_seed_cotangent                                |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_noncontiguous_grad                                   |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_hybrid_dense_dims                                    |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_empty                                                |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_rejects_non_coo                                      |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_coo_skips_override_on_capture_failure                         |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_preserves_native_autograd_for_non_coo                |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_keeps_coo_hybrid_on_bridge                           |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_forward_unchanged                                             |      1 |       0 |        1 |
| tests/test_values_backward.py                           | test_values_backward_kernel_ran                                           |      1 |       0 |        1 |
| tests/test_vdot_backward.py                             | test_vdot_backward                                                        |      1 |       0 |        1 |
| tests/test_vdot_backward.py                             | test_vdot_backward_stride2                                                |      1 |       0 |        1 |
| tests/test_vdot_backward.py                             | test_vdot_backward_complex                                                |      1 |       0 |        1 |
| tests/test_vdot_backward.py                             | test_vdot_backward_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_vdot_backward.py                             | test_vdot_backward_odd_sizes                                              |      1 |       0 |        1 |
| tests/test_vdot_backward.py                             | test_vdot_backward_empty                                                  |      1 |       0 |        1 |
| tests/test_vdot_backward.py                             | test_vdot_backward_rejects_shape_mismatch                                 |      1 |       0 |        1 |
| tests/test_vdot_backward.py                             | test_vdot_backward_rejects_non_scalar_grad                                |      1 |       0 |        1 |
| tests/test_vdot_backward.py                             | test_vdot_forward_backward_reaches_gems                                   |      1 |       0 |        1 |
| tests/test_vdot_backward.py                             | test_vdot_forward_backward_complex_reaches_gems                           |      1 |       0 |        1 |
| tests/test_vdot_backward.py                             | test_vdot_backward_keeps_cpu_autograd                                     |      1 |       0 |        1 |
| tests/test_weight_int4pack_mm_with_scales_and_zeros.py  | test_weight_int4pack_mm_with_scales_and_zeros                             |      1 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py        | test_wrapped_quantized_linear_prepacked                                   |      1 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py        | test_wrapped_quantized_linear_prepacked_empty_batch                       |      1 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py        | test_wrapped_quantized_linear_prepacked_empty_weight_dimension            |      1 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py        | test_wrapped_quantized_linear_prepacked_rejects_vector_input              |      1 |       0 |        1 |
| tests/test_zeros_like.py                                | test_zeros_like                                                           |      1 |       0 |        1 |
| tests/test_zeros_like.py                                | test_zeros_like_capped_grid_covers_all_tiles                              |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_hygon_mv_replay                                                      |      0 |       1 |        1 |
| tests/test_repeat.py                                    | test_kunlun_repeat_backward_launch_entry                                  |      0 |       1 |        1 |
| tests/test_repeat.py                                    | test_thead_scalar_repeat_integer_count                                    |      0 |       1 |        1 |
| tests/test_repeat.py                                    | test_iluvatar_repeat_high_rank                                            |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_negative_nonsquare         |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_kunlunxin_flash_negative_tail                                        |      0 |       1 |        1 |
| tests/test_sin_backward.py                              | test_backward_input_device_guard                                          |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_scalar                                                          |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_empty                                                           |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_kunlunxin_empty_sort_returns_fresh_contiguous_outputs                |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_invalid_dim                                                     |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_singleton_does_not_alias_input                                  |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_singleton_noncontiguous_input                                   |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_rejects_oversized_logical_extent                                |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_preserves_signed_zero_bits                                      |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_mthreads_fp32_merge_matches_native_nan_and_signed_zero               |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_nan_ordering_is_path_independent                                |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_kunlunxin_packed_sort_preserves_signed_zero_and_nan_bits             |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_hygon_radix32_preserves_nan_and_signed_zero                          |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_metax_radix_preserves_nan_and_signed_zero                            |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_metax_dense_int64_merge_large_row_ties                               |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_hygon_long_wide_int64_key_path                                       |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai_rejects_fp8                                          |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai_out_rejects_fp8                                      |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_v.py            | test_special_chebyshev_polynomial_v_rejects_fp8                           |      0 |       1 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv_float8                                                |      0 |       1 |        1 |
| tests/test_special_modified_bessel_k1.py                | test_special_modified_bessel_k1_float8                                    |      0 |       1 |        1 |
| tests/test_stft.py                                      | test_stft_ascend_complex_half_promotion                                   |      0 |       1 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim_large                                                 |      0 |       1 |        1 |
| tests/test_take_along_dim.py                            | test_take_along_dim_large_transposed                                      |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_required_tle_covers_every_primitive_the_ops_call                     |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_required_tle_keywords_exist_in_this_build                            |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_missing_keywords_reports_only_absent_names                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_missing_keywords_accepts_var_keyword                                 |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_missing_keywords_unreadable_signature_defers                         |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_missing_keywords_unwraps_triton_builtins                             |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_probe_honours_the_environment_opt_out                                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_env_disabled_spellings                                               |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_env_not_disabled_by_other_values                                     |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_probe_reports_a_reason_when_unavailable                              |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_probe_handles_runtime_error_from_tle_getattr                         |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_compile_error_is_recognised_by_module_and_name                       |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_unrelated_errors_are_not_compile_errors                              |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_compile_error_recognised_through_a_subclass                          |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_raised_inside_triton_distinguishes_the_deepest_frame                 |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_raised_inside_triton_ignores_unrelated_exception_types               |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_call_degrades_on_compile_error_and_memoizes                          |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_call_propagates_a_real_bug                                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_strict_mode_raises_instead_of_degrading                              |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_call_passes_arguments_through_and_returns_the_fast_result            |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_tile_helpers_agree_with_each_other                                   |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_tile_rows_is_a_power_of_two_within_bounds                            |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_tile_rows_never_returns_zero_for_an_overwide_row                     |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_tile_rows_shrinks_as_live_tiles_grow                                 |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_next_pow2_matches_triton_above_zero                                  |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_next_pow2_documented_difference_at_zero                              |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_has_no_duplicates                                                    |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                         | test_has_no_duplicates_on_an_empty_index                                  |      0 |       1 |        1 |
| tests/test_toolchain_compat_ascend.py                   | test_emitter_that_already_pins_is_left_alone                              |      0 |       1 |        1 |
| tests/test_toolchain_compat_ascend.py                   | test_changed_emitter_signature_is_left_alone                              |      0 |       1 |        1 |
| tests/test_toolchain_compat_ascend.py                   | test_tool_without_version_flag_is_not_shimmed                             |      0 |       1 |        1 |
| tests/test_toolchain_compat_ascend.py                   | test_pin_emits_compat_bytecode_version                                    |      0 |       1 |        1 |
| tests/test_toolchain_compat_ascend.py                   | test_pin_dumps_bytecode_when_debug_enabled                                |      0 |       1 |        1 |
| tests/test_upsample_linear1d.py                         | test_upsample_linear1d                                                    |      0 |       1 |        1 |
| tests/test_zeros_like.py                                | test_zeros_like_launch_core_dim_limit                                     |      0 |       1 |        1 |
| tests/test_zeros_like.py                                | test_zeros_like_factory_capped_grid_exact                                 |      0 |       1 |        1 |
| tests/test_zeros_like.py                                | test_zeros_like_ascend_review_options                                     |      0 |       1 |        1 |
| TOTAL                                                   |                                                                           |    398 |      67 |      465 |
