# 无需处理算子列表

采集侧**无需再处理**的算子，共 88 个。每类给出核心原因。
判定依据和逐个核对过程见 [`EXCLUDED.md`](EXCLUDED.md)（其中第一、二类的壳子
已从 `baseline/` 删除，其余各类壳子保留，模块里写了带原因的拒绝说明）。

末尾另列 17 个**不属于无需处理**的算子（换环境可采、已修待采、可补模块）。

| 类别 | 个数 | 壳子 |
| --- | --- | --- |
| 一、yaml 有 id，benchmark 无入口 | 4 | 已删 |
| 二、无 id、benchmark 也无入口 | 13 | 已删 |
| 三、重名，生效名已有数据 | 4 | 已删 |
| 四、本机后端缺 kernel 或该 dtype 未实现 | 26 | 保留 |
| 五、依赖外部库/三方扩展 | 17 | 保留 |
| 六、参考实现只能拼接 | 7 | 保留 |
| 七、计时单元不是单个算子 | 7 | 保留 |
| 八、别名，生效名已有数据 | 12 | 保留 |

---

## 一、`operators.yaml` 有 id，但 benchmark 无入口（4 个）

**核心原因：没有 benchmark 入口，就无从知道该在什么形状、dtype、参数上采数。**
编一组输入采出来的数字，匹配时会因为 `config.inputs` 对不上而永远查不到
（`shape_or_dtype_missing`）；万一碰巧撞上，等于把错误工况的数字当成真基线发布。

FlagGems 认这个算子，但没写性能测试。要覆盖，得先按正常算子开发流程补
`benchmark/test_<op>_perf.py`（外加 `tests/` marker 和 `tools/ci_checks/` 四项检查）。
那是上游开发任务，不是采集任务。

判定口径：`benchmark/` 下既没有 `@pytest.mark.<name>`，也没有 `op_name=` 命中。
算子名在 benchmark 里出现过的，都是 `.unsqueeze(` 这类**调用**，不是入口。

- `foreach_max`
- `foreach_zero_`
- `nnpack_spatial_convolution_out`
- `scaled_dot_product_attention_backward`

## 二、`operators.yaml` 无 id，benchmark 也无入口（13 个）

**核心原因：同上，且 FlagGems 本身没声明要支持。** 壳子是从比 FlagGems 算子清单
更宽的那份（验收看板口径）生成的。补 benchmark 之前得先定要不要进 FlagGems，
是产品范围问题。

- `dunder_ior_scalar`
- `dunder_ior_tensor`
- `expand_`
- `functional_assert_async`
- `hsplit`
- `lshift`
- `row_indices`
- `silu_and_mul_out`
- `sparse_attn_triton`
- `unsafe_split_with_sizes`
- `unsqueeze`（benchmark 里的 `unsqueeze` 都是 `.unsqueeze(` 调用）
- `unsqueeze_`
- `transpose`（真算子是 `transpose_copy`，`test_transpose_copy.py` 两处 `op_name` 都是 `"transpose_copy"`）

## 三、重名，生效名已有数据（4 个）

**核心原因：壳子是多余的拼写，生效名已经采到了。**

| 删除的壳子 | 已发布的生效名 |
| --- | --- |
| `_adaptive_avg_pool3d` | `adaptive_avg_pool3d` |
| `_adaptive_avg_pool3d_out` | `adaptive_avg_pool3d_out` |
| `_linalg_eigh` | `linalg_eigh` |
| `_linalg_eigvals` | `linalg_eigvals` |

## 四、本机后端缺 kernel 或该 dtype 未实现（26 个）

**核心原因：H800/CUDA 上没有可计时的 native kernel。** 要么算子只注册在
CPU/Quantized/Meta/PrivateUse1 上，要么 CUDA kernel 不支持 benchmark 用的 dtype。
这不是壳子的问题，换不了写法。

dtype 未实现（CUDA kernel 存在，但不接 benchmark 用的 Half/Float）：

| 算子 | 报错 |
| --- | --- |
| `ctc_loss` | `"ctc_loss_cuda" not implemented for 'Half'` |
| `segment_reduce_out` | `"_segment_reduce_cuda_kernel1" not implemented for 'Half'` |
| `segment_reduce_backward` | `..._backward_kernel1 not implemented for 'Half'` |
| `segment_reduce_backward_out` | 同上 |
| `special_modified_bessel_i0` | `"modified_bessel_i0_cuda" not implemented for 'Half'` |
| `jagged_to_padded_dense_forward` | `"jagged_indices" not implemented for 'Half'` |
| `embedding_bag_per_sample_weights_backward` | `..._cuda" not implemented for 'Float'` |

CUDA 后端没有该算子（`Could not run 'aten::...' with arguments from the 'CUDA' backend`）：

| 算子 | 缺的 aten 调用 |
| --- | --- |
| `sparse_mask` | `aten::sparse_mask` |
| `sparse_mm_reduce_impl_backward` | `aten::_sparse_mm_reduce_impl_backward` |
| `histogramdd` | `aten::_histogramdd_bin_edges` |
| `nested_sum_backward` | `aten::_nested_sum_backward` |
| `resize_output` | `aten::_resize_output_` |
| `resize_output_` | `aten::_resize_output_` |
| `quantized_gru` | `aten::quantized_gru.input` |
| `quantized_max_pool1d` | `aten::random_.from` on QuantizedCUDA |
| `dequantize` | `aten::random_.from` on QuantizedCUDA |

只注册在别的 dispatch key 上：

| 算子 | 注册位置 |
| --- | --- |
| `quantized_batch_norm` | QuantizedCPU only；且 benchmark 重写了 `run()`，不走 `_measure_input`，采到也用不上 |
| `sspaddmm` | 无 CUDA kernel；benchmark 的参考把输入搬到 CPU 重建 sparse COO 再拼稀疏 matmul |
| `scaled_dot_product_fused_attention_overrideable` | PrivateUse1 钩子，无 CUDA kernel |
| `scaled_dot_product_fused_attention_overrideable_backward` | 同上 |
| `convolution_overrideable_out` | `convolution_overrideable not implemented`，只给非 CPU/CUDA/MKLDNN 后端 |

torch 内部报错 / benchmark 传的参数 torch 不接受：

| 算子 | 报错 |
| --- | --- |
| `nested_tensor_size` | `Internal error: NestedTensorImpl doesn't support sizes` |
| `nested_tensor_strides` | 同上 |
| `nested_tensor_storage_offsets` | 同上 |
| `max_unpool3d_backward` | `aten::max_unpool3d() expected at most 5 argument(s) but received 6` |
| `wrapped_quantized_linear_prepacked` | `Expected temporary cpp type wrapper` |

## 五、依赖外部库/三方扩展（17 个）

**核心原因：benchmark 的参考实现 import 了采集环境里装不上的东西**
（TransformerEngine、vLLM、DeepGEMM，或 FlagGems 自己的 triton 实现）。
参考实现本身就不是 torch native，没有可采的 native 基线。

| 依赖 | 算子 |
| --- | --- |
| TransformerEngine (`TE_OP` / `tex`) | `te_rmsnorm_fwd`、`te_rmsnorm_bwd`、`geglu`、`reglu`、`dgeglu`、`dreglu`、`dswiglu` |
| vLLM | `flash_attn_varlen_opt_func`、`fp8_mqa_logits` |
| DeepGEMM | `get_paged_mqa_logits_metadata` |
| flag_gems 自身实现 | `bmm_w8a8_fp8`、`hc_split_sinkhorn_forward`、`max_pool2d_backward`、`dyn_quant_matmul_4bit`、`sobol_engine_draw`、`sobol_engine_initialize_state_` |
| 嵌套的本地 import | `weight_int4pack_mm` |

## 六、参考实现只能拼接（7 个）

**核心原因：torch 没有对应的单个标准接口，benchmark 的参考是多个算子组合。**
基线选取规则禁止拼接——拼出来的数字会被当成真基线发布。

| 算子 | 参考实现的组合方式 |
| --- | --- |
| `amin_` | aten 只有 `amin.default` / `amin.out`，没有 `amin_`；参考是 `amin` + `copy_` |
| `linear_backward` | 只注册在 Meta，无 CUDA kernel；参考是两个 matmul + 一个 sum |
| `diagonal_scatter_backward` | torch 里是 composite derivative，没有这个算子；参考组合 `diagonal` 等 |
| `scaled_softmax_forward` | 参考是 multiply + softmax |
| `scaled_softmax_backward` | 参考是 multiply + sum + subtract |
| `act_quant_triton` | 2.15 schema 全量扫描里没有任何 `act_quant` schema |
| `embedding_spmdm_grad` | 同上，没有任何 `spmdm` schema |

## 七、计时单元不是单个算子（7 个）

**核心原因：benchmark 自定义了 `run()`，或者计时闭包里带 `clone()`/view 操作，
测的不是一个 aten 算子。** 采到的数字和 benchmark 要对比的量不同口径。

| 算子 | 原因 |
| --- | --- |
| `cudnn_rnn_flatten_weight` | 自定义计时契约，需要专门适配器 |
| `cudnn_rnn_flatten_weight_out` | 同上 |
| `convert_weight_to_int4pack` | 同上 |
| `weight_int4pack_mm_with_scales_and_zeros` | 同上 |
| `exponential_backward_` | 两个计时闭包里都有 `clone()`，计时含一次拷贝 |
| `beam_search_score` | 参考是 `log_probs + beam_scores.unsqueeze(-1)`，`unsqueeze` 没法从计时里拿掉 |
| `beam_search_score_` | 同上 |

## 八、别名，生效名已有数据（12 个）

**核心原因：壳子名不是 benchmark 的生效 `op_name`，数据已在生效名下。**
和第三类一样是多余拼写，只是壳子还留着。

| 壳子 | 生效名 |
| --- | --- |
| `expand` | `expand_copy` |
| `flatten` | `flatten_dense_tensors` |
| `unbind` | `unbind_copy` |
| `view_as_complex` | `view_as_complex_copy` |
| `huber_loss_out` | `huber_loss` |
| `lu_unpack_out` | `lu_unpack` |
| `trilinear_out` | `trilinear` |
| `special_erfinv_` | `special_erfinv` |
| `upsample_bilinear2d_backward_grad_input` | `upsample_bilinear2d_backward` |
| `batch_norm_with_update` | 采集器报无 benchmark 入口，生效名另有拼写 |
| `has_same_storage_numel` | 同上 |
| `pad_circular` | 同上 |

---

# 不属于无需处理（17 个）

## 换环境就能采（8 个）

| 算子 | 需要什么 |
| --- | --- |
| `mixed_dtypes_linear` | sm80 机器——kernel 只对 compute capability 8.x 编，采集机是 H800/sm90 |
| `sparse_semi_structured_mm` | 同上 |
| `linalg_polar` | 升级 torch——2.11 无、2.15 有 |
| `linalg_polar_out` | 同上 |
| `linalg_matrix_sqrth` | 同上 |
| `linalg_matrix_sqrth_out` | 同上 |
| `philox_normal_` | 同上（`aten::_philox_normal_`） |
| `miopen_batch_norm` | ROCm 平台——`ATen not compiled with MIOpen support` |

## 已修，等下一轮采集（2 个）

`scaled_mm`、`scaled_mm_out`——已加 `unsupported_reason` 门禁，跳过 cuBLAS 不支持的
e5m2×e5m2 组合。上一轮采了 30 条后报错退出，partial 数据没有合入（增量模式只排
无数据的算子，合了就永远不会重采）。

## 采集器误报，实际有入口可补模块（4 个）

采集器的 `No exact benchmark entry found` 只匹配字面量 `op_name`，漏掉
`base.py:133` 的 `_backward` 后缀规则和在类里计算 `op_name` 的情况。

| 算子 | benchmark 位置 |
| --- | --- |
| `median_backward` | `test_median.py:213` `op_name="median", is_backward=True` |
| `margin_ranking_loss_backward` | `test_margin_ranking_loss.py:71` 同上 |
| `scaled_grouped_mm_v2` | `test_scaled_grouped_mm_v2.py:154`，`op_name` 在类里设 |
| `histogram` | `test_histogram.py:67,91`，生效名是 `histogram.bin_ct` / `histogram.bins_tensor`，要写两个模块 |

## 采集侧派发 bug（1 个）

`copy_op`——日志里是 `--ops operators not found, ignored: copy_op`，skip 原因为空。
采集任务按**文件名**派发，采集器按 `OP_NAME` 匹配，而这个模块的 `OP_NAME` 是 `copy`
（文件必须叫 `copy_op.py`，否则会遮蔽标准库 `copy`，`dataclasses` 都会受影响）。
要改 optest 的派发，或在 `--ops` 解析里加文件名别名。

## 真实失败，需定位（2 个）

| 算子 | 现象 |
| --- | --- |
| `nested_compute_contiguous_strides_offsets` | 子进程 SIGSEGV（code=-11） |
| `transpose_copy` | `random_update_from_to` not implemented for `Float8_e4m3fn` |
