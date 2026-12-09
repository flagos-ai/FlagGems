# 不采集的算子记录

`collect_baseline_nvidia.py` 的 `_discover_ops` 直接 `glob("baseline/*.py")`，所以
`baseline/` 下有模块就会排成一个采集任务。本文件记录**已经删掉模块、不再排队**的算子，
以及为什么。删掉的都是 21 行的生成壳子（只有一句 `install(globals(), '<name>')`），
没有任何契约信息，删除不丢东西。

判定依据是 run 48219196084 的采集日志加上对 `benchmark/` 的核对，核对方法见
`skills/[临时]flaggems更新流程`。**注意采集器的 `No exact benchmark entry found` 不能
直接当证据**：它只认字面量 `op_name`，不套 `base.py:133` 的 `_backward` 后缀规则，也看不见
在类里计算的 `op_name`，本轮就误报了 4 个（见文末）。所以每一个都另外查过
`@pytest.mark.<name>` 和 `op_name=` 两处。

---

## A. 重名：已发布的是另一个拼写（4 个）

模块名和 benchmark 的生效 `op_name` 差一个下划线，去掉下划线的那个已经有数据。
按这个名字再采一份只会产生两条匹配同一次调用的记录，把两边都变成 `ambiguous_match`。

| 删掉的模块 | 已发布的 |
|---|---|
| `_adaptive_avg_pool3d` | `adaptive_avg_pool3d` |
| `_adaptive_avg_pool3d_out` | `adaptive_avg_pool3d_out` |
| `_linalg_eigh` | `linalg_eigh` |
| `_linalg_eigvals` | `linalg_eigvals` |

## B. `operators.yaml` 有 id，但 `benchmark/` 里没有任何入口（4 个）

FlagGems 认这个算子，但没写性能测试。`benchmark/` 里既没有 `@pytest.mark.<name>`
也没有 `op_name=` 命中（算子名在 benchmark 里出现过的，都是 `.unsqueeze(` 这类**调用**，
不是入口）。

- `foreach_max`
- `foreach_zero_`
- `nnpack_spatial_convolution_out`
- `scaled_dot_product_attention_backward`

没有 benchmark 就无从知道该在什么形状、dtype、参数上测。编一组输入采出来的数字，
匹配时会因为 `config.inputs` 对不上而永远查不到（`shape_or_dtype_missing`）；万一碰巧
撞上，等于把错误工况的数字当成真基线发布。要覆盖它们，得先给 FlagGems 加
`benchmark/test_<op>_perf.py`，走正常算子开发流程（`operators.yaml` 已有 id，还要加
`tests/` 的 marker 和 `tools/ci_checks/` 的四项检查）。那是上游开发任务，不是采集任务。

## C. `operators.yaml` 没有 id，`benchmark/` 里也没有入口（13 个）

壳子是从比 FlagGems 算子清单更宽的那份（验收看板口径）生成的，FlagGems 本身没声明
要支持。补 benchmark 之前得先定要不要进 FlagGems，是产品范围问题。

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
- `unsqueeze`
- `unsqueeze_`
- `transpose`（真算子是 `transpose_copy`，`test_transpose_copy.py` 里两处 `op_name`
  都是 `"transpose_copy"`）

## D. 参考实现依赖第三方库/三方扩展（17 个）

benchmark 的参考实现 import 了采集环境里装不上的东西，参考实现本身就不是 torch
native，没有可采的 native 基线。这些算子也不该由 FlagGems 的通用基线覆盖
（vLLM 相关的已迁到 FlagGems-vllm，TE 相关的在 `src/flag_gems/deprecated/`）。

| 依赖 | 算子 |
| --- | --- |
| TransformerEngine（`TE_OP` / `tex`） | `te_rmsnorm_fwd`、`te_rmsnorm_bwd`、`geglu`、`reglu`、`dgeglu`、`dreglu`、`dswiglu` |
| vLLM | `flash_attn_varlen_opt_func`、`fp8_mqa_logits` |
| DeepGEMM | `get_paged_mqa_logits_metadata` |
| flag_gems 自身的 triton 实现 | `bmm_w8a8_fp8`、`hc_split_sinkhorn_forward`、`max_pool2d_backward`、`dyn_quant_matmul_4bit`、`sobol_engine_draw`、`sobol_engine_initialize_state_` |
| 嵌套的本地 import | `weight_int4pack_mm` |

只删了 `baseline/` 下的采集壳子。算子本体、`benchmark/test_*.py` 和
`conf/operators.yaml` 的 id 都没动——那是上游产品范围的决定。

## E. 别名：benchmark 挂在另一个名字下（12 个）

和 A 类同理，这些名字永远不会有数据，只是 A 类是拼写重复、这 12 个是 benchmark
存在但生效 `op_name` 是另一个。采集器的 `Effective operator name differs` 就是这层
名称保护；保护的事实记在这里，不必每轮再产生一条 skip。

| 删除的壳子 | 生效名 |
| --- | --- |
| `expand` | `expand_copy` |
| `unbind` | `unbind_copy` |
| `view_as_complex` | `view_as_complex_copy` |
| `flatten` | `flatten_dense_tensors` |
| `huber_loss_out` | `huber_loss` |
| `lu_unpack_out` | `lu_unpack` |
| `special_erfinv_` | `special_erfinv` |
| `trilinear_out` | `trilinear` |
| `upsample_bilinear2d_backward_grad_input` | `upsample_bilinear2d_backward` |
| `batch_norm_with_update` | `_batch_norm_with_update` |
| `has_same_storage_numel` | `_has_same_storage_numel` |
| `pad_circular` | `_pad_circular` |

---

## 没有排除、仍在队列里的

### 采集器误报"无 benchmark 入口"，逐个核过（4 个）

采集器只认字面量 `op_name`，不套 `base.py:133` 的 `_backward` 后缀规则，也看不见在类里
计算的 `op_name`，所以把这四个报成"无 benchmark 入口"。入口都在。但按"torch 有原生接口
\+ benchmark 有对应 shape"这两条判，只有一个能采。

| 算子 | benchmark 入口 | 能否采 |
|---|---|---|
| `scaled_grouped_mm_v2` | `test_scaled_grouped_mm_v2.py:154`，`op_name` 在 `__init__` 里设 | **可采，已写模块**。`torch_op` 就是 `torch._scaled_grouped_mm_v2`，5 shape × 1 dtype(fp8_e4m3) |
| `histogram` | `test_histogram.py:67,91`，生效名 `histogram.bin_ct` / `histogram.bins_tensor` | **不能采**。`torch.histogram` 没有 CUDA 实现，benchmark 的 `torch_op` 把输入搬到 CPU 算完再拷回来（`_bin_ct_torch_cpu`, `:37`）。本机没有可计时的 CUDA native 算子，同 `sspaddmm`，归第四类 |
| `median_backward` | `test_median.py:213` `op_name="median", is_backward=True` | **不能采**。aten 没有 `median_backward`；`conf/operators.yaml:14398` 的 `for:` 是 `median` / `median.dim`，description 写明"exercised through the autograd of the forward operator"。计时单元是 `torch.autograd.grad`（`_benchmark_callable`, `:195`），走的是 autograd 引擎而不是单个算子，归第六类 |
| `margin_ranking_loss_backward` | `test_margin_ranking_loss.py:71` `op_name="margin_ranking_loss", is_backward=True` | **不能采**。同上，`conf/operators.yaml:13860` 的 `for:` 只有 `margin_ranking_loss`，没有 backward 重载 |

对比一下能采的 backward：`log_sigmoid_backward_out` 能采是因为 aten 真有
`log_sigmoid_backward.grad_input` 这个重载。backward 算子可采的充分条件是 aten 有显式的
backward overload，而不是 benchmark 里有 `is_backward=True` 的入口。

### 采集器报"自定义计时契约"，实际可采，已写成模块（4 个）

生成壳子的 `custom timing/run contract requires a dedicated adapter` 说的是 benchmark
的 `run()` / `_benchmark_callable` 重写，不是算子本身。这四个的 native 算子都是单个标准
接口，采集器 `_build_profile_script_ops` 在 NVTX range 之前重建输入、range 里只包一次调用，
所以 benchmark 为了避开原地算子快路径而在计时闭包里 clone 的那套，采集侧不需要。

| 算子 | native 算子 | 记录数 |
|---|---|---|
| `weight_int4pack_mm_with_scales_and_zeros` | `aten::_weight_int4pack_mm_with_scales_and_zeros` | 16 × 3 dtype |
| `convert_weight_to_int4pack` | `torch._convert_weight_to_int4pack` | 12 × 1 dtype |
| `cudnn_rnn_flatten_weight` | `aten::_cudnn_rnn_flatten_weight.default` | 60 × 2 dtype |
| `cudnn_rnn_flatten_weight_out` | `aten::_cudnn_rnn_flatten_weight.out` | 60 × 2 dtype |

`weight_int4pack_mm_with_scales_and_zeros` 和 `convert_weight_to_int4pack` 重写了 `run()`，
不走 `_measure_input`，所以记录暂时是惰性的——benchmark 读不到。前者还有一层：它的
`torch_op` 是 `_naive_dequant_mm`（Python 循环），上游若改走基类消费基线，必须同时把
`torch_op` 换成那个 aten 算子，否则 `speedup` 会被悄悄放大。两个模块的 docstring 都写了这条。

`cudnn_rnn_flatten_weight(_out)` 重写的是 `_benchmark_callable`，不在 `base.py:127` 的
四个受保护方法里，所以它们会消费这条记录；`latency_base` 会少掉每轮 clone 的开销，这正是
基线要的——测算子本身。

### dtype 没 kernel：壳子被预检卡死，不是算子不行（6 个）

`collect_baseline_nvidia.py` 的 `_check_one_op` 只拿 `grid()[0]` 和 **`DTYPES[0]`** 探一次，
而且**不读 `unsupported_reason`**。所以 `DTYPES[0]` 那个 dtype 没 kernel，整个算子就在
正式采集前被判 skip，其余 dtype 一条都采不到。这是采集器的设计缺陷——更一般的修法是让
`_check_one_op` 逐个 dtype 试、或者让它也读 `unsupported_reason`（在 optest 里改一处）。

模块侧的修法：把有 kernel 的 dtype 排到 `DTYPES` 第一位，再用 `unsupported_reason` 把没
kernel 的那个挡掉。已这样改了 5 个：

| 算子 | 挡掉的 dtype | 保留 | 缺的 kernel |
|---|---|---|---|
| `segment_reduce_out` | float16 | float32, bfloat16 | `_segment_reduce_cuda_kernel1` |
| `segment_reduce_backward` | float16 | float32, bfloat16 | `_segment_reduce_cuda_lengths_offsets_backward_kernel1` |
| `segment_reduce_backward_out` | float16 | float32, bfloat16 | 同上 |
| `jagged_to_padded_dense_forward` | float16 | float32, bfloat16 | `jagged_indices` |
| `ctc_loss` | float16 | float32 | `ctc_loss_cuda` |

`ctc_loss` 的 float16 另有一层：benchmark 的 `_ctc_loss_reference`
（`test_ctc_loss.py:26`）在 half 下先 `.float()` 再算再转回去，所以它的 float16 计时是
cast + fp32 算子 + cast，本来就不是单个算子。

**bfloat16 没有验证**。报错只点了 `'Half'`，bf16 是按"同一个 dispatch 宏通常带上它"推的。
下一轮采集若 bf16 也挂，整个算子会再失败一次，那时把 gate 扩到 bf16。

还有一个同类但**没修**：`embedding_bag_per_sample_weights_backward`。它的
benchmark（`test_embedding_bag_per_sample_weights_backward.py:51`）注释写明
"only supports float32"，`dtypes=[torch.float32]`，而本机报的恰恰是
`"_embedding_bag_per_sample_weights_backward_cuda" not implemented for 'Float'`。
唯一的 dtype 就是报错那个，挡掉就什么都不剩。两边说法矛盾，大概是壳子重建的参数和
benchmark 实际传的不一致，需要一次诊断性采集才能定位。

### 另一类壳子解析错了 native（1 个）

`special_modified_bessel_i0` 的壳子取 `ATEN_OVERLOAD =
"special_modified_bessel_i0.default"`，报
`"modified_bessel_i0_cuda" not implemented for 'Half'`。但 benchmark 的 `torch_op` 是
`torch.i0`（`test_special_modified_bessel_i0.py:27`），和 aten 的 special 函数族入口是**两个
不同算子**，`torch.i0` 有 Half kernel。同一个测试文件里 `_out` 那条（`:37`）也是 `torch.i0`，
它生成的模块就用了 `torch.i0`，三个 float dtype 全采到了——这是不用加 gate 的证据。
已改写成 `native()` 返回 `torch.i0`，5 shape × 3 dtype。

### 计时闭包里带 clone/view，按 kernel 口径仍可采（1 个）

`exponential_backward_` —— `test_exponential_.py` 里有入口，`aten::exponential_` 也存在
（`conf/operators.yaml` 的 `for: ['exponential_']`）。benchmark 两条腿都在计时闭包里
`clone()`，因为 `exponential_` 原地写、base.py 两条腿共用 `args`。

采集侧不需要这个 clone：`_build_profile_script_ops` 在 NVTX range 之前重建输入，range 里
只包一次调用，ncu 只归因 range 内的 kernel。所以采到的是 `aten::exponential_` 本身，比
benchmark 自己的 native 腿窄一次拷贝。已按这个口径写成模块。

`native()` 里有一次 `detach()`：base.py 对 is_backward 的浮点参数原地设
`requires_grad_(True)`，而对 requires-grad 的 leaf 做原地写会报错。`detach()` 返回 view、
不发 kernel，不进计量；`config()` 仍记 `requires_grad=True`，因为那是 benchmark 实际传的。

### 仍然不能采：没有单个 native 接口（2 个）

`beam_search_score`、`beam_search_score_` —— torch 里没有叫这个名字的算子，benchmark 的
参考是 `log_probs + beam_scores.unsqueeze(-1)`。`[B, V]` 和 `[B]` 不广播，`torch.add`
单独调不通，必须带 `unsqueeze`，不满足"torch 有原生接口"这一条。
