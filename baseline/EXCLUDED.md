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

### 采集器报"自定义计时契约"，3 个已采到（run 48254122255 实测）

生成壳子的 `custom timing/run contract requires a dedicated adapter` 说的是 benchmark
的 `run()` / `_benchmark_callable` 重写，不是算子本身。这四个的 native 算子都是单个标准
接口，采集器 `_build_profile_script_ops` 在 NVTX range 之前重建输入、range 里只包一次调用，
所以 benchmark 为了避开原地算子快路径而在计时闭包里 clone 的那套，采集侧不需要。

| 算子 | native 算子 | 预计 | 实采 |
|---|---|---|---|
| `convert_weight_to_int4pack` | `torch._convert_weight_to_int4pack` | 12 × 1 dtype | **12 ✓** |
| `cudnn_rnn_flatten_weight` | `aten::_cudnn_rnn_flatten_weight.default` | 60 × 2 dtype | **120 ✓** |
| `cudnn_rnn_flatten_weight_out` | `aten::_cudnn_rnn_flatten_weight.out` | 60 × 2 dtype | **120 ✓** |
| `weight_int4pack_mm_with_scales_and_zeros` | — | 16 × 3 dtype | **无 CUDA kernel，见下** |

预计数和实采数完全一致，三个模块的 grid 和 build_inputs 都对上了 benchmark。

`weight_int4pack_mm_with_scales_and_zeros` 和 `convert_weight_to_int4pack` 重写了 `run()`，
不走 `_measure_input`，所以记录暂时是惰性的——benchmark 读不到。前者还有一层：它的
`torch_op` 是 `_naive_dequant_mm`（Python 循环），上游若改走基类消费基线，必须同时把
`torch_op` 换成那个 aten 算子，否则 `speedup` 会被悄悄放大。两个模块的 docstring 都写了这条。

`cudnn_rnn_flatten_weight(_out)` 重写的是 `_benchmark_callable`，不在 `base.py:127` 的
四个受保护方法里，所以它们会消费这条记录；`latency_base` 会少掉每轮 clone 的开销，这正是
基线要的——测算子本身。

### 报"dtype 没 kernel"的，根因是索引张量的 dtype 建错了（run 48254122255 定位）

上一轮我按"本机 kernel 不支持 Half"处理，把 float16 用 `unsupported_reason` 挡掉、
把 float32 排到 `DTYPES[0]`。run 48254122255 证明这个判断是错的：错误信息从
`not implemented for 'Half'` 变成了 `not implemented for 'Float'`——不是某个 dtype
没 kernel，是**每个** dtype 都报同样的错。

真因在 `baseline/_recon.py` 的 `_INDEX_NAMES`。它列出"无论 case dtype 是什么都必须建成
整型索引"的参数名，而 `lengths`、`offsets`、`offset2bag` 都不在里面，于是这些张量被按
case dtype 建成了浮点，算子把索引 kernel 分派到浮点张量上。报错点名的是 **case dtype**，
读起来就像"本机没有这个 dtype 的 kernel"，其实不是。本地 CPU 上一行就能复现：

    aten::segment_reduce.out(data, "sum", lengths=<float32>, axis=0, unsafe=True, out=...)
      -> NotImplementedError: "_segment_reduce_lengths_cpu_kernel1" not implemented for 'Float'
    同样的调用，lengths 换成 int64  -> 正常返回

修法是在 `_INDEX_NAMES` 里补上这三个名字，上一轮的 dtype gate 全部撤掉。CPU 上验过，
三个 `segment_reduce` 变体在 float16 / float32 / bfloat16 下都能跑：

| 算子 | 预计记录数 |
|---|---|
| `segment_reduce_out` | 25 binding × 3 dtype = 75 |
| `segment_reduce_backward` | 25 × 3 = 75 |
| `segment_reduce_backward_out` | 25 × 3 = 75 |
| `embedding_bag_per_sample_weights_backward` | 4 × 1 = 4 |

`embedding_bag_per_sample_weights_backward` 顺带解决了。它的 benchmark 注释写明
"only supports float32"，而本机报 `'Float'` 没实现，上一轮我记下这是"矛盾，需要诊断"。
矛盾不存在：壳子把 `offsets` / `offset2bag` 建成了 float32，所以报的是 float32。补完名字
CPU 上直接通过。

**排查顺序**：skip 的原因如果点了某个 dtype，先查 `_INDEX_NAMES`，再怀疑 kernel。

### 三个壳子解析错了目标（run 48254122255）

| 算子 | 壳子取的 | benchmark 实际用的 | 结果 |
|---|---|---|---|
| `special_modified_bessel_i0` | `aten::special_modified_bessel_i0.default`（无 Half kernel） | `torch.i0`（有） | 已改写，本轮采到 5 shape × 3 dtype = 15 条 |
| `ctc_loss` | `aten::ctc_loss.IntList`（lengths 是 `int[]`） | lengths 传的是 int64 **张量**，走 `aten::ctc_loss.Tensor` | 已手写模块，12 binding × float32 |
| `jagged_to_padded_dense_forward` | `offsets` 用随机索引值 | `offsets` 必须是**累积**的，末位等于 `values` 的行数 | 已手写模块，7 shape × 3 dtype = 21 条，CPU 验过 |

`ctc_loss` 的 float16 仍然挡着，但不是因为缺 kernel：`_ctc_loss_reference`
（`test_ctc_loss.py:26`）在 half 下先 `.float()` 再算再转回去，它的 float16 计时是
cast + fp32 算子 + cast，本来就不是单个算子。

`jagged_to_padded_dense_forward` 的输入必须用 numpy 复现
（`np.random.seed(42)` + `np.random.randint`），因为 `values` 的长度是那次抽样的和。
numpy 本来就是 benchmark 的依赖，`native()` 里做了 import 守卫。

### 确认没有 CUDA kernel（run 48254122255）

`weight_int4pack_mm_with_scales_and_zeros` —— 上一轮我按"单个标准接口"写了模块，
本轮预检给出结论：

    Could not run 'aten::_weight_int4pack_mm_with_scales_and_zeros'
    with arguments from the 'CUDA' backend

stock torch 只注册了 schema，kernel 由 FlagGems 提供（`conf/operators.yaml` 的 labels
带 `KernelGen`）。这也解释了 benchmark 为什么用手写的 `_naive_dequant_mm` 做参考——
没有 native 可比。已改回带原因的拒绝模块，grid 和 inputs 保留，将来 torch 带上 kernel
只需改 `native()`。

### 归在"本机缺 kernel"里的 5 个，核过之后都不是缺 kernel

`max_unpool3d_backward`、`wrapped_quantized_linear_prepacked`、`nested_tensor_size`、
`nested_tensor_strides`、`nested_tensor_storage_offsets` 的 skip 文本读起来像后端问题，
逐个核过 benchmark 之后没有一个是。

**`max_unpool3d_backward` —— aten 没有 backward 重载（归第六类）**

schema 全量扫描只有 `aten::max_unpool3d` 和 `aten::max_unpool3d.out`，没有
`max_unpool3d_backward`。benchmark（`test_max_unpool3d.py:53`）是
`op_name="max_unpool3d", is_backward=True`，计时单元是基类对前向输出做的
`torch.autograd.grad`。和 `median_backward`、`margin_ranking_loss_backward` 同一族。
前向 `max_unpool3d` 已发布。

壳子报的 `aten::max_unpool3d() expected at most 5 argument(s) but received 6` 是假象：
benchmark 的 `get_input_iter` 产出的是 `torch.nn.functional.max_unpool3d` 的参数
（input, indices, kernel_size, stride, padding, output_size，6 个），而 aten 前向的签名是
`(self, indices, output_size, stride, padding)`，5 个且顺序不同。壳子把 F 层参数直接喂给
了 aten。

**`wrapped_quantized_linear_prepacked` —— 参考实现是拼接的（归第六类）**

`torch_op` 是 `torch_wrapped_quantized_linear_prepacked`
（`test_wrapped_quantized_linear_prepacked.py:24`），手写的组合：unpack 权重、
round/clamp 量化输入、matmul、乘 scale 加 bias、再 round/clamp。而且 `packed_weight` 是
`flag_gems._wrapped_linear_prepack` 产出的，建输入就要 FlagGems。

`aten::_wrapped_quantized_linear_prepacked` 存在，但它要的是 prepack 过的不透明 C++
对象，壳子传了普通张量，于是报 `Expected temporary cpp type wrapper`。

**nested_tensor 三个 —— 算子没问题，是匹配层描述不了输入**

aten 算子都在（`aten::_nested_tensor_size` / `_strides` / `_storage_offsets`），本地
CPU 上直接调也正常：

    nt = torch.nested.nested_tensor([randn(3), randn(4), randn(2)])
    torch.ops.aten._nested_tensor_size(nt)  ->  tensor([[3], [4], [2]])

卡住的是 `benchmark/baseline.py::describe_call`，它对张量做 `list(value.shape)`，而
nested tensor 的 `.shape` 和 `.stride()` 都抛
`Internal error: NestedTensorImpl doesn't support sizes`。`baseline/_common.py::describe`
同样。所以采集侧产不出 `config`，消费侧 `_capture_external_baseline` 也会抛——采到也查
不到。benchmark 自己是靠重写 `record_shapes`（`test_nested_tensor_size.py:39`）绕开的。

要收这三个，得给两边的 `describe` 各加一个 nested 分支（照 benchmark 的
`record_shapes` 那样，用 `unbind()` 逐个描述）。**已经加了**，见下一节。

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


## 第八轮：逐个核完剩下的算子，能改的都改了

这一轮把"只要 torch 有原生接口 + benchmark 里有对应 shape 就该采"这条原则套到剩下每一个
算子上，逐个看 benchmark 的 `torch_op` 到底调了什么。结果是 7 个算子可以采（已写成模块），
其余的不是壳子的问题，是 benchmark 的 native 腿本身就不是一个 native 调用。

### 改了共用的 describe：加一个 nested 分支

`benchmark/baseline.py::describe_call` 和 `baseline/_common.py::_describe_value` 各加一个
分支：张量 `is_nested` 时不走 `list(value.shape)`（会抛
`NestedTensorImpl doesn't support sizes`），而是 `unbind()` 后逐个描述，产出

    {"nested": [{"shape": ..., "dtype": ..., ...}, ...], "dtype": ..., "requires_grad": ...}

这和 benchmark 自己重写 `record_shapes` 的做法一致。`_matches` 对没有 `shape` 键的 dict
走全键相等比较，所以 nested 记录和 strided 记录不会互相撞上。

分支只在 `is_nested` 为真时才进，对非 nested 的张量一行代码都不改。拿已发布的 22322 条记录
跑了一遍 `lookup`（`verify_ambiguity2.py`）：`matched 15610 / invalid_latency 3818 /
shape_or_dtype_missing 2001 / ambiguous_match 893`，`changed: 0`，和改之前完全一致。

### 新增/重写的 7 个模块

| 算子 | 壳子为什么失败 | 怎么改的 | 预期记录数 |
| --- | --- | --- | --- |
| `nested_tensor_size` | describe 抛 `NestedTensorImpl doesn't support sizes` | 手写，输入照 `get_input_iter` 建 nested tensor | 3 × 6 = 18 |
| `nested_tensor_strides` | 同上 | 同上 | 18 |
| `nested_tensor_storage_offsets` | 同上 | 同上 | 18 |
| `transpose_copy` | `"random_update_from_to" not implemented for 'Float8_e4m3fn'` | benchmark 用 `torch.empty` 不填值（拷贝的耗时与数值无关），壳子用了 `random_`；改成 `torch.empty`。两个 test 共用 `op_name`，complex32/64/128 一并扫 | 6 × 8 = 48 |
| `dequantize` | `Could not run 'aten::random_.from'`（QuantizedCUDA） | 量化张量本来就不能 `random_` 填；照 `_input_fn` 在 CPU 上 `quantize_per_tensor` 再 `.to(device)` | 5 |
| `nested_compute_contiguous_strides_offsets` | 采集器 SIGSEGV | 这个算子解引用的是**主机**指针，CUDA 上的 sizes 矩阵会直接段错误；benchmark 就是为此把 sizes 建在 CPU 上的。模块里显式忽略传入的 device，固定建在 CPU | 6 |
| `convolution_overrideable_out` | 壳子解到 `aten::convolution_overrideable.out`（只注册了 PrivateUse1 的 stub） | benchmark 计的是 `torch.ops.aten.convolution`（`test_convolution_overrideable.py:150` 复用同一个 Benchmark，只有 `_out_gems` 给 gems 腿分配 `out`）；照已发布的 `convolution_overrideable.py` 写，保留 `ATEN_OVERLOAD = "convolution"` | 5 × 3 = 15 |

本地（torch 2.15 CPU）逐个核过契约：每个 (binding, dtype) 都能建输入、能跑、`config` 两两
不同（`uniq_cfg` 等于组合数），`key_shape` 无重复。合计约 128 条新记录。

`nested_compute_contiguous_strides_offsets` 有一个保留意见：它计的是主机算术，可能一个
device kernel 都不发。采集报"没有 kernel"而不是报错的话，那是算子本身的性质，不是壳子的问题。

### 核过之后确认不能采的，以及为什么

都是同一类原因：**benchmark 的 native 腿不是一个 native 调用**，所以没有可采的 native 基线。

- `resize_output`、`resize_output_` —— `torch_op` 是 `dummy_torch_op`，里面调
  `gems_resize_output`。native 腿本身就是 FlagGems 的实现，设计上就没有 native 基线。
- `scaled_dot_product_fused_attention_overrideable`、`..._backward` —— `torch_ref` 调
  `flag_gems.ops.scaled_dot_product_attention_forward`（`_backward` 的 `torch_op` 直接是
  `None`）。同上。
- `quantized_gru` —— `torch_gru_baseline` 调的是 `aten::gru.input`，而且参数是从
  `_FLOAT_PARAMS[id(params[0])]` 这张以 Python 对象 id 为键的旁表里取出来的**浮点**参数。
  既不是量化算子，也无法在 benchmark 之外复现这张旁表。
- `quantized_max_pool1d` —— `_torch_op` 是
  `torch.quantized_max_pool1d(_cpu_input(q_tensor), **kwargs)`，参考实现跑在 **CPU** 上。
- `nested_sum_backward` —— 参考是 `grad.unsqueeze(d).expand_as(self).contiguous()`，aten
  里没有对应的 backward 算子，属于拼接。
- `sparse_mask` —— `aten::sparse_mask` 只注册了 SparseCPU，没有 CUDA/SparseCUDA。
- `histogramdd` —— `_histogramdd_baseline` 里 `.float().cpu()`。
- `sspaddmm` —— `_torch_sspaddmm` 在 CPU 上以 fp32 跑完再转回来。
- `sparse_mm_reduce_impl_backward` —— `_TorchSparseMmReduceImplBackward` 在 CPU 副本上跑
  CPU kernel，还做了 fp32 升精度。

## 第九轮（run 48266340986）：前两轮修的 14 个全部采到

这一轮的采集队列正好是前两轮修好的 14 个算子（加上 8 个环境受限的、1 个派发丢掉的、
和已确认无需处理的那些，一共 54 个任务）。**14 个全部有结果，预计数和实采数一致。**

| 算子 | 预计 | 实采 |
| --- | --- | --- |
| `segment_reduce_out` | 75 | 75 |
| `segment_reduce_backward` | 75 | 75 |
| `segment_reduce_backward_out` | 75 | 75 |
| `transpose_copy` | 48 | 48（40 条带 kernel） |
| `ctc_loss` | 12 + float16 挡住 | 12 measured + 12 unsupported |
| `jagged_to_padded_dense_forward` | 21 | 21 |
| `convolution_overrideable_out` | 15 | 15 |
| `exponential_backward_` | 9 | 9 |
| `dequantize` | 5 | 5 |
| `embedding_bag_per_sample_weights_backward` | 4 | 4 |
| `nested_tensor_size` | 18 | 18，但全部无 kernel |
| `nested_tensor_strides` | 18 | 同上 |
| `nested_tensor_storage_offsets` | 18 | 同上 |
| `nested_compute_contiguous_strides_offsets` | 6 | 6，同上 |

基线 1323 → 1337 个算子，measured 记录 20980 → 21319，带指标 20246 → 20577，没有一个
算子掉记录；压缩后 91.5 MiB，`verify_ambiguity2` 22673 条 `changed: 0`。

### 四个算子确认真的不发 kernel，数据侧写 skip_reason

`nested_tensor_size` / `_strides` / `_storage_offsets` /
`nested_compute_contiguous_strides_offsets` 四个，三条判据同时成立：

- 全部记录 `num_kernels == 0`；
- 延迟平在底噪上，从最小形状到最大形状 `max/min ≤ 1.01`（2.94–3.07 µs）；
- 语义上确实只读 nested 元数据、或者只做主机算术。

所以数据侧按流程写 `skip_reason: "no CUDA kernel is launched, so NCU has nothing to
profile"` 并清空 `shapes`，留在文件里让增量模式不再排队。

**模块本身是对的，保留不动。** 上一轮给
`nested_compute_contiguous_strides_offsets` 留的那个保留意见（"可能一个 device kernel
都不发"）得到了证实；nested 三个也是同一回事——它们返回的是 CPU int64 张量。
给两边 `describe` 加的 nested 分支仍然是必要的：没有它这三个连记录都产不出来，
现在能产出记录、能判定、能标掉，而不是每轮都重排一次队。

### `transpose_copy` 有 8 条无 kernel，是 memcpy，不是漏采

48 条里 8 条 `num_kernels == 0`，而且正好是 `dim0 == dim1` 这一个 case 的全部 8 个
dtype——key 模式干净，机制也清楚：`transpose(0, 0)` 是恒等变换，源张量仍然连续，
于是这次拷贝落到 `cudaMemcpyAsync` 上，不是 kernel。这和 copy 家族
（`alias_copy_out`、`expand_copy` 等）profiling 为空是同一个原因。

按流程"能找出共同特征 → 保留全部记录、不写 `skip_reason`、不删"，48 条全留。

## 第十轮：补 85 个顶层算子名（目标凑到 1400）

前九轮都在修已有模块，这一轮补的是从来没有模块的名字。差口的性质和之前判断的一致：
已有的 1378 个模块覆盖的是 aten 的重载拼写（`mm_out`、`sum_dim`、`abs_out`），
而顶层算子名（`mm`、`sum`、`abs`）一个模块都没有。按
"torch 有原生接口 + benchmark 中有对应 shape" 这条判据筛，benchmark 里 1647 个
`op_name` 有 450 个没有模块，其中 446 个注册未被 vendor 分支门控。

### 13 个关键算子（644 条）

`addmm` 124、`mm` 124、`bmm` 90、`baddbmm` 90、`mul` 54(30)、`mv` 44、`topk` 42、
`sort` 25、`argmax`/`conv2d`/`glu`/`layer_norm`/`rms_norm` 各 15。

每个模块独立手写，不走 `tools/_common_generator_data.json`，docstring 里点名抄的是
哪个 benchmark。几处需要专门记一笔：

- GEMM 家族按 `gemm_layouts` 扫两种 B 布局，`min(shape[-2:]) == 1` 时第二种和第一种
  是同一个张量，跳过。两种布局只差 stride，`key_shape` 必须带上布局位，否则 JSON
  记录互相覆盖。`mv` 的判据是 `min(shape)`，不是后两维。
- `conv2d` 要跟 benchmark 一样关掉 cuDNN TF32，否则 float32 测到的是另一个 kernel。
- `mul` 保留 benchmark 对第一个形状额外产出的 `out=` 别名输出 case；它和普通 case
  的输入形状相同，靠 `key_shape` 里的 `shared_out` 区分。
- `topk` 的 `(4, 128, 64)` 出现两次、k 不同，k 进 key。

### 72 个普通算子（3240 条）

一元 pointwise 37、二元 pointwise 24、一元 reduction 11。形状按 `base.set_shapes`
的顺序算出来：先取算子自己的 core_shapes.yaml 条目，没有就取 benchmark 基类的条目，
再把基类 `set_more_shapes()` 的结果用 `dict.fromkeys` 去重合并——顺序和 benchmark
完全一致，所以记录描述的就是 `--base-data` 要比的那个 case。

定义域受限的（`log`、`log10`、`sqrt`、`rsqrt`）在 GRID 里标 `T!positive`。
`describe` 只记形状、dtype、stride，不记数值，所以约束数值不改变记录能匹配到什么。

`softmax` 砍掉 3 个一维 case（`[1048576]`、`[1049600]`、`[1073741824]`）：
`UnaryReductionBenchmark` 对一维输入不传 `dim`，而 `torch.softmax` 必须要 `dim`，
这几个 case 在 benchmark 里本身就抛错，没有可测的 workload。14 个 case 保留。

### 这一轮没有纳入的

- `is_backward=True` 的（`amin_backward`、`gelu_backward`、`mul_backward`、
  `deg2rad_backward`）：按既有判据，`*_backward` 只有在 aten 有显式 backward
  重载时才可采。
- `_saturate_weight_to_fp16`（native 腿是 `reference_op`，解析不出来）、
  `dropout`（`torch.nn.Dropout(p=0.5)` 是 Module 实例且不确定）、
  `equal`（benchmark 的 native 腿写的是 `torch.sub`，不是这个算子）、
  `add_relu_`（`a.copy_(torch.relu(a + b))` 是拼接）、
  `multiply_scalar`（另一个基类）。
- `floor_divide`、`floor_divide_`、`remainder`：整数除零。默认整数填充是
  `[-100, 100]`，含 0。
- `clone`、`alias_copy`：和 copy 家族同理，很可能落在 `cudaMemcpyAsync` 上采不到
  kernel，先不占名额。

### 预期

85 个模块、3884 条记录。本地已验证：每个模块都能解析到 native、每个
(case, dtype) 都能构造且描述唯一、`key_shape` 无碰撞、最小几个 case 能跑通。
有数据的算子数 1337 → 预期 1422，按历史采集损耗 ~15% 兜底也过 1400。

## 删掉 run 48266340986 里 skip 掉的 35 个模块

那一轮排了 54 个任务：4 个不是算子的辅助模块（`_common`、`_recon`、`_bench_call`、
`_benchmark_602`，采集器按缺少 contract 字段跳过，本来就该跳），14 个采到并合入，
剩下 35 个全部 skip。这 35 个这一轮一个都没改动，也都没有已发布的数据条目，
所以删掉它们不影响算子数，只是让采集不再每轮白排一遍队。

每个的原因早在 `no_need_ops.md` 里逐个定过性，这里只记分类和名单。

**native() 解析不到可计时的 callable（23 个）**

`act_quant_triton` `amin_` `beam_search_score` `beam_search_score_`
`diagonal_scatter_backward` `embedding_spmdm_grad` `histogram`
`linalg_matrix_sqrth` `linalg_matrix_sqrth_out` `linalg_polar` `linalg_polar_out`
`linear_backward` `margin_ranking_loss_backward` `median_backward`
`mixed_dtypes_linear` `philox_normal_` `quantized_batch_norm`
`scaled_dot_product_fused_attention_overrideable`
`scaled_dot_product_fused_attention_overrideable_backward`
`scaled_softmax_backward` `scaled_softmax_forward` `sparse_semi_structured_mm`
`sspaddmm` `weight_int4pack_mm_with_scales_and_zeros`

**pre-check 在本机跑不过（11 个）**

`histogramdd` `max_unpool3d_backward` `miopen_batch_norm` `nested_sum_backward`
`quantized_gru` `quantized_max_pool1d` `resize_output` `resize_output_`
`sparse_mask` `sparse_mm_reduce_impl_backward` `wrapped_quantized_linear_prepacked`

### 其中 8 个是"换环境就能采"，不是永久不能采

`mixed_dtypes_linear`、`sparse_semi_structured_mm` 要 sm80（kernel 只对 compute
capability 8.x 编，采集机是 H800/sm90）；`linalg_polar`、`linalg_polar_out`、
`linalg_matrix_sqrth`、`linalg_matrix_sqrth_out`、`philox_normal_` 要 torch 2.15
（2.11 没有这些 aten 重载）；`miopen_batch_norm` 要 ROCm。

这 8 个的模块本身是对的，换了机器或升了 torch 就能采。删掉是因为在当前采集环境下
它们每轮都白排一次队，要恢复直接从 git 历史取回来即可。

### `copy_op` 没有删

它不在这 35 个里——日志里是 `--ops operators not found, ignored: copy_op`，
skip 原因为空。这是 optest 的派发 bug：采集任务按文件名派发，采集器按 `OP_NAME`
匹配，而这个模块的 `OP_NAME` 是 `copy`（文件必须叫 `copy_op.py`，否则会遮蔽标准库
`copy`，连 `dataclasses` 都受影响）。模块是好的，要改的是 optest 那边。
