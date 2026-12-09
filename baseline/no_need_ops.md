# 无需处理算子列表

这里记录的是**采集侧无需再处理**的算子：`benchmark/` 里没有任何入口，
因而没有可对齐的形状、dtype 和参数。模块壳子已从 `baseline/` 删除，
详细判定过程见 [`EXCLUDED.md`](EXCLUDED.md)。

核心原因只有一条：**没有 benchmark 入口，就无从知道该在什么工况上采数。**
编一组输入采出来的数字，匹配时会因为 `config.inputs` 对不上而永远查不到
（`shape_or_dtype_missing`）；万一碰巧撞上，等于把错误工况的数字当成真基线发布。

判定口径：`benchmark/` 下既没有 `@pytest.mark.<name>`，也没有 `op_name=` 命中。
算子名在 benchmark 里出现过的，都是 `.unsqueeze(` 这类**调用**，不是入口。

## A. `operators.yaml` 有 id，但 benchmark 无入口（4 个）

FlagGems 认这个算子，但没写性能测试。要覆盖，得先按正常算子开发流程补
`benchmark/test_<op>_perf.py`（外加 `tests/` marker 和 `tools/ci_checks/` 四项检查）。
那是上游开发任务，不是采集任务。

| 算子 | 核心原因 |
| --- | --- |
| `foreach_max` | yaml 有 id，benchmark 无入口 |
| `foreach_zero_` | yaml 有 id，benchmark 无入口 |
| `nnpack_spatial_convolution_out` | yaml 有 id，benchmark 无入口 |
| `scaled_dot_product_attention_backward` | yaml 有 id，benchmark 无入口 |

## B. `operators.yaml` 无 id，benchmark 也无入口（13 个）

壳子是从比 FlagGems 算子清单更宽的那份（验收看板口径）生成的，FlagGems 本身
没声明要支持。补 benchmark 之前得先定要不要进 FlagGems，是产品范围问题。

| 算子 | 核心原因 |
| --- | --- |
| `dunder_ior_scalar` | 无 id、无 benchmark 入口 |
| `dunder_ior_tensor` | 无 id、无 benchmark 入口 |
| `expand_` | 无 id、无 benchmark 入口 |
| `functional_assert_async` | 无 id、无 benchmark 入口 |
| `hsplit` | 无 id、无 benchmark 入口 |
| `lshift` | 无 id、无 benchmark 入口 |
| `row_indices` | 无 id、无 benchmark 入口 |
| `silu_and_mul_out` | 无 id、无 benchmark 入口 |
| `sparse_attn_triton` | 无 id、无 benchmark 入口 |
| `unsafe_split_with_sizes` | 无 id、无 benchmark 入口 |
| `unsqueeze` | 无 id、无 benchmark 入口；benchmark 里的 `unsqueeze` 都是 `.unsqueeze(` 调用 |
| `unsqueeze_` | 无 id、无 benchmark 入口 |
| `transpose` | 无 id、无 benchmark 入口；真算子是 `transpose_copy`，`test_transpose_copy.py` 两处 `op_name` 都是 `"transpose_copy"` |

## 附：同批删除但原因不同的 4 个

不是"没有 benchmark"，而是**重名**——生效名已经有数据，壳子是多余的拼写。

| 删除的壳子 | 已发布的生效名 |
| --- | --- |
| `_adaptive_avg_pool3d` | `adaptive_avg_pool3d` |
| `_adaptive_avg_pool3d_out` | `adaptive_avg_pool3d_out` |
| `_linalg_eigh` | `linalg_eigh` |
| `_linalg_eigvals` | `linalg_eigvals` |

## 不在本列表里的

采集器的 `No exact benchmark entry found` 会误报：它只匹配字面量 `op_name`，
漏掉 `base.py:133` 的 `_backward` 后缀规则和在类里计算 `op_name` 的情况。
下面 4 个被它报成"无 benchmark 入口"，实际有入口、可以补模块，**没有排除**：

`median_backward`、`margin_ranking_loss_backward`、`scaled_grouped_mm_v2`、`histogram`

定位见 `EXCLUDED.md` 末节。
