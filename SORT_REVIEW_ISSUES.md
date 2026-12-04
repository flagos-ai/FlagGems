# Sort / sort_stable Review 问题汇总

## 基本信息

| 项目 | 内容 |
| --- | --- |
| PR | [#8070 [Hopper][Metax][PPU][Mthreads][Hygon] Optimize sort and sort_stable](https://github.com/flagos-ai/FlagGems/pull/8070) |
| 基线分支 | `lutao:hopper/sort` |
| 基线提交 | `c4dadc35f602f20c4e28c98788899c67e3987bb2` |
| 修复分支 | `codex/fix-sort-review-issues` |
| Reviewer | `Vincent-Xiao` |
| Review 状态 | `COMMENTED`，未给出 `Request changes` |
| 评论数量 | 共 11 条：6 条行内评论、4 条 reviewer 普通评论、1 条原始 PR 关联信息 |

原始关联信息指向 Metax/PPU/Mthreads/Hygon 的早期实现 PR
[#9188](https://github.com/flagos-ai/FlagGems/pull/9188)，不属于待修复问题。

## 问题分布

- **Hygon**：4 条行内问题，主要涉及输入边界、NaN key 编码和 32 位整数溢出。
- **Hopper**：1 条行内问题，Packed Merge 的临时 key buffer 显存开销较大。
- **Metax / PPU**：1 条行内问题，`n == 1` 时返回输入 Tensor，存在 alias 语义风险。
- **跨后端**：代码重复、stable 测试覆盖、硬件参数调优和国产后端性能数据缺失。

部分评论虽然定位在 Hygon 文件，但问题可能存在于其他后端的复制实现中。Reviewer 也多次指出 Hygon 已有相对完整的保护或优化实现，例如输入检查、ping-pong key buffer 复用和 singleton kernel，因此修复时应优先抽取公共逻辑，避免只修改单一后端。

## 本次修复进展（全后端代码，PPU / Hygon 实测）

### 验证环境

| 项目 | 内容 |
| --- | --- |
| 设备 | `PPU-ZW810E` |
| 设备数量 | 16 |
| 单卡显存 | 95.6 GiB |
| SM 数量 | 64 |
| PyTorch | `2.10.0` |
| FlagGems vendor | `thead` |
| 实际后端目录 | `src/flag_gems/runtime/backend/_thead/` |

PPU 当前映射到 T-Head (`_thead`) 后端，仓库中不存在独立的 `_ppu` 目录。

### 当前分支改动

- 新增 `src/flag_gems/ops/_sort_utils.py`：
  - `normalize_sort_dim`：按 ATen 规则处理标量 rank、`dim` 范围和负维度归一化。
  - `sort_singleton_kernel`：在 `n == 1` 时复制 values 并初始化全零 indices，避免输出复用输入 storage。
  - `validate_sort_extent`：统一拒绝 `n >= 2**31`、`rows >= 2**31` 或总元素数 `>= 2**31` 的逻辑超大输入，覆盖扁平 32 位 lane、grid 和中间 index 溢出风险。
  - `packed_merge_buffers`：int64 packed key 按 merge pass 奇偶性复用最终 indices buffer，减少一个完整 key buffer。
  - `SortTuning`：集中配置 dense 阈值、block、warps、maxnreg、Radix32、long-wide 和行排序策略，便于各后端独立调优。
- 修改 `_thead`、Hopper、Metax、Mthreads、Hygon 的 `sort.py`：
  - 统一使用共享 `normalize_sort_dim`，非法 `dim` 抛出 `IndexError`；显式处理 0-D 和 zero-sized Tensor。
  - 统一使用共享 `sort_singleton_kernel`，`n == 1` 时复制 values、初始化 indices，修复 Metax 的输入输出 alias。
  - 移除 `NAN_LAST`、`nan_last = not stable and n <= 32` 及短行 NaN 归一化。
  - Row sort、Packed Merge、Radix16/Radix32 全部使用 IEEE-754 raw-bit key。
  - 计算 `rows` 后统一调用 `validate_sort_extent`，在进入 kernel 前拒绝超出 32 位索引契约的输入。
  - Packed Merge 统一接入 `packed_merge_buffers`；PPU、Hopper、Metax、Mthreads、Hygon 均复用 int64 index buffer。
  - 调度参数统一接入 `SortTuning`；默认值保持原有后端行为，PPU 使用独立参数。
  - Hygon 的 Radix32 block/bins/warps/启用阈值、long-wide initial run/merge tile/warps、行排序 warps 和 singleton warps 全部改为配置驱动，不再硬编码。
  - Hygon Packed Merge 将 `merge_tile` 限制为不超过两个 input run 的总长度，避免 tile 跨越 run pair 时错误混排。
  - Hygon 行排序按 block 大小和行数选择独立 warp 配置；最终参数见下节。
  - 修正 Hopper、Metax、Mthreads 的 Radix/float64 路径中遗留的两参数 `_sort_key` 调用错误。
- PPU (`_thead`) 调优参数：
  - `row_warps_many_narrow=1`、`row_warps_few_narrow=8`。
  - `row_warps_many_wide=2`、`row_warps_few_wide=16`。
  - `row_warp_threshold=256`。
- 修改 `src/flag_gems/ops/argsort.py`：
  - 移除 `_argsort_pack_key` 和 `_radix_order_key` 中的 NaN -> `value_mask` 归一化。
  - 新增共享 `_argsort_order_key`，packed key、radix key 和浮点比较路径使用同一套可逆位序编码。
- 修改 `tests/test_sort.py`：
  - `test_sort_stable` 现在实际调用 `flag_gems.sort_stable`。
  - 新增 0-D、empty、非法 `dim` 和 singleton alias 回归测试。
  - 新增覆盖 `n=32/33/2048/2049/8192`、FP16/FP32、升序/降序的 NaN 路径一致性测试。
  - 新增零-stride 逻辑超大 Tensor 拒绝、int64 packed buffer 复用和 signed zero 位模式保留测试。
  - 新增 Hygon Radix32 NaN payload/signed-zero 位模式回归，以及 long-wide int64 key/indices/buffer 复用回归。
- 修改 `tests/test_argsort.py`：
  - 浮点 extrema 参考改为可逆 IEEE-754 位序，与 packed/radix key 契约一致。
  - 新增 `n=64/2049/8192`、FP16/FP32、升序/降序的 NaN payload 可逆性测试。

### 已完成项

- [x] **R01 - 代码（全后端）**：0-D、empty、非法 `dim` 统一由公共 helper 处理；PPU、Hygon 已实测，Hopper、Metax、Mthreads 待实机回归。
- [x] **R02 - 代码（全局）**：sort 与 argsort 统一使用可逆 IEEE-754 raw-bit key；PPU、Hygon 已实测，Hopper、Metax、Mthreads 待实机回归。
- [x] **R03 - 代码（全后端）**：所有排序路径统一使用 raw-bit NaN key，不再按 row length 或后端分叉；PPU、Hygon 已实测。
- [x] **R04 - 代码（全后端）**：入口统一校验 row length、row count 和总元素数，超过 32 位索引契约时显式抛出 `NotImplementedError`；PPU、Hygon 已完成零-stride 逻辑超大 Tensor 测试。
- [x] **R05 - 代码（全后端）**：`n == 1` 不再返回输入 Tensor；values 独立分配，indices 初始化为 0；PPU、Hygon 已实测，Metax、Hopper、Mthreads 待实机回归。
- [x] **R06 - 全局测试**：stable 测试已改为调用真实 `stable=True` 路径。
- [x] **R07 - 代码（全后端）**：Packed Merge 按 pass 奇偶性复用 int64 index buffer；PPU、Hygon 实测大 shape 正确，峰值 allocated 约 `1.5 GiB`，比双 key buffer 布局降低约 `512 MiB`。
- [x] **R09 - PPU / Hygon 调优**：调度参数已配置化；PPU、Hygon 独立参数已完成代表性 benchmark，其余后端保留原默认值并待调优。
- [x] **R10 - PPU / Hygon 性能数据**：benchmark 套件支持的 FP16/FP32/BF16/int16/int32、`sort`/`sort_stable` 主要 shape 全部通过；非连续输入和峰值显存数据也已补齐。Metax、Mthreads 仍待对应硬件补测。

### PPU 验证结果

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src pytest -q tests/test_sort.py \
  -k 'scalar or empty or invalid_dim or singleton'
# 22 passed
```

```bash
# 代表性 stable=True 用例，覆盖 dim=0/-1、升序/降序
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src pytest -q \
  'tests/test_sort.py::test_sort_stable[0-dtype0-True-256-4]' \
  'tests/test_sort.py::test_sort_stable[-1-dtype0-True-256-4]' \
  'tests/test_sort.py::test_sort_stable[0-dtype0-False-2048-4]' \
  'tests/test_sort.py::test_sort_stable[-1-dtype0-False-2048-4]'
# 4 passed
```

```bash
# 代表性非 stable 入口回归
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src pytest -q \
  'tests/test_sort.py::test_sort[0-dtype0-True-256-4]' \
  'tests/test_sort.py::test_sort[-1-dtype0-False-2048-4]'
# 2 passed
```

```bash
# R03 NaN 路径一致性：short row / packed merge / radix、FP16/FP32、升序/降序
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src pytest -q tests/test_sort.py \
  -k 'nan_ordering'
# 32 passed
```

```bash
# R02 argsort extrema / tiny rows / strided：覆盖 packed、merge、radix 与非连续输入
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src pytest -q tests/test_argsort.py \
  -k 'extrema or tiny_rows or strided_3d'
# 42 passed
```

```bash
# R02 NaN sign/payload 在 tile、merge 路径中的可逆性
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src pytest -q tests/test_argsort.py \
  -k 'nan_payload_is_reversible'
# 12 passed
```

```bash
# R04/R07/signed-zero 回归：行长度/行数/总元素数边界、int64 buffer 复用、零符号位保留
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src pytest -q tests/test_sort.py \
  -k 'oversized or packed_merge_reuses or signed_zero'
# 8 passed
```

### PPU 性能结果

命令：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src \
pytest -q benchmark/test_sort.py::test_perf_sort \
  -s --dtypes float32 --warmup 10 --iter 50
```

FP32 `sort`：

| Shape | Torch ms | Gems ms | Speedup |
| --- | ---: | ---: | ---: |
| 64x64 | 0.017880 | 0.003720 | 4.806 |
| 256x256 | 0.041760 | 0.008400 | 4.971 |
| 1024x1024 | 0.077080 | 0.048960 | 1.574 |
| 4096x4096 | 1.102360 | 0.974300 | 1.131 |
| 1024x65536 | 8.208280 | 6.084320 | 1.349 |
| 1024x1 | 0.006880 | 0.001840 | 3.739 |
| 1024x512 | 0.067640 | 0.022400 | 3.020 |
| 16x131072 | 0.356360 | 0.281360 | 1.267 |
| 8x262144 | 0.358560 | 0.309120 | 1.160 |

FP32 `sort_stable`：

| Shape | Torch ms | Gems ms | Speedup |
| --- | ---: | ---: | ---: |
| 64x64 | 0.017640 | 0.003720 | 4.742 |
| 256x256 | 0.041760 | 0.008400 | 4.971 |
| 1024x1024 | 0.077080 | 0.048880 | 1.577 |
| 4096x4096 | 1.103400 | 0.973840 | 1.133 |
| 1024x65536 | 8.202400 | 6.076180 | 1.350 |
| 1024x1 | 0.006920 | 0.001840 | 3.761 |
| 1024x512 | 0.067400 | 0.022240 | 3.031 |
| 16x131072 | 0.356360 | 0.281200 | 1.267 |
| 8x262144 | 0.358360 | 0.309100 | 1.159 |

- PPU 调优后代表性结果：`(1024, 2048)` FP32 约 `0.179 ms -> 0.131 ms`，`(16, 2048)` FP32 约 `0.0216 ms -> 0.0181 ms`，`(16, 2048)` FP16 约 `0.0460 ms -> 0.0148 ms`。
- benchmark 套件支持的其他 dtype 也已完成全部 9 个 shape：FP16 speedup `1.218x-5.108x`，BF16 `1.208x-5.089x`，int16 `1.255x-5.099x`，int32 `1.136x-5.235x`（合并 `sort`/`sort_stable` 范围）。共 90 组 dtype/shape/入口组合全部 `SUCCESS`。
- 非连续输入 `(1024, 32768)`、stride `(65536, 2)`、FP32：`sort` 为 `3.1976 ms` 对 Torch `4.3469 ms`（`1.359x`），`sort_stable` 为 `3.1974 ms` 对 Torch `4.3534 ms`（`1.362x`）。
- `(1024, 65536)` FP32 Packed Merge 峰值 allocated 约 `1.5 GiB`；输出正确且 index 在有效范围内。
- `benchmark/test_sort.py` 当前支持 FP16/FP32/BF16/int16/int32，不包含 FP64；在其他硬件复测时建议先用 `--dtypes float32`，再逐步补齐其余 dtype。

### Hygon 验证环境

| 项目 | 内容 |
| --- | --- |
| 设备 | Hygon HCU `BW`，8 卡，`gfx936` |
| 单卡显存 | 65,520 MiB |
| Python | `3.10.12` |
| PyTorch | `2.4.1+das.opt1.dtk25041` |
| HIP | `6.3.25211` |
| Triton | FlagTree `3.6.0`，需要带 `triton.experimental.tle` 的 runtime |
| FlagGems vendor | `hygon` |
| 实际后端目录 | `src/flag_gems/runtime/backend/_hygon/` |

- 设备隔离使用 `HIP_VISIBLE_DEVICES=1`；该环境不能依赖 `CUDA_VISIBLE_DEVICES` 隔离 Hygon HCU。
- `PYTHONPATH` 必须首先包含仓库的 `$PWD/src`，再追加带 TLE 的 FlagTree runtime；本次实测的 runtime 为 `/dev/shm/hygon-bf16-f2613ff32/runtime-14989e584/python`。测试前确认 `flag_gems.vendor_name == "hygon"`，且 `flag_gems.sort` / `flag_gems.argsort` 分别解析到 `_hygon/ops/sort.py` 和 `_hygon/ops/argsort.py`。
- 默认 Triton `3.6.0` 缺少 `triton.experimental.tle` 时，`_hygon.ops` 导入会失败并静默回退通用实现，因此这类 benchmark 不能代表 Hygon 特化 kernel。
- 当前 PyTorch 缺少 `torch.float8_e8m0fnu`，测试环境用本地 `sitecustomize` 临时映射到 `torch.float8_e4m3fn` 仅用于允许导入；这不是本 PR 的算子语义修改。

### Hygon 正确性回归

```bash
export HIP_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD/src:/tmp:<flagtree-tle-runtime>/python"
python -m pytest -q tests/test_sort.py \
  -k 'scalar or empty or invalid_dim or singleton or nan_ordering or oversized or packed_merge_reuses or signed_zero or hygon_radix32 or hygon_long_wide'
# 74 passed, 640 deselected

python -m pytest -q tests/test_argsort.py \
  -k 'tiny_rows or extrema or nan_payload or scalar_empty or invalid_dim or strided_3d or large_tiled'
# 84 passed, 60 deselected
```

- 新增 `test_hygon_radix32_preserves_nan_and_signed_zero`：`(2, 128K)` FP32，覆盖跨 Radix tile 边界的多种 NaN sign/payload 和 `+0/-0`，升序/降序、`sort`/`sort_stable` 全部逐 bit 对齐 ATen。
- 新增 `test_hygon_long_wide_int64_key_path`：`(17, 65536)` FP32/INT32，覆盖 int64 packed key、重复值 tie-breaking、`sort`/`sort_stable` 和升序/降序；同时验证 int64 index buffer ping-pong 复用。
- 额外扫描 `(4, 131072)`、`(8, 262144)` 的 Radix32 NaN payload/signed-zero 升/降序共 4 组，均逐 bit 对齐 ATen。
- FP16/BF16/INT16 的 `65536/131072` 长行补充回归 `12 passed`。
- 非连续 `(1024, 32768)`、stride `(65536, 2)`、FP32 与 ATen 一致：`sort` `14.1314 ms -> 5.2692 ms`（`2.682x`），`sort_stable` `14.1073 ms -> 5.2580 ms`（`2.683x`）。

### Hygon Benchmark

```bash
HIP_VISIBLE_DEVICES=1 PYTHONPATH="$PWD/src:/tmp:<flagtree-tle-runtime>/python" \
python -m pytest benchmark/test_sort.py -s
# 2 passed；5 dtype x 9 shape x sort/sort_stable，共 90 组 SUCCESS

# FP32 单独复跑，减少同节点其他任务造成的高 shape 噪声
HIP_VISIBLE_DEVICES=1 PYTHONPATH="$PWD/src:/tmp:<flagtree-tle-runtime>/python" \
python -m pytest benchmark/test_sort.py -s --dtypes float32
```

Hygon FP32 `sort`：

| Shape | Torch ms | Gems ms | Speedup |
| --- | ---: | ---: | ---: |
| 64x64 | 0.047360 | 0.033440 | 1.416 |
| 256x256 | 0.122560 | 0.030240 | 4.053 |
| 1024x1024 | 0.291200 | 0.072640 | 4.009 |
| 4096x4096 | 6.185757 | 1.603519 | 3.858 |
| 1024x65536 | 26.269426 | 10.546394 | 2.491 |
| 1024x1 | 0.017440 | 0.011120 | 1.568 |
| 1024x512 | 0.262400 | 0.038080 | 6.891 |
| 16x131072 | 0.584560 | 0.651840 | 0.897 |
| 8x262144 | 0.582239 | 0.681680 | 0.854 |

Hygon FP32 `sort_stable`：

| Shape | Torch ms | Gems ms | Speedup |
| --- | ---: | ---: | ---: |
| 64x64 | 0.040640 | 0.043839 | 0.927 |
| 256x256 | 0.122080 | 0.041440 | 2.946 |
| 1024x1024 | 0.289440 | 0.072640 | 3.985 |
| 4096x4096 | 6.096637 | 1.609759 | 3.787 |
| 1024x65536 | 26.224949 | 10.550075 | 2.486 |
| 1024x1 | 0.016960 | 0.030560 | 0.555 |
| 1024x512 | 0.267840 | 0.040320 | 6.643 |
| 16x131072 | 0.591040 | 0.667920 | 0.885 |
| 8x262144 | 0.590160 | 0.687519 | 0.858 |

其他受支持 dtype 的 9 个 shape 均全部 `SUCCESS`，speedup 范围（合并 `sort`/`sort_stable`）：

| dtype | Speedup 范围 |
| --- | ---: |
| FP16 | `0.519x-4.455x` |
| BF16 | `0.538x-4.792x` |
| INT16 | `1.000x-6.190x` |
| INT32 | `0.621x-6.594x` |

### Hygon 峰值显存

测试方法：每轮 `empty_cache + reset_peak_memory_stats` 后分配输入并调用 `flag_gems.sort_stable`，同步后读取 `max_memory_allocated/max_memory_reserved`。

| Shape (FP32) | 输入 allocated | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: |
| 1024x65536 | 0.250 GiB | 1.500 GiB | 1.500 GiB |
| 4096x4096 | 0.062 GiB | 0.375 GiB | 0.375 GiB |
| 16x131072 | 0.008 GiB | 0.066 GiB | 0.074 GiB |
| 8x262144 | 0.008 GiB | 0.066 GiB | 0.074 GiB |

`1024x65536` FP32 使用 int64 packed key；复用最终 indices buffer 后只额外保留一个 int64 scratch key buffer。相比两个完整 scratch key buffer，峰值减少约 `512 MiB`，最终 merge pass 未发生读写别名错误。

### Hygon 最终调优参数

```python
HYGON_SORT_TUNING = SortTuning(
    radix32_warps=2,
    long_wide_block=1024,
    long_wide_warps=4,
    long_wide_merge_block=2048,
    row_warps_64=4,
    row_warps_256=2,
    row_warps_512=2,
    row_warps_1024=4,
)
```

- Radix32 保持 `block=512`、`prefix_bins=16`、`128K <= n < 2**31`、`rows <= 16`，仅将 warps 从通用默认值调整为 `2`。
- Radix32 参数扫描中，`block=512/warps=2` 在 `(16, 131072)` 和 `(8, 262144)` 上优于其他 block/warp 组合；尝试将阈值放宽到 `256K` 让后者走 merge 后更慢，已回退。
- long-wide 从原 `block=2048/warps=8` 调整为 `block=1024/warps=4/merge_block=2048`；`(1024, 65536)` 约从 `10.84 ms` 降至 `10.55 ms`。
- 行排序按 `block` 选择 warps；实测最佳为 64 档 4、256/512 档 2、1024 档 4。singleton kernel 使用 4 warps。

### Hygon 剩余问题

- R08 的跨后端共享 kernel 重构未纳入本分支。
- Hopper、Metax、Mthreads 仍需各自实机补 R01/R02/R03/R04/R05/R07 回归和独立 benchmark。
- Radix32 在 FP32/INT32 的 `16x131072`、`8x262144` 仍约为 PyTorch 的 `0.85x-1.0x`；未达到稳定加速，但正确性通过。
- 部分 singleton/小 shape（如 `1024x1`、`64x64`）受 launch 开销影响低于 `1x`。
- `benchmark/test_sort.py` 的受支持 dtype 不包含 FP64。

```bash
# 相关 Python 文件静态编译检查
python -m py_compile \
  src/flag_gems/ops/_sort_utils.py \
  src/flag_gems/ops/argsort.py \
  src/flag_gems/runtime/backend/_nvidia/hopper/ops/sort.py \
  src/flag_gems/runtime/backend/_metax/ops/sort.py \
  src/flag_gems/runtime/backend/_mthreads/ops/sort.py \
  src/flag_gems/runtime/backend/_hygon/ops/sort.py \
  src/flag_gems/runtime/backend/_thead/ops/sort.py \
  tests/test_sort.py
# passed
```

```bash
python -m pre_commit run --all-files --show-diff-on-failure
# check-yaml / end-of-file / trailing-whitespace / flake8 / clang-format /
# isort / black / black-jupyter / export / punctuation / no-torch-fallback 全部通过
# passed
```

### 其他硬件接手步骤

1. **R01/R05 实机回归**：在 Hopper、Metax、Mthreads 上运行 0-D、zero-sized、非法 `dim` 和 `n == 1` alias 用例，确认共享 helper 与 singleton kernel 的编译和结果。
2. **R02/R03 实机回归**：在 Hopper、Metax、Mthreads 上运行 `nan_ordering` 和 argsort extrema 用例，重点覆盖短行、Packed Merge、Radix32 和 Mthreads FP32 merge 路径。
3. **R06 测试**：测试改动已经通用；各硬件需要运行 `test_sort_stable`，确认真实 `stable=True` 路径。
4. **R04/R07 实机回归**：在 Hopper、Metax、Mthreads 上运行 oversized、packed buffer 复用和 signed-zero 用例；在大 shape 上确认 int64 key buffer 复用后的结果与峰值显存。
5. **R09 后端调优**：为 Hopper、Metax、Mthreads 分别建立 `SortTuning` 配置，补充 FP16/FP32、dense/sparse、long-row 的代表性 benchmark，不要直接沿用 PPU 或 Hygon 参数。
6. **R10 性能数据**：Metax、Mthreads 记录环境、命令、latency、speedup 和结论，至少覆盖主要 shape、dtype、`stable` 开关及非连续输入。
7. **静态编译**：至少运行上节的 `py_compile` 命令；实机环境再执行 `pre-commit` 和对应后端 pytest。
8. **回归命令**：统一下列命令前缀，并将 `CUDA_VISIBLE_DEVICES` 换为对应平台设备隔离变量。

```bash
PYTHONPATH=$PWD/src pytest -q tests/test_sort.py \
  -k 'scalar or empty or invalid_dim or singleton or nan_ordering or oversized or packed_merge_reuses or signed_zero or hygon_radix32 or hygon_long_wide'
PYTHONPATH=$PWD/src pytest -q tests/test_argsort.py \
  -k 'extrema or tiny_rows or strided_3d or nan_payload or scalar_empty or invalid_dim or large_tiled'
```

### 本次未完成

- R01/R02/R03/R04/R05/R07 的共享代码已完成，PPU 和 Hygon 已实机验证；Hopper、Metax、Mthreads 仍待实机编译与回归。
- R09/R10 已完成 PPU 和 Hygon 的独立参数、正确性与性能数据；Hopper、Metax、Mthreads 仍待补测。
- R08 是五个后端的通用 kernel 大重构，涉及所有算法路径和硬件特化，未纳入本分支的低风险修复范围。
- Hygon Radix32 在 FP32/INT32 的 `16x131072`、`8x262144` 仍约为 PyTorch 的 `0.85x-1.0x`，singleton/部分小 shape 也低于 `1x`。

## 问题清单

| ID | 优先级 | 范围 | 问题 | 状态 |
| --- | --- | --- | --- | --- |
| R01 | 高 | Hygon / 所有后端 | 输入边界检查不完整 | [x] 全后端代码；PPU、Hygon 实测 |
| R02 | 高 | Hygon / argsort 复用路径 | sort 与 argsort 的 NaN key 编码不一致 | [x] 全局代码；PPU、Hygon 实测 |
| R03 | 高 | Hygon / 所有排序路径 | 不同路径的 NaN 排序行为不一致 | [x] 全后端代码；PPU、Hygon 实测 |
| R04 | 高 | Hygon / 大 Tensor | `int32` 中间量存在溢出和越界风险 | [x] 全后端代码；PPU、Hygon 实测 |
| R05 | 高 | Metax / PPU | `n == 1` 时输出与输入共享 storage | [x] 全后端代码；PPU、Hygon 实测 |
| R06 | 高 | 测试 | stable 测试未覆盖 `stable=True` 实现路径 | [x] 已修复 |
| R07 | 中 | Hopper | Packed Merge 临时 key buffer 显存占用较大 | [x] 全后端代码；PPU、Hygon 实测 |
| R08 | 中 | 所有后端 | 五份 sort 实现大量重复 | [ ] |
| R09 | 中 | 所有后端 | 硬件参数疑似未分别调优 | [x] 已配置化；PPU、Hygon 已调优，其余后端待调 |
| R10 | 中 | Metax / PPU / Mthreads / Hygon | 缺少国产后端独立性能数据 | [x] PPU、Hygon 已补；Metax、Mthreads 待补 |

## 详细说明

### R01：输入边界检查不完整

- **来源**：[discussion_r4738895762](https://github.com/flagos-ai/FlagGems/pull/8070#discussion_r4738895762)
- **位置**：`src/flag_gems/runtime/backend/_hygon/ops/sort.py:695`
- **当前行为**：入口直接执行 `dim %= rank` 和 `rows = inp.numel() // n`，没有统一处理特殊输入。
- **风险**：
  - 0-D Tensor 会触发 `dim %= 0`。
  - shape 为 `(4, 0)` 的输入会触发除零。
  - 对二维 Tensor 传入 `dim=2` 或 `dim=-3` 时会被取模转换为合法维度，而不是按 PyTorch 语义抛出 `IndexError`。
- **修复建议**：抽取所有后端共用的输入校验，覆盖 rank、`dim` 范围和空 Tensor 语义，并保持与 PyTorch/ATen 一致。
- **验收项**：
  - 0-D Tensor 行为与 ATen 一致。
  - zero-sized Tensor 不触发除零。
  - 非法正负 `dim` 抛出 `IndexError`。
  - 校验逻辑由所有相关后端共用。
- **当前状态**：五个后端均已接入 `src/flag_gems/ops/_sort_utils.py::normalize_sort_dim`；PPU、Hygon 已完成实机测试。
- **剩余工作**：Hopper、Metax、Mthreads 在对应硬件运行 0-D、zero-sized 和非法 `dim` 回归。

### R02：sort 与 argsort 的 NaN key 编码不一致

- **来源**：[discussion_r4738908140](https://github.com/flagos-ai/FlagGems/pull/8070#discussion_r4738908140)
- **位置**：`src/flag_gems/runtime/backend/_hygon/ops/sort.py:1`
- **当前行为**：
  - Hygon 的 long-wide 路径复用公共 `_argsort_tiles`。
  - `_argsort_pack_key` 将所有 NaN 统一映射为 `value_mask`。
  - `sort_merge_kernel` 的 FINAL 分支假设 packed key 除 signed zero 外均可逆，并直接恢复原始 value。
- **风险**：不同 payload 或不同 sign 的 NaN 在打包阶段已经丢失原始 bit pattern；FINAL 阶段只对 signed zero 做输入回读，无法恢复 NaN 的原始位信息。
- **修复建议**：
  - 为 sort 和 argsort 定义统一的 key encoding 契约。
  - 若需要规范化 NaN，则在 FINAL 阶段像处理 signed zero 一样，根据原始 index 对 NaN 执行 masked gather。
  - 或者使用与最终解码严格对应的可逆编码。
- **验收项**：覆盖不同 sign、payload 的 NaN，验证输出 values 和 indices 与 ATen 一致。
- **当前状态**：采用可逆编码。公共 `_argsort_pack_key`、`_radix_order_key` 和 `_argsort_order_key` 均保留 raw IEEE-754 bits；PPU 的 argsort extrema/merge/radix 回归通过，Hygon Radix32 与 long-wide int64 key 回归逐 bit 通过。
- **剩余工作**：Hopper、Metax、Mthreads 实机验证，重点为 Mthreads FP32 merge 路径。

### R03：不同排序路径的 NaN 行为不一致

- **来源**：[discussion_r4738925581](https://github.com/flagos-ai/FlagGems/pull/8070#discussion_r4738925581)
- **位置**：`src/flag_gems/runtime/backend/_hygon/ops/sort.py:765`
- **当前行为**：
  - Short Unstable Sort 在 `N <= 32` 时统一映射 NaN。
  - Packed Merge 和 Radix16 路径按原始浮点 bit pattern 编码。
  - Hygon Radix32 及部分复用 argsort 的路径又统一映射 NaN。
- **风险**：相同输入可能因为 shape、`stable`、算法路径或硬件后端不同，产生不同的 NaN 排序位置和 tie-breaking 行为。
- **修复建议**：统一所有排序路径的 NaN 比较、编码和 tie-breaking 规则，并明确 unstable sort 中被允许的差异。
- **验收项**：同一组含 NaN 输入在全部 dispatch 路径和后端组合下行为一致。
- **当前状态**：五个后端的 row sort、packed merge、radix16/radix32 以及复用 argsort 的路径均统一使用 IEEE-754 raw-bit key；PPU 已通过跨路径回归，Hygon Radix32/long-wide NaN 路径逐 bit 通过。
- **剩余工作**：Hopper、Metax、Mthreads 在对应硬件运行 `nan_ordering` 回归。

### R04：int32 中间量的溢出和越界风险

- **来源**：[discussion_r4738992796](https://github.com/flagos-ai/FlagGems/pull/8070#discussion_r4738992796)
- **位置**：`src/flag_gems/runtime/backend/_hygon/ops/sort.py:325`
- **当前行为**：Packed Merge 和 Radix Sort 的中间 index 多处使用 `int32`，部分 grid/tile offset 和 prefix sum 也可能依赖 32 位整数，但入口没有限制最大 row length 和元素数量。
- **风险**：超大数据可能因整数溢出产生错误索引或越界访存。
- **修复建议**：
  - 采用与公共 `_argsort_merge_entry` 一致的 `n >= 2**31` 保护。
  - 检查 `rows * num_tiles`、`tile * BLOCK`、`NUMEL` 和 Radix scratch offset 的整数位宽。
  - 不支持的超大 Tensor 应明确报错或进入安全 fallback。
- **验收项**：增加接近 32 位边界的参数化检查；所有不支持的输入均被显式拒绝或安全处理。
- **当前状态**：`validate_sort_extent` 已接入五个后端，统一拒绝 `n >= 2**31`、`rows >= 2**31` 和 `rows * n >= 2**31`。其中总元素数保护覆盖 `sort_gather_kernel`、float64 key kernel、copy kernel 等使用扁平 `NUMEL` 的路径；PPU、Hygon 已用零-stride 逻辑 Tensor 验证三种边界均在启动 kernel 前稳定报错。
- **剩余工作**：Hopper、Metax、Mthreads 实机运行 oversized 用例，并检查各自特化路径是否还有未被共享入口覆盖的额外 scratch offset。

### R05：Metax/PPU 的 `n == 1` alias 语义风险

- **来源**：[discussion_r4739002721](https://github.com/flagos-ai/FlagGems/pull/8070#discussion_r4739002721)
- **位置**：`src/flag_gems/runtime/backend/_metax/ops/sort.py:485`
- **当前行为**：`n == 1` 时直接返回 `inp` 作为排序后的 values，输出与输入共享 storage。
- **风险**：对于非 in-place `sort`，用户修改输出 values 时可能意外修改原始输入，不符合预期的 alias 语义。
- **修复建议**：确认 Metax 和 PPU 的接口语义；必要时参考 Hygon 的 singleton kernel，在复制 value 的同时初始化 index 为 0。
- **验收项**：`n == 1` 时 `values.data_ptr()` 与输入不同；修改输出不影响输入；indices 全为 0。
- **当前状态**：五个后端已统一使用共享 `sort_singleton_kernel`；Metax 不再返回输入 Tensor，PPU、Hygon 已完成 `data_ptr`、非连续 singleton 与全零 index 测试。
- **剩余工作**：Metax、Hopper、Mthreads 在对应硬件确认 values 不共享输入 storage。

### R06：stable 测试未覆盖 stable 实现路径

- **来源**：[issuecomment-7277969494](https://github.com/flagos-ai/FlagGems/pull/8070#issuecomment-7277969494)
- **位置**：`tests/test_sort.py::test_sort_stable`
- **当前行为**：reference 使用 `torch.sort(stable=True)`，但 FlagGems 侧实际调用 `flag_gems.sort`，在本 PR 中会进一步调用 `sort_stable(stable=False)`。
- **风险**：测试名称与实际被测实现不符，没有覆盖真正的 stable 路径。
- **修复建议**：测试直接调用 `flag_gems.sort_stable(..., stable=True)` 或对应的 stable 接口，同时保留 `torch.sort(stable=True)` 作为 reference。
- **验收项**：测试能够因 stable tie-breaking 实现错误而失败，而不是只验证 `stable=False` 路径。
- **状态**：已修复；`test_sort_stable` 现在调用 `flag_gems.sort_stable`，PPU、Hygon 已实机回归，其余后端待补测。

### R07：Hopper Packed Merge 的显存开销

- **来源**：[discussion_r4738957666](https://github.com/flagos-ai/FlagGems/pull/8070#discussion_r4738957666)
- **位置**：`src/flag_gems/runtime/backend/_nvidia/hopper/ops/sort.py:566`
- **当前行为**：Packed Merge 路径需要额外分配两个完整的 key buffer。
- **风险**：大 shape 和 64-bit packed key 场景显存开销较大。例如 `(1024, 65536)` FP32 输入仅两个 key buffer 就需要约 1 GiB 额外显存。
- **修复建议**：参考 Hygon 根据 merge pass 奇偶性复用最终 `int64` index buffer 作为中间 ping-pong key buffer，并保证 FINAL Merge 不从正在写入的 index buffer 读取中间结果。
- **验收项**：大 shape 峰值显存明显下降，数值结果不变。
- **当前状态**：公共 `packed_merge_buffers` 已按 merge pass 奇偶性在 scratch buffer 与 `int64 indices` 之间 ping-pong，并接入 PPU、Hopper、Metax、Mthreads、Hygon。PPU、Hygon `(1024, 65536)` FP32 实测峰值 allocated 约 `1.5 GiB`，较两个完整 key buffer 的布局减少约 `512 MiB`；输出正确，index 范围与最终 pass 读写别名校验通过。
- **剩余工作**：Hopper、Metax、Mthreads 在对应硬件测量峰值显存，并确认最终 pass 不发生读写别名冲突。

### R08：五个后端的 sort 实现大量重复

- **来源**：[issuecomment-7277890366](https://github.com/flagos-ai/FlagGems/pull/8070#issuecomment-7277890366)
- **当前行为**：
  - Hopper、Metax、PPU 的代码除日志名称和 singleton 特殊处理外基本一致。
  - Mthreads 和 Hygon 也存在大量重复的 Packed Key、Row Sort、Merge Sort 和 Radix Sort kernel。
- **风险**：修复需要重复修改多份代码，容易产生语义漂移和后端行为不一致。
- **修复建议**：将通用排序算法和 kernel 抽取到公共算子模块，通过 `constexpr`、后端配置和 dispatch 处理硬件差异。BLOCK_SIZE、`num_warps`、`maxnreg`、Radix pass 数量和算法阈值应保留为后端策略。
- **验收项**：公共算法只有一份实现；后端只维护配置、阈值和必要的特化路径。

### R09：硬件参数疑似未分别调优

- **来源**：[issuecomment-7278122981](https://github.com/flagos-ai/FlagGems/pull/8070#issuecomment-7278122981)
- **当前行为**：多个后端直接复用相同的 dense grid 判断和 kernel 配置：
  - `dense = rows * triton.cdiv(n, block) >= 8 * sm_count`
  - `block = 1024 if dense else 512`
  - `maxnreg = 64`
- **风险**：一套参数可能只针对 Hopper 调优，无法代表其他硬件的性能特征。
- **修复建议**：针对各后端独立 benchmark，确认或调整阈值、block size、`num_warps` 和 `maxnreg`。
- **验收项**：文档记录各后端参数来源和 benchmark 结果；参数可通过后端策略覆盖。
- **当前状态**：五个后端均已改为通过 `SortTuning` 控制 dense 阈值、sparse/dense block、merge block、warps、maxnreg、Radix32、long-wide 和行排序策略；默认值保持原行为。PPU 已使用独立配置完成 FP16/FP32 代表性调优，`(1024, 2048)` FP32 约从 `0.179 ms` 降至 `0.131 ms`，`(16, 2048)` FP16 约从 `0.0460 ms` 降至 `0.0148 ms`。Hygon 已独立调优 Radix32、long-wide、行排序和 singleton，参数与依据见“Hygon 最终调优参数”。
- **剩余工作**：Hopper、Metax、Mthreads 分别建立独立 `SortTuning` 并补 benchmark；不要直接沿用 PPU 或 Hygon 参数。

### R10：缺少国产后端独立性能数据

- **来源**：[issuecomment-7278006310](https://github.com/flagos-ai/FlagGems/pull/8070#issuecomment-7278006310)
- **缺失范围**：Metax、PPU、Mthreads、Hygon。
- **当前行为**：PR 中的完整性能数据主要来自 H800。
- **修复建议**：补充四个国产后端的正确性和性能数据，至少覆盖主要 shape、dtype、`stable` 开关和非连续输入场景。
- **验收项**：每个后端都有可复现的 benchmark 命令、环境信息、latency、speedup 和是否满足性能门槛的结论。
- **当前状态**：PPU、Hygon 已补充环境信息、可复现命令、全部受支持 dtype、`sort_stable`、非连续输入和峰值显存；详见“PPU 性能结果”和“Hygon Benchmark”。
- **剩余工作**：Metax、Mthreads 仍待补对应硬件数据。benchmark 套件本身不包含 FP64。

## 建议修复顺序

1. **统一接口和数值语义**：R01、R02、R03、R04、R05。
2. **补齐能够暴露问题的测试**：R06，同时为输入边界、NaN、signed zero、singleton 和大 Tensor 边界增加用例。
3. **降低显存并抽取公共实现**：R07、R08。
4. **完成各后端调优和性能验证**：R09、R10。

## 回归验证清单

- [x] PPU、Hygon：`sort` 和 `sort_stable` 的 0-D、zero-sized、非法 `dim` 行为与 ATen 一致。
- [ ] Hopper、Metax、Mthreads：完成上述输入边界回归。
- [x] PPU、Hygon：不同 NaN sign/payload 在 stable 和非 stable 路径下行为一致且符合预期。
- [ ] Hopper、Metax、Mthreads：完成 NaN 路径一致性回归。
- [x] PPU、Hygon：signed zero 的原始 bit pattern 和排序结果得到保留。
- [x] PPU、Hygon：`n == 1` 不产生非预期的输入输出 alias。
- [ ] Metax、Hopper、Mthreads：完成 singleton alias 回归。
- [x] stable 测试确实覆盖 `stable=True`。
- [x] 五个后端：行长度、行数和总元素数的 32 位边界均有显式保护。
- [x] PPU、Hygon：Packed Merge 峰值显存满足大 shape 场景要求。
- [x] PPU、Hygon：补齐正确性和性能结果；Hopper、Metax、Mthreads 待补。
- [x] PPU、Hygon：相关 pytest 和静态 CI 检查通过。
