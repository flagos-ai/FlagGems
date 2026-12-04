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

## 本次修复进展（全后端代码，PPU / Hygon / Mthreads / Metax 实测）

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
- 新增 `src/flag_gems/ops/_sort_impl.py`：
  - 将 key 编码、packed key、双调行排序、packed merge、merge-path gather、Float64/F32 key 以及 Radix16/Radix32 kernel 抽为公共实现。
  - 统一提供 `sort_stable_impl` 入口，负责边界校验、维度归一化、Radix 路由、行排序/merge 路由和连续化处理。
  - 通过 `SortImplOptions` 暴露后端差异开关：`KEY_MODE`、bitonic 64-bit merge、Radix16/32 策略、FP32 merge、long-wide、row-packed 和 maxnreg。
- 修改 `_thead`、Hopper、Metax、Mthreads、Hygon 的 `sort.py`：
  - 五个后端文件仅保留 `SortTuning`、`SortImplOptions` 和 `sort`/`sort_stable` 薄封装，不再复制完整排序算法与 kernel。
  - 统一使用共享 `normalize_sort_dim`，非法 `dim` 抛出 `IndexError`；显式处理 0-D 和 zero-sized Tensor。
  - 统一使用共享 `sort_singleton_kernel`，`n == 1` 时复制 values、初始化 indices，修复 Metax 的输入输出 alias。
  - 移除 `NAN_LAST`、`nan_last = not stable and n <= 32` 及短行 NaN 归一化。
  - Row sort、Packed Merge、Radix16/Radix32 全部使用 IEEE-754 raw-bit key。
  - 计算 `rows` 后统一调用 `validate_sort_extent`，在进入 kernel 前拒绝超出 32 位索引契约的输入。
  - Packed Merge 统一接入 `packed_merge_buffers`；PPU、Hopper、Metax、Mthreads、Hygon 均复用 int64 index buffer。
  - 调度参数统一接入 `SortTuning`；默认值保持原有后端行为，PPU、Hygon、Mthreads、Metax 使用独立参数。
  - Hygon 的 Radix32 block/bins/warps/启用阈值、long-wide initial run/merge tile/warps、行排序 warps 和 singleton warps 全部改为配置驱动，不再硬编码。
  - Hygon Packed Merge 将 `merge_tile` 限制为不超过两个 input run 的总长度，避免 tile 跨越 run pair 时错误混排。
  - Hygon 行排序按 block 大小和行数选择独立 warp 配置；最终参数见下节。
  - Metax 行排序按 block 大小和行数选择独立 warp 配置；dense int64 merge 的 `merge_tile` 同样钳制为不超过 `2 * run`，修复大行索引错误。
  - Metax Radix 的 block、histogram/prefix warps、scatter warps 改为由 `SortTuning` 驱动。
  - 修正 Hopper、Metax、Mthreads 的 Radix/float64 路径中遗留的两参数 `_sort_key` 调用错误。
  - 修复共享实现的 launch 参数构造：仅在 `SortImplOptions.use_maxnreg and dense_wide` 成立时传入 `maxnreg`。此前无条件传 `maxnreg=None`，Hygon FlagTree/Triton 后端会将其视为未知关键字并抛出 `KeyError`，导致 16 个 Hygon 定向回归失败。Hygon 保持 `use_maxnreg=False`，其他后端原有 maxnreg 行为不变。
- PPU (`_thead`) 调优参数：
  - `row_warps_many_narrow=1`、`row_warps_few_narrow=8`。
  - `row_warps_many_wide=2`、`row_warps_few_wide=16`。
  - `row_warp_threshold=256`。
- Mthreads 保持与 MUSA ATen 一致的 sort 语义：signed zero 按 raw-bit 次序，NaN 作为一组稳定放在升序尾部、降序头部；argsort 的可逆 raw-bit NaN 语义保持不变。
- Mthreads FP32 merge 将 sort key 编码为保序 `int32` 后复用 argsort merge，再按 indices 回读原始值，保留 NaN payload 和 signed-zero 位模式；key 临时区复用即将被 gather 覆盖的 values 输出 buffer。
- 修改 `src/flag_gems/ops/argsort.py`：
  - 移除 `_argsort_pack_key` 和 `_radix_order_key` 中的 NaN -> `value_mask` 归一化。
  - 新增共享 `_argsort_order_key`，packed key、radix key 和浮点比较路径使用同一套可逆位序编码。
- 修改 `tests/test_sort.py`：
  - `test_sort_stable` 现在实际调用 `flag_gems.sort_stable`。
  - 新增 0-D、empty、非法 `dim` 和 singleton alias 回归测试。
  - 新增覆盖 `n=32/33/2048/2049/8192`、FP16/FP32、升序/降序的 NaN 路径一致性测试。
  - 新增零-stride 逻辑超大 Tensor 拒绝、int64 packed buffer 复用和 signed zero 位模式保留测试。
  - 新增 Hygon Radix32 NaN payload/signed-zero 位模式回归，以及 long-wide int64 key/indices/buffer 复用回归。
  - 新增 Metax FP16 Radix 大行 NaN payload/signed-zero 位模式回归，以及 dense int64 merge 大行重复值/stable tie-breaking 回归。
- 修改 `tests/test_argsort.py`：
  - 浮点 extrema 参考改为可逆 IEEE-754 位序，与 packed/radix key 契约一致。
  - 新增 `n=64/2049/8192`、FP16/FP32、升序/降序的 NaN payload 可逆性测试。

### 已完成项

- [x] **R01 - 代码（全后端）**：0-D、empty、非法 `dim` 统一由公共 helper 处理；PPU、Hygon、Mthreads、Metax 已实测，Hopper 待实机回归。
- [x] **R02 - 代码（全局）**：sort 与 argsort 使用可逆 IEEE-754 raw-bit key；Mthreads sort 额外适配 MUSA ATen 的 NaN 分组与 signed-zero 次序；PPU、Hygon、Mthreads、Metax 已实测，Hopper 待实机回归。
- [x] **R03 - 代码（全后端）**：所有排序路径使用一致的 NaN 语义，不再按 row length 或后端分叉；PPU、Hygon、Mthreads、Metax 已实测。
- [x] **R04 - 代码（全后端）**：入口统一校验 row length、row count 和总元素数，超过 32 位索引契约时显式抛出 `NotImplementedError`；PPU、Hygon、Mthreads、Metax 已完成零-stride 逻辑超大 Tensor 测试。
- [x] **R05 - 代码（全后端）**：`n == 1` 不再返回输入 Tensor；values 独立分配，indices 初始化为 0；PPU、Hygon、Mthreads、Metax 已实测，Hopper 待实机回归。
- [x] **R06 - 全局测试**：stable 测试已改为调用真实 `stable=True` 路径。
- [x] **R07 - 代码（全后端）**：Packed Merge 按 pass 奇偶性复用 int64 index buffer；PPU、Hygon、Metax 实测大 shape 正确，峰值 allocated 约 `1.5 GiB`，比双 key buffer 布局降低约 `512 MiB`；Mthreads FP32 merge 复用 values 输出作为 key 临时区，`1024x65536` 峰值从 `2.75 GiB` 降至 `2.5 GiB`。
- [x] **R08 - 代码（全后端）**：公共 `_sort_impl.py` 已承接五个后端的共享排序算法与 kernel；后端仅保留配置、阈值和必要的语义/硬件特化。MetaX、Mthreads、PPU、Hygon 已完成重构后完整 `test_sort.py`/`test_argsort.py` 回归和 benchmark；MetaX 另用四套策略配置验证共享实现；Hopper 仍待实机回归。
- [x] **R09 - PPU / Hygon / Mthreads / Metax 调优**：调度参数已配置化；PPU、Hygon、Mthreads、Metax 独立参数已完成代表性 benchmark，Hopper 仍待调优。
- [x] **R10 - PPU / Hygon / Mthreads / Metax 性能数据**：benchmark 套件支持的 FP16/FP32/BF16/int16/int32、`sort`/`sort_stable` 主要 shape 全部通过；非连续输入和峰值显存数据也已补齐。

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

### PPU 共享实现重构回归

在提交 `4a3ff4bddc`（`refactor(sort): share sort implementation across backends`）之后重新执行完整回归：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src pytest -q tests/test_sort.py
# 702 passed, 24 skipped in 1195.30s

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src pytest -q tests/test_argsort.py
# 143 passed, 1 skipped in 682.50s
```

benchmark 覆盖 FP16/FP32/BF16/int16/int32，`sort` 和 `sort_stable` 各 45 组，共 90 组全部 `SUCCESS`：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src \
pytest -q benchmark/test_sort.py::test_perf_sort -s \
  --dtypes float16 --dtypes float32 --dtypes bfloat16 --dtypes int16 --dtypes int32 \
  --warmup 10 --iter 50

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src \
pytest -q benchmark/test_sort.py::test_perf_sort_stable -s \
  --dtypes float16 --dtypes float32 --dtypes bfloat16 --dtypes int16 --dtypes int32 \
  --warmup 10 --iter 50
```

- FP32 `sort` / `sort_stable` 的 speedup 与重构前一致，代表性范围为 `1.11x-5.23x`。
- BF16 `64x64 sort_stable` 首轮出现一次 `0.0485 ms` 异常点；单独用 `warmup=20, iter=100` 复测恢复为 `0.00324 ms`，判定为首轮测量噪声，非实现回归。
- 非连续输入 `(1024, 32768)`、stride `(65536, 2)`、FP32：`sort` 为 `3.2017 ms` 对 Torch `4.3471 ms`（`1.358x`），`sort_stable` 为 `3.2018 ms` 对 Torch `4.3459 ms`（`1.357x`）。
- `(1024, 65536)` FP32 独立进程实测峰值 allocated 为 `1.500 GiB`，与重构前一致；index 范围校验通过。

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
# 74 passed, 8 skipped, 644 deselected

python -m pytest -q tests/test_sort.py
# 714 passed, 12 skipped

python -m pytest -q tests/test_argsort.py \
  -k 'tiny_rows or extrema or nan_payload or scalar_empty or invalid_dim or strided_3d or large_tiled'
# 84 passed, 60 deselected

python -m pytest -q tests/test_argsort.py
# 143 passed, 1 skipped
```

- 定向回归初次运行失败 16 项，错误均为 `KeyError: 'Keyword argument maxnreg was specified but unrecognised'`。根因是公共实现在所有 dense merge launch 中无条件传入 `maxnreg`；修复后仅在 `use_maxnreg=True` 时构造该参数，Hygon 不再向 FlagTree/Triton 传递 `maxnreg`。
- 新增 `test_hygon_radix32_preserves_nan_and_signed_zero`：`(2, 128K)` FP32，覆盖跨 Radix tile 边界的多种 NaN sign/payload 和 `+0/-0`，升序/降序、`sort`/`sort_stable` 全部逐 bit 对齐 ATen。
- 新增 `test_hygon_long_wide_int64_key_path`：`(17, 65536)` FP32/INT32，覆盖 int64 packed key、重复值 tie-breaking、`sort`/`sort_stable` 和升序/降序；同时验证 int64 index buffer ping-pong 复用。
- 额外扫描 `(4, 131072)`、`(8, 262144)` 的 Radix32 NaN payload/signed-zero 升/降序共 4 组，均逐 bit 对齐 ATen。
- FP16/BF16/INT16 的 `65536/131072` 长行补充回归 `12 passed`。
- 非连续 `(1024, 32768)`、stride `(65536, 2)`、FP32 与 ATen values/indices 完全一致：重构后 `sort` `14.1253 ms -> 5.2544 ms`（`2.688x`），`sort_stable` `14.1112 ms -> 5.2606 ms`（`2.682x`）。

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
| 64x64 | 0.048480 | 0.043680 | 1.110 |
| 256x256 | 0.122400 | 0.043040 | 2.844 |
| 1024x1024 | 0.290800 | 0.073440 | 3.960 |
| 4096x4096 | 6.100798 | 1.607119 | 3.796 |
| 1024x65536 | 26.252628 | 10.547035 | 2.489 |
| 1024x1 | 0.021280 | 0.013280 | 1.602 |
| 1024x512 | 0.265440 | 0.038400 | 6.912 |
| 16x131072 | 0.661440 | 0.665120 | 0.994 |
| 8x262144 | 0.651200 | 0.673600 | 0.967 |

Hygon FP32 `sort_stable`：

| Shape | Torch ms | Gems ms | Speedup |
| --- | ---: | ---: | ---: |
| 64x64 | 0.048480 | 0.040800 | 1.188 |
| 256x256 | 0.122560 | 0.041760 | 2.935 |
| 1024x1024 | 0.288799 | 0.073440 | 3.932 |
| 4096x4096 | 6.103357 | 1.604400 | 3.804 |
| 1024x65536 | 26.281748 | 10.534876 | 2.495 |
| 1024x1 | 0.017280 | 0.013760 | 1.256 |
| 1024x512 | 0.260320 | 0.042720 | 6.094 |
| 16x131072 | 0.662960 | 0.667360 | 0.993 |
| 8x262144 | 0.656000 | 0.681759 | 0.962 |

重构后 90 组 dtype/shape/入口组合全部 `SUCCESS`：算术平均 `2.3390x`，几何平均 `1.9785x`，最低 `0.760x`，最高 `6.912x`。重构前参考为算术平均约 `2.3569x`、几何平均约 `1.8871x`，说明共享实现没有造成整体性能回退，几何平均还略有改善。

| dtype | `sort` 算术平均 | `sort_stable` 算术平均 | 合并 speedup 范围 |
| --- | ---: | ---: | ---: |
| FP16 | 2.1748x | 2.2027x | `1.023x-4.044x` |
| FP32 | 2.7416x | 2.6288x | `0.962x-6.912x` |
| BF16 | 2.1671x | 2.1332x | `0.963x-3.977x` |
| INT16 | 2.3469x | 2.2453x | `1.047x-4.597x` |
| INT32 | 2.2952x | 2.4549x | `0.760x-5.860x` |

低于 `0.95x` 的组合共 5 个：INT32 `sort 64x64` `0.760x`、INT32 `sort 8x262144` `0.910x`、INT32 `sort_stable 8x262144` `0.917x`、INT32 `sort 16x131072` `0.933x`、INT32 `sort_stable 16x131072` `0.943x`。按 90 组平均加速比口径，正确性与“平均加速比 >95%”目标均已满足。

### Hygon 峰值显存

测试方法：每轮 `empty_cache + reset_peak_memory_stats` 后分配输入并调用 `flag_gems.sort_stable`，同步后读取 `max_memory_allocated/max_memory_reserved`。

| Shape (FP32) | 输入 allocated | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: |
| 1024x65536 | 0.250 GiB | 1.500 GiB | 1.500 GiB |
| 4096x4096 | 0.062 GiB | 0.375 GiB | 0.375 GiB |
| 16x131072 | 0.008 GiB | 0.066 GiB | 0.074 GiB |
| 8x262144 | 0.008 GiB | 0.066 GiB | 0.074 GiB |

以上数据已在最新共享实现上重新测量，与重构前一致。`1024x65536` FP32 使用 int64 packed key；复用最终 indices buffer 后只额外保留一个 int64 scratch key buffer。相比两个完整 scratch key buffer，峰值减少约 `512 MiB`，最终 merge pass 未发生读写别名错误；四个 shape 的输出 index 均位于 `[0, n)`。

### Hygon 最终调优参数

```python
HYGON_SORT_TUNING = SortTuning(
    radix32_warps=2,
    radix32_scatter_warps=2,
    long_wide_block=1024,
    long_wide_warps=4,
    long_wide_merge_block=2048,
    row_warps_64=4,
    row_warps_256=2,
    row_warps_512=2,
    row_warps_1024=4,
)

HYGON_SORT_OPTIONS = SortImplOptions(
    radix32_strategy=RADIX_DUAL_SPLIT,
    enable_long_wide=True,
    enable_row_packed=True,
    use_maxnreg=False,
)
```

- Radix32 保持 `block=512`、`prefix_bins=16`、`128K <= n < 2**31`、`rows <= 16`，仅将 warps 从通用默认值调整为 `2`。
- Radix32 参数扫描中，`block=512/warps=2` 在 `(16, 131072)` 和 `(8, 262144)` 上优于其他 block/warp 组合；尝试将阈值放宽到 `256K` 让后者走 merge 后更慢，已回退。
- long-wide 从原 `block=2048/warps=8` 调整为 `block=1024/warps=4/merge_block=2048`；`(1024, 65536)` 约从 `10.84 ms` 降至 `10.55 ms`。
- 行排序按 `block` 选择 warps；实测最佳为 64 档 4、256/512 档 2、1024 档 4。singleton kernel 使用 4 warps。
- Hygon 继续关闭 `maxnreg` 特化；当前 FlagTree/Triton 后端不接受该 launch 关键字，公共实现已保证值为 `None` 时也不会传入。

### Hygon 剩余问题

- Hopper 仍需实机补 R01/R02/R03/R04/R05/R07 回归和独立 benchmark。
- Radix32 在 FP32 的 `16x131072`、`8x262144` 已达到 `0.962x-0.994x`；INT32 对应 shape 仍为 `0.910x-0.943x`，未达到稳定加速，但正确性通过。
- INT32 `64x64` 受 launch 开销影响为 `0.760x`；部分 BF16/小 shape 也接近 `1x`。
- `benchmark/test_sort.py` 的受支持 dtype 不包含 FP64。

### Mthreads 验证环境

| 项目 | 内容 |
| --- | --- |
| 设备 | `MTT S5000` |
| 设备数量 | 8 |
| 单卡显存 | 81,920 MiB |
| SM 数量 | 60 |
| Python | `3.10.20` |
| PyTorch | `2.9.1` |
| torch_musa | `2.9.1+a18d871` |
| Triton | FlagTree `3.6.0` |
| FlagGems vendor | `mthreads` |
| 实际后端目录 | `src/flag_gems/runtime/backend/_mthreads/` |

- 设备隔离使用 `MUSA_VISIBLE_DEVICES=4`，且不设置 `CUDA_VISIBLE_DEVICES`；确认 `torch.musa.device_count() == 1`、`current_device == 0`、设备名为 `MTT S5000`。
- 测试前确认 `flag_gems.vendor_name == "mthreads"`、`flag_gems.device == "musa"`；`flag_gems.sort` / `flag_gems.sort_stable` 解析到 `_mthreads/ops/sort.py`，`flag_gems.argsort` 解析到 `_mthreads/ops/argsort.py`。
- `PYTHONPATH` 使用 `$PWD/src:/opt/flagtree`。
- 实测 MUSA ATen 的 sort 语义与通用 argsort raw-bit 语义不同：signed zero 按 raw-bit 次序；所有 NaN 作为一组稳定排在升序尾部（降序头部）。Mthreads sort 为此增加独立 key 编码，argsort 的 NaN payload 可逆性保持不变。

### Mthreads 正确性回归

```bash
export MUSA_VISIBLE_DEVICES=4
export PYTHONPATH="$PWD/src:/opt/flagtree"
python -m pytest -q tests/test_sort.py \
  -k 'scalar or empty or invalid_dim or singleton or nan_ordering or oversized or packed_merge_reuses or signed_zero or mthreads_fp32_merge'
# 66 passed, 4 skipped, 648 deselected

python -m pytest -q \
  'tests/test_sort.py::test_sort_stable[0-dtype0-True-256-4]' \
  'tests/test_sort.py::test_sort_stable[-1-dtype0-True-256-4]' \
  'tests/test_sort.py::test_sort_stable[0-dtype0-False-2048-4]' \
  'tests/test_sort.py::test_sort_stable[-1-dtype0-False-2048-4]' \
  'tests/test_sort.py::test_sort_stable[0-dtype0-True-65536-4]' \
  'tests/test_sort.py::test_sort_stable[-1-dtype0-False-65536-4]'
# 6 passed

python -m pytest -q tests/test_argsort.py \
  -k 'tiny_rows or extrema or nan_payload or scalar_empty or invalid_dim or strided_3d or large_tiled'
# 84 passed, 60 deselected
```

- 新增 `test_mthreads_fp32_merge_matches_native_nan_and_signed_zero`：`n=2049` FP32，覆盖 merge、升序/降序、`sort`/`sort_stable`、正负 NaN payload、`+0/-0`、`+inf`，逐 bit 对齐 MUSA ATen values 和 indices。
- 初次回归在 `signed_zero` 与 `nan_ordering` 上失败；根因是 sort 复用了 argsort 的“signed zero 归一化 + raw-bit NaN”key。修复后上述 40 个相关用例全部通过。
- FP32 merge 的 sort key 复用 values 输出 buffer，随后按 indices gather 原始值，因此 NaN payload 和 signed-zero 位模式不被 key 压缩破坏。
- `packed_merge_reuses_int64_index_buffer`、oversized 和 singleton alias 回归均通过；FP16/INT16 packed 路径继续使用 int64 ping-pong buffer 复用。

### Mthreads Benchmark

```bash
MUSA_VISIBLE_DEVICES=4 PYTHONPATH="$PWD/src:/opt/flagtree" \
python -m pytest benchmark/test_sort.py -s --warmup 10 --iter 50
# 2 passed；5 dtype x 9 shape x sort/sort_stable，共 90 组 SUCCESS
```

- 90 组算术平均 speedup `8.605x`，中位数 `1.583x`，最小 `0.963x`，最大 `161.800x`；90/90 组均不低于 `0.95x`，80/90 组不低于 `1x`。平均加速比满足 `>0.95x` 的门槛。
- singleton `1024x1` 的 PyTorch baseline 在 stable 入口较慢，显著抬高了算术平均；中位数和小 shape 结果更适合观察常规性能。

| dtype | sort 平均 / 范围 | sort_stable 平均 / 范围 |
| --- | ---: | ---: |
| FP16 | `1.617x` / `0.968x-2.538x` | `11.485x` / `0.963x-80.605x` |
| FP32 | `1.706x` / `0.975x-3.031x` | `22.359x` / `0.979x-161.800x` |
| BF16 | `1.743x` / `0.974x-2.962x` | `10.131x` / `0.978x-68.200x` |
| INT16 | `1.753x` / `0.967x-2.966x` | `11.606x` / `0.976x-80.650x` |
| INT32 | `1.678x` / `0.979x-2.736x` | `21.970x` / `0.983x-158.295x` |

Mthreads FP32 `sort`：

| Shape | Torch ms | Gems ms | Speedup |
| --- | ---: | ---: | ---: |
| 64x64 | 0.017720 | 0.010560 | 1.678 |
| 256x256 | 0.031400 | 0.010360 | 3.031 |
| 1024x1024 | 0.282280 | 0.198960 | 1.419 |
| 4096x4096 | 5.466760 | 3.498840 | 1.562 |
| 1024x65536 | 31.351202 | 21.828020 | 1.436 |
| 1024x1 | 0.003720 | 0.002480 | 1.500 |
| 1024x512 | 0.128360 | 0.046840 | 2.740 |
| 16x131072 | 0.815280 | 0.806040 | 1.011 |
| 8x262144 | 0.816120 | 0.837240 | 0.975 |

Mthreads FP32 `sort_stable`：

| Shape | Torch ms | Gems ms | Speedup |
| --- | ---: | ---: | ---: |
| 64x64 | 0.076360 | 0.008600 | 8.879 |
| 256x256 | 0.147840 | 0.010240 | 14.437 |
| 1024x1024 | 0.452600 | 0.198800 | 2.277 |
| 4096x4096 | 5.475240 | 3.500640 | 1.564 |
| 1024x65536 | 31.296640 | 21.906900 | 1.429 |
| 1024x1 | 0.401280 | 0.002480 | 161.800 |
| 1024x512 | 0.412320 | 0.046580 | 8.852 |
| 16x131072 | 0.816120 | 0.805920 | 1.013 |
| 8x262144 | 0.817880 | 0.835600 | 0.979 |

- 非连续输入 `(1024, 32768)`、stride `(65536, 2)`、FP32：values/indices 均与 ATen 一致；`sort` 为 `10.3064 ms` 对 Torch `14.9119 ms`（`1.447x`），`sort_stable` 为 `10.3284 ms` 对 Torch `15.0056 ms`（`1.453x`）。

公共实现重构后（`4a3ff4bdd`）在 Mthreads 复测：

- `tests/test_sort.py` 全量 `706 passed, 20 skipped`；`tests/test_argsort.py` 全量 `143 passed, 1 skipped`。
- 90 组 benchmark 全部 `SUCCESS`，平均 `8.655x`、中位数 `1.576x`、最小 `0.968x`、最大 `171.337x`；90/90 不低于 `0.95x`，80/90 不低于 `1x`，与重构前基本一致。
- 非连续 FP32 输入仍与 ATen 完全一致：`sort` `10.3114 ms` 对 Torch `14.9717 ms`（`1.452x`），`sort_stable` `10.3263 ms` 对 Torch `14.8250 ms`（`1.436x`）。
- `(1024, 65536)` 峰值 allocated 保持 FP32/INT32 `2560 MiB`、FP16 `1280 MiB`，未因公共实现引入额外副本。

### Mthreads 峰值显存

测试方法：每轮 `empty_cache + reset_peak_memory_stats` 后分配输入并调用对应入口，同步后读取 `max_memory_allocated`。`sort` 与 `sort_stable` 在相同输入下峰值一致。

| Shape | dtype | 输入 MiB | Peak allocated MiB | 增量 MiB |
| --- | --- | ---: | ---: | ---: |
| 1024x65536 | FP32 | 256 | 2560 | 2304 |
| 4096x4096 | FP32 | 64 | 640 | 576 |
| 1024x65536 | INT32 | 256 | 2560 | 2304 |
| 1024x65536 | FP16 | 128 | 1280 | 1152 |

- FP32 merge 的保序 key 复用 values 输出 buffer，避免额外分配一个完整 `int32` 临时 Tensor；`(1024, 65536)` 峰值由 `2816 MiB` 降至 `2560 MiB`。
- 大 shape 输出排序有效，indices 范围均为 `0..n-1`；最终 gather 覆盖 key buffer 未造成读写别名错误。

### Mthreads 最终调优参数

```python
MTHREADS_SORT_TUNING = SortTuning(
    fp32_merge_min_n=1024,
    row_warps_256=4,
    row_warps_512=8,
    radix32_block=1024,
)
```

- FP32 `n < 1024` 走行排序，`n >= 1024` 走 argsort merge；A/B 实测 `256x256` 从 `0.07796 ms` 降至 `0.01036 ms`，`1024x512` 从 `0.08052 ms` 降至 `0.04684 ms`；若让 `n=1024` 走行排序会退化到约 `0.405 ms`，因此阈值固定为 `1024`。
- 行排序 wide 配置：256 档 4 warps、512 档 8 warps；16-bit 小行保持 1 warp，避免 narrow key 的额外线程开销。
- Radix 使用 `block=1024`、histogram/prefix 4 warps、scatter 8 warps。扫描显示 `(16, 131072)`、`(8, 262144)` 上继续增大 warps 无稳定收益，`block=512` 在 FP32 上更慢。
- singleton kernel 使用 4 warps；dense/sparse merge 的既有参数未发现稳定收益，保持默认值。

### Mthreads 剩余问题

- Radix 在 `8x262144` 仍约为 PyTorch 的 `0.972x-0.983x`；公共实现重构后整体最小值为 `0.968x`，虽满足 `>0.95x` 门槛，但大 shape 尚无极间加速。
- FP32/INT32 `1024x65536` 峰值 allocated 约 `2.5 GiB`，高于 Hygon 的 `1.5 GiB`；原因是 Mthreads argsort merge 使用两个 int64 packed-key buffer。进一步降低需要重构该 merge 的 ping-pong 布局。
- `benchmark/test_sort.py` 不包含 FP64；Hopper 仍待实机补测。

```bash
# 相关 Python 文件静态编译检查
python -m py_compile \
  src/flag_gems/ops/_sort_utils.py \
  src/flag_gems/ops/_sort_impl.py \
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

### Metax 验证环境

| 项目 | 内容 |
| --- | --- |
| 设备 | `MetaX C550` |
| 设备数量 | 8 |
| 单卡显存 | 65,120 MiB |
| SM 数量 | 104 |
| Python | `3.12.13` |
| PyTorch | `2.10.0+metax3.8.1.0` |
| Triton | FlagTree `3.6.0` |
| FlagGems vendor | `metax` |
| 实际后端目录 | `src/flag_gems/runtime/backend/_metax/` |

- 设备隔离使用 `CUDA_VISIBLE_DEVICES=1`。MetaX 当前通过 CUDA 兼容接口暴露设备，测试进程内确认 `torch.cuda.get_device_name(0) == "MetaX C550"`。
- 当前环境的默认 `PYTHONPATH` 指向 `/opt/flagtree`，直接导入会使用 site-packages 中的旧 FlagGems。实机命令必须使用 `PYTHONPATH="$PWD/src:/opt/flagtree"`，确保使用仓库源码且能导入 FlagTree Triton。
- dispatch 实测 `flag_gems.vendor_name == "metax"`，`flag_gems.sort` / `flag_gems.sort_stable` 的源码文件均为 `src/flag_gems/runtime/backend/_metax/ops/sort.py`。`SpecOpRegistrar` 会复制后端函数全局表，因此性能调参需修改注册后函数的 `__globals__`，不能只修改原模块对象。

### Metax 正确性回归

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src:/opt/flagtree" \
python -m pytest -q tests/test_sort.py
# 710 passed, 16 skipped

CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src:/opt/flagtree" \
python -m pytest -q tests/test_argsort.py
# 143 passed, 1 skipped

CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD/src:/opt/flagtree" \
python -m pytest -q tests/test_sort.py \
  -k 'scalar or empty or invalid_dim or singleton or nan_ordering or oversized or packed_merge_reuses or signed_zero'
# 62 passed, 8 skipped

CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD/src:/opt/flagtree" \
python -m pytest -q tests/test_sort.py -k 'metax_radix or metax_dense_int64'
# 8 passed
```

- 0-D、empty、非法正负 `dim`、singleton alias、NaN payload、signed zero、oversized、packed buffer 复用和真实 `stable=True` 入口均通过。
- 新增 `test_metax_radix_preserves_nan_and_signed_zero`：`(2, 128K)` FP16，覆盖 block 边界附近的多种 NaN sign/payload 和 `+0/-0`；`sort`/`sort_stable`、升序/降序 values 与 indices 均逐 bit 对齐 ATen。
- 新增 `test_metax_dense_int64_merge_large_row_ties`：`(1024, 8192)` FP32 重复值强制走 dense int64 merge；`sort`/`sort_stable`、升序/降序的 values、indices 均与 stable ATen 完全一致，防止 `merge_tile` 钳制回退。
- R07 大行检查额外覆盖 `(1024, 4096/8192/32768/65536)` FP32 的重复值和随机输入；values、indices 与 stable ATen 完全一致，indices 为合法排列。
- 上述检查发现并修复一个真实缺陷：dense int64 merge 的 `merge_tile > 2 * RUN` 时，大行分区会读到错误 key。Metax 现将 `merge_tile` 钳制为不超过 `2 * RUN`；修复前 `1024x8192` 出现大面积错误索引，修复后全部逐 bit 通过。

### Metax Benchmark

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD/src:/opt/flagtree" \
python -m pytest benchmark/test_sort.py -s --dtypes float32 \
  --warmup 10 --iter 50

CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD/src:/opt/flagtree" \
python -m pytest benchmark/test_sort.py -s \
  --dtypes float16 --dtypes bfloat16 --dtypes int16 --dtypes int32 \
  --warmup 10 --iter 50
```

FP32 `sort`：

| Shape | Torch ms | Gems ms | Speedup |
| --- | ---: | ---: | ---: |
| 64x64 | 0.062848 | 0.016640 | 3.777 |
| 256x256 | 0.100864 | 0.019456 | 5.184 |
| 1024x1024 | 0.216832 | 0.080384 | 2.697 |
| 4096x4096 | 5.337600 | 1.293952 | 4.125 |
| 1024x65536 | 32.557823 | 8.406272 | 3.873 |
| 1024x1 | 0.031232 | 0.014080 | 2.218 |
| 1024x512 | 0.224000 | 0.041984 | 5.335 |
| 16x131072 | 0.864128 | 0.406528 | 2.126 |
| 8x262144 | 0.867200 | 0.448512 | 1.934 |

FP32 `sort_stable`：

| Shape | Torch ms | Gems ms | Speedup |
| --- | ---: | ---: | ---: |
| 64x64 | 0.063488 | 0.016384 | 3.875 |
| 256x256 | 0.101632 | 0.019712 | 5.156 |
| 1024x1024 | 0.216832 | 0.080640 | 2.689 |
| 4096x4096 | 5.340160 | 1.294848 | 4.124 |
| 1024x65536 | 32.589825 | 8.418048 | 3.871 |
| 1024x1 | 0.030976 | 0.014080 | 2.200 |
| 1024x512 | 0.223488 | 0.041984 | 5.323 |
| 16x131072 | 0.865920 | 0.406528 | 2.130 |
| 8x262144 | 0.866816 | 0.447872 | 1.935 |

其他受支持 dtype 的 9 个 shape、`sort`/`sort_stable` 共 72 组全部 `SUCCESS`，合并 speedup 范围：

| dtype | Speedup 范围 |
| --- | ---: |
| FP16 | `2.130x-4.787x` |
| BF16 | `2.081x-4.797x` |
| INT16 | `1.627x-5.111x` |
| INT32 | `1.972x-5.404x` |

- 非连续输入 `(1024, 32768)`、stride `(65536, 2)`、FP32：`sort` 为 `4.6332 ms` 对 Torch `17.8482 ms`（`3.852x`），`sort_stable` 为 `4.6326 ms` 对 Torch `17.8454 ms`（`3.852x`）。
- 全部 90 组 dtype/shape/入口组合均为 `SUCCESS`；最小 speedup 为 INT16 `8x262144` stable 的 `1.627x`。

### Metax 峰值显存

测试方法：先完成正确性校验，删除参考输出；随后 `empty_cache + reset_peak_memory_stats`，保留输入并仅调用 `flag_gems.sort_stable`，同步后读取峰值。

| Shape | dtype | 输入 allocated | Peak allocated | Peak reserved |
| --- | --- | ---: | ---: | ---: |
| 1024x65536 | FP32 | 256 MiB | 1536 MiB | 1536 MiB |
| 4096x4096 | FP32 | 64 MiB | 384 MiB | 384 MiB |
| 16x131072 | FP16 | 4 MiB | 48 MiB | 60 MiB |
| 8x262144 | FP16 | 4 MiB | 48 MiB | 60 MiB |

`1024x65536` FP32 使用一个 int64 scratch key buffer，并按 merge pass 复用最终 indices buffer。最终 pass 从 scratch 读取、写入独立 indices，未发生读写别名；大 shape values/indices 与 ATen 完全一致。

### Metax 最终调优参数

```python
METAX_SORT_TUNING = SortTuning(
    merge_block_64=1024,
    dense_wide_merge_tile=2048,
    radix32_block=512,
    radix32_warps=2,
    radix32_scatter_warps=4,
    row_warps_many_narrow=1,
    row_warps_many_wide=1,
    row_warps_few_narrow=8,
)
```

- 行排序扫描：`(1024, 2048)` FP32 从 `0.2650 ms` 降至 `0.2284 ms`；FP16 从 `0.1188 ms` 降至 `0.0968 ms`；`(16, 2048)` FP16 从 `0.0397 ms` 降至 `0.0330 ms`。128/512/1024 档在 Metax 上保持 1 warp，增加 warps 会变慢。
- Dense int64 merge 扫描：`merge_block_64=1024`、`dense_wide_merge_tile=2048` 优于默认值，但必须按 `2 * run` 钳制。修复后 `(4096, 4096)` FP32 约 `1.29 ms`，`(1024, 65536)` 约 `8.39 ms`。
- Radix 扫描：保留 `block=512`、histogram/prefix 2 warps、scatter 4 warps。`block=1024` 对 FP16/BF16 的 `8x262144` 有小幅收益，但会显著拖慢 INT16 长行，综合后回退到 512；`scatter=2` 或 `block=2048` 明显变慢。
- `maxnreg` 扫描未观察到稳定收益，保持默认 64/72/80。

### Metax 剩余问题

- Hopper 仍待实机完成 R01/R02/R03/R04/R05/R07/R09/R10。
- `benchmark/test_sort.py` 不包含 FP64；Metax FP64 仍通过 argsort fallback 路径，未纳入本轮性能数据。
- `1024x1` singleton 和部分小 shape 已稳定快于 PyTorch，但仍主要受 launch 开销限制。

### R08 公共实现验证

`src/flag_gems/ops/_sort_impl.py` 已成为唯一共享实现，五个后端 wrapper 合计只保留约 200 行配置和入口代码。原有后端语义按开关保留：

- Hopper：默认 CUB key 语义、默认 Radix16 scratch 路径和默认 merge 参数。
- PPU (`_thead`)：沿用 PPU 行排序 warp 配置，其余使用公共默认路径。
- Metax：沿用 dense int64 merge tile、行排序 warp 和 Radix warp 配置；`merge_tile` 继续按 `2 * run` 钳制。
- Mthreads：保留 MUSA NaN/signed-zero key 语义、FP32 merge + argsort callback、Radix16/32 dual-buffer in-place 策略和原有阈值。
- Hygon：保留 Radix32 split-prefix、long-wide、row-packed 路径，并关闭不适用的 maxnreg 特化。

MetaX 验证结果：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD/src:/opt/flagtree" \
python -m pytest -q tests/test_sort.py \
  -k 'scalar or empty or invalid_dim or singleton or nan_ordering or oversized or packed_merge_reuses or signed_zero or metax_radix or metax_dense_int64'
# 70 passed, 8 skipped

CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD/src:/opt/flagtree" \
python -m pytest -q tests/test_sort.py
# 710 passed, 16 skipped

CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD/src:/opt/flagtree" \
python -m pytest -q tests/test_argsort.py
# 143 passed, 1 skipped
```

另外使用 MetaX 直接驱动共享实现中的 Hopper、PPU、Hygon、Mthreads 四套策略，覆盖 row sort、merge、Radix16、Radix32、long-wide、row-packed 和 FP32 merge；代表性 shape `(2, 131072)` FP32/INT32 与 `(16, 8192)` FP32 的升序、降序结果均为 `True`。FP32 benchmark 全部 `SUCCESS`，`4096x4096`、`1024x65536`、`1024x512` 的 Gems latency 与重构前基本一致（分别约 `1.2937 ms`、`8.3971 ms`、`0.0412 ms`）。

MetaX、Mthreads、PPU 和 Hygon 均已完成公共实现实机回归、完整 pytest 和 90 组 benchmark；MetaX 另完成四套策略模拟。Hygon 还补测了峰值显存和非连续输入；Hopper 仍待执行完整 pytest、benchmark 和静态检查。

### 其他硬件接手步骤

1. **R01/R05 实机回归**：在 Hopper 上运行 0-D、zero-sized、非法 `dim` 和 `n == 1` alias 用例，确认共享 helper 与 singleton kernel 的编译和结果。
2. **R02/R03 实机回归**：在 Hopper 上运行 `nan_ordering` 和 argsort extrema 用例，重点覆盖短行、Packed Merge 和 Radix32。
3. **R06 测试**：测试改动已经通用；各硬件需要运行 `test_sort_stable`，确认真实 `stable=True` 路径。
4. **R04/R07 实机回归**：在 Hopper 上运行 oversized、packed buffer 复用和 signed-zero 用例；在大 shape 上确认 int64 key buffer 复用后的结果与峰值显存。
5. **R09 后端调优**：为 Hopper 建立独立 `SortTuning` 配置，补充 FP16/FP32、dense/sparse、long-row 的代表性 benchmark，不要直接沿用其他后端参数。
6. **R10 性能数据**：Hopper 记录环境、命令、latency、speedup 和结论，至少覆盖主要 shape、dtype、`stable` 开关及非连续输入。
7. **静态编译**：至少运行上节的 `py_compile` 命令；实机环境再执行 `pre-commit` 和对应后端 pytest。
8. **回归命令**：统一下列命令前缀，并将 `CUDA_VISIBLE_DEVICES` 换为对应平台设备隔离变量。

```bash
PYTHONPATH=$PWD/src pytest -q tests/test_sort.py \
  -k 'scalar or empty or invalid_dim or singleton or nan_ordering or oversized or packed_merge_reuses or signed_zero or hygon_radix32 or hygon_long_wide'
PYTHONPATH=$PWD/src pytest -q tests/test_argsort.py \
  -k 'extrema or tiny_rows or strided_3d or nan_payload or scalar_empty or invalid_dim or large_tiled'
```

### 本次未完成

- R01/R02/R03/R04/R05/R07 的共享代码已完成，PPU、Hygon、Mthreads 和 Metax 已实机验证；Hopper 仍待实机编译与回归。
- R09/R10 已完成 PPU、Hygon、Mthreads 和 Metax 的独立参数、正确性与性能数据；Hopper 仍待补测。
- R08 公共实现已完成；MetaX、Mthreads、PPU 和 Hygon 已完成完整回归与 benchmark，MetaX 另完成四套策略模拟；Hopper 仍待实机验证。
- Hygon Radix32 的 FP32 `16x131072`、`8x262144` 已达到 `0.962x-0.994x`，INT32 对应 shape 仍为 `0.910x-0.943x`；INT32 `64x64` 为 `0.760x`。

## 问题清单

| ID | 优先级 | 范围 | 问题 | 状态 |
| --- | --- | --- | --- | --- |
| R01 | 高 | Hygon / 所有后端 | 输入边界检查不完整 | [x] 全后端代码；PPU、Hygon、Mthreads、Metax 实测 |
| R02 | 高 | Hygon / argsort 复用路径 | sort 与 argsort 的 NaN key 编码不一致 | [x] 全局代码；PPU、Hygon、Mthreads、Metax 实测 |
| R03 | 高 | Hygon / 所有排序路径 | 不同路径的 NaN 排序行为不一致 | [x] 全后端代码；PPU、Hygon、Mthreads、Metax 实测 |
| R04 | 高 | Hygon / 大 Tensor | `int32` 中间量存在溢出和越界风险 | [x] 全后端代码；PPU、Hygon、Mthreads、Metax 实测 |
| R05 | 高 | Metax / PPU | `n == 1` 时输出与输入共享 storage | [x] 全后端代码；PPU、Hygon、Mthreads、Metax 实测 |
| R06 | 高 | 测试 | stable 测试未覆盖 `stable=True` 实现路径 | [x] 已修复 |
| R07 | 中 | Hopper | Packed Merge 临时 key buffer 显存占用较大 | [x] 全后端代码；PPU、Hygon、Mthreads、Metax 实测 |
| R08 | 中 | 所有后端 | 五份 sort 实现大量重复 | [x] 公共实现；MetaX、Mthreads、PPU、Hygon 完整回归，MetaX 四套策略模拟 |
| R09 | 中 | 所有后端 | 硬件参数疑似未分别调优 | [x] 已配置化；PPU、Hygon、Mthreads、Metax 已调优，Hopper 待调 |
| R10 | 中 | Metax / PPU / Mthreads / Hygon | 缺少国产后端独立性能数据 | [x] PPU、Hygon、Mthreads、Metax 已补 |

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
- **当前状态**：五个后端均已接入 `src/flag_gems/ops/_sort_utils.py::normalize_sort_dim`；PPU、Hygon、Mthreads、Metax 已完成实机测试。
- **剩余工作**：Hopper 在对应硬件运行 0-D、zero-sized 和非法 `dim` 回归。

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
- **当前状态**：argsort 采用可逆 raw IEEE-754 bits 编码；Mthreads sort 额外遵循 MUSA ATen 的 NaN 分组和 signed-zero 次序，并在 gather 阶段恢复原始 payload。PPU 的 argsort extrema/merge/radix 回归通过，Hygon Radix32 与 long-wide int64 key 回归逐 bit 通过，Mthreads FP32 merge 与 Metax FP16 Radix 的正负 NaN payload/signed-zero 新用例逐 bit 通过。
- **剩余工作**：Hopper 实机验证。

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
- **当前状态**：五个后端的 row sort、packed merge、radix16/radix32 以及复用 argsort 的路径均在各自 ATen 契约下保持一致的 NaN 行为；PPU、Mthreads 已通过跨路径回归，Hygon Radix32/long-wide 与 Metax FP16 Radix NaN 路径逐 bit 通过。
- **剩余工作**：Hopper 在对应硬件运行 `nan_ordering` 回归。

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
- **当前状态**：`validate_sort_extent` 已接入五个后端，统一拒绝 `n >= 2**31`、`rows >= 2**31` 和 `rows * n >= 2**31`。其中总元素数保护覆盖 `sort_gather_kernel`、float64 key kernel、copy kernel 等使用扁平 `NUMEL` 的路径；PPU、Hygon、Mthreads、Metax 已用零-stride 逻辑 Tensor 验证三种边界均在启动 kernel 前稳定报错。
- **剩余工作**：Hopper 实机运行 oversized 用例，并检查其特化路径是否还有未被共享入口覆盖的额外 scratch offset。

### R05：Metax/PPU 的 `n == 1` alias 语义风险

- **来源**：[discussion_r4739002721](https://github.com/flagos-ai/FlagGems/pull/8070#discussion_r4739002721)
- **位置**：`src/flag_gems/runtime/backend/_metax/ops/sort.py:485`
- **当前行为**：`n == 1` 时直接返回 `inp` 作为排序后的 values，输出与输入共享 storage。
- **风险**：对于非 in-place `sort`，用户修改输出 values 时可能意外修改原始输入，不符合预期的 alias 语义。
- **修复建议**：确认 Metax 和 PPU 的接口语义；必要时参考 Hygon 的 singleton kernel，在复制 value 的同时初始化 index 为 0。
- **验收项**：`n == 1` 时 `values.data_ptr()` 与输入不同；修改输出不影响输入；indices 全为 0。
- **当前状态**：五个后端已统一使用共享 `sort_singleton_kernel`；Metax 不再返回输入 Tensor，PPU、Hygon、Mthreads、Metax 已完成 `data_ptr`、非连续 singleton 与全零 index 测试。
- **剩余工作**：Hopper 在对应硬件确认 values 不共享输入 storage。

### R06：stable 测试未覆盖 stable 实现路径

- **来源**：[issuecomment-7277969494](https://github.com/flagos-ai/FlagGems/pull/8070#issuecomment-7277969494)
- **位置**：`tests/test_sort.py::test_sort_stable`
- **当前行为**：reference 使用 `torch.sort(stable=True)`，但 FlagGems 侧实际调用 `flag_gems.sort`，在本 PR 中会进一步调用 `sort_stable(stable=False)`。
- **风险**：测试名称与实际被测实现不符，没有覆盖真正的 stable 路径。
- **修复建议**：测试直接调用 `flag_gems.sort_stable(..., stable=True)` 或对应的 stable 接口，同时保留 `torch.sort(stable=True)` 作为 reference。
- **验收项**：测试能够因 stable tie-breaking 实现错误而失败，而不是只验证 `stable=False` 路径。
- **状态**：已修复；`test_sort_stable` 现在调用 `flag_gems.sort_stable`，PPU、Hygon、Mthreads、Metax 已实机回归，Hopper 待补测。

### R07：Hopper Packed Merge 的显存开销

- **来源**：[discussion_r4738957666](https://github.com/flagos-ai/FlagGems/pull/8070#discussion_r4738957666)
- **位置**：`src/flag_gems/runtime/backend/_nvidia/hopper/ops/sort.py:566`
- **当前行为**：Packed Merge 路径需要额外分配两个完整的 key buffer。
- **风险**：大 shape 和 64-bit packed key 场景显存开销较大。例如 `(1024, 65536)` FP32 输入仅两个 key buffer 就需要约 1 GiB 额外显存。
- **修复建议**：参考 Hygon 根据 merge pass 奇偶性复用最终 `int64` index buffer 作为中间 ping-pong key buffer，并保证 FINAL Merge 不从正在写入的 index buffer 读取中间结果。
- **验收项**：大 shape 峰值显存明显下降，数值结果不变。
- **当前状态**：公共 `packed_merge_buffers` 已按 merge pass 奇偶性在 scratch buffer 与 `int64 indices` 之间 ping-pong，并接入 PPU、Hopper、Metax、Mthreads、Hygon。PPU、Hygon、Metax `(1024, 65536)` FP32 实测峰值 allocated 约 `1.5 GiB`，较两个完整 key buffer 的布局减少约 `512 MiB`；Mthreads 同一 shape 为 `2.5 GiB`，FP32 merge key 复用 values 输出后减少 `256 MiB`；输出正确，index 范围与最终 pass 读写别名校验通过。Metax 还修复了 `merge_tile > 2 * RUN` 导致的大行分区错误。
- **剩余工作**：Hopper 在对应硬件测量峰值显存，并确认最终 pass 不发生读写别名冲突。

### R08：五个后端的 sort 实现大量重复

- **来源**：[issuecomment-7277890366](https://github.com/flagos-ai/FlagGems/pull/8070#issuecomment-7277890366)
- **当前行为**：
  - Hopper、Metax、PPU 的代码除日志名称和 singleton 特殊处理外基本一致。
  - Mthreads 和 Hygon 也存在大量重复的 Packed Key、Row Sort、Merge Sort 和 Radix Sort kernel。
- **风险**：修复需要重复修改多份代码，容易产生语义漂移和后端行为不一致。
- **修复建议**：将通用排序算法和 kernel 抽取到公共算子模块，通过 `constexpr`、后端配置和 dispatch 处理硬件差异。BLOCK_SIZE、`num_warps`、`maxnreg`、Radix pass 数量和算法阈值应保留为后端策略。
- **验收项**：公共算法只有一份实现；后端只维护配置、阈值和必要的特化路径。
- **当前状态**：已完成代码抽取。`src/flag_gems/ops/_sort_impl.py` 统一实现 key/pack、row sort、packed merge、merge-path gather、Float64/F32 key、Radix16 和 Radix32；`SortTuning` 补齐 Radix16 block/large-block/warps/passes 与 Radix32 passes。Hopper、PPU、Metax、Mthreads、Hygon 的 `sort.py` 仅保留 `SortTuning`、`SortImplOptions` 和入口 wrapper。MetaX 已完成完整 `test_sort.py`（710 passed, 16 skipped）、`test_argsort.py`（143 passed, 1 skipped）回归，并验证四套后端策略的升序/降序、FP32 Radix、long-wide、row-packed 和 FP32 merge 路径。Mthreads 已完成全量 `test_sort.py`（706 passed, 20 skipped）、`test_argsort.py`（143 passed, 1 skipped）和 90 组 benchmark 回归。PPU 在重构后版本完成完整 `test_sort.py`（702 passed, 24 skipped）、`test_argsort.py`（143 passed, 1 skipped）和 90 组 benchmark 回归。Hygon 在最新共享实现上完成 `test_sort.py`（714 passed, 12 skipped）、`test_argsort.py`（143 passed, 1 skipped）、90 组 benchmark、峰值显存和非连续输入实测；期间修复了 Hygon 不接受 `maxnreg=None` launch 关键字的问题。Hopper 仍待实机回归。

### R09：硬件参数疑似未分别调优

- **来源**：[issuecomment-7278122981](https://github.com/flagos-ai/FlagGems/pull/8070#issuecomment-7278122981)
- **当前行为**：多个后端直接复用相同的 dense grid 判断和 kernel 配置：
  - `dense = rows * triton.cdiv(n, block) >= 8 * sm_count`
  - `block = 1024 if dense else 512`
  - `maxnreg = 64`
- **风险**：一套参数可能只针对 Hopper 调优，无法代表其他硬件的性能特征。
- **修复建议**：针对各后端独立 benchmark，确认或调整阈值、block size、`num_warps` 和 `maxnreg`。
- **验收项**：文档记录各后端参数来源和 benchmark 结果；参数可通过后端策略覆盖。
- **当前状态**：五个后端均已改为通过 `SortTuning` 控制 dense 阈值、sparse/dense block、merge block、warps、maxnreg、Radix32、long-wide 和行排序策略；默认值保持原行为。PPU 已使用独立配置完成 FP16/FP32 代表性调优，`(1024, 2048)` FP32 约从 `0.179 ms` 降至 `0.131 ms`，`(16, 2048)` FP16 约从 `0.0460 ms` 降至 `0.0148 ms`。Hygon 已独立调优 Radix32、long-wide、行排序和 singleton。Mthreads 已独立调优 FP32 merge 阈值、行排序 warps 和 Radix block。Metax 已独立调优行排序 warps、dense int64 merge block/tile 和 Radix block/warps，参数与依据见“Metax 最终调优参数”。
- **剩余工作**：Hopper 建立独立 `SortTuning` 并补 benchmark；不要直接沿用其他后端参数。

### R10：缺少国产后端独立性能数据

- **来源**：[issuecomment-7278006310](https://github.com/flagos-ai/FlagGems/pull/8070#issuecomment-7278006310)
- **缺失范围**：Metax、PPU、Mthreads、Hygon。
- **当前行为**：PR 中的完整性能数据主要来自 H800。
- **修复建议**：补充四个国产后端的正确性和性能数据，至少覆盖主要 shape、dtype、`stable` 开关和非连续输入场景。
- **验收项**：每个后端都有可复现的 benchmark 命令、环境信息、latency、speedup 和是否满足性能门槛的结论。
- **当前状态**：PPU、Hygon、Mthreads、Metax 已补充环境信息、可复现命令、全部受支持 dtype、`sort_stable`、非连续输入和峰值显存。Metax 的 90 组全部 `SUCCESS`，speedup 范围 `1.627x-5.404x`；Hygon 最新共享实现的 90 组全部 `SUCCESS`，算术平均 `2.3390x`、几何平均 `1.9785x`、范围 `0.760x-6.912x`。详见“PPU 性能结果”、“Hygon Benchmark”、“Mthreads Benchmark”和“Metax Benchmark”。
- **剩余工作**：Hopper 仍待补对应硬件数据。benchmark 套件本身不包含 FP64。

## 建议修复顺序

1. **统一接口和数值语义**：R01、R02、R03、R04、R05。
2. **补齐能够暴露问题的测试**：R06，同时为输入边界、NaN、signed zero、singleton 和大 Tensor 边界增加用例。
3. **降低显存并抽取公共实现**：R07、R08。
4. **完成各后端调优和性能验证**：R09、R10。

## 回归验证清单

- [x] PPU、Hygon、Mthreads、Metax：`sort` 和 `sort_stable` 的 0-D、zero-sized、非法 `dim` 行为与 ATen 一致。
- [ ] Hopper：完成上述输入边界回归。
- [x] PPU、Hygon、Mthreads、Metax：不同 NaN sign/payload 在 stable 和非 stable 路径下行为符合对应 ATen 契约且路径一致。
- [ ] Hopper：完成 NaN 路径一致性回归。
- [x] PPU、Hygon、Mthreads、Metax：signed zero 的原始 bit pattern 和排序结果得到保留。
- [x] PPU、Hygon、Mthreads、Metax：`n == 1` 不产生非预期的输入输出 alias。
- [ ] Hopper：完成 singleton alias 回归。
- [x] stable 测试确实覆盖 `stable=True`。
- [x] 五个后端：行长度、行数和总元素数的 32 位边界均有显式保护。
- [x] PPU、Hygon、Mthreads、Metax：Packed Merge / merge scratch 峰值显存已记录，大 shape 结果与 index 范围正确。
- [x] PPU、Hygon、Mthreads、Metax：补齐正确性和性能结果；Hopper 待补。
- [x] PPU、Hygon、Mthreads、Metax：相关 pytest 和静态 CI 检查通过。
