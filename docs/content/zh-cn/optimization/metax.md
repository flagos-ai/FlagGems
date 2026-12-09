---
title: MetaX
weight: 30
---

<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# MetaX GPU 后端深度优化指南

Triton Kernel 通过 MACA（MetaX Accelerated Computing Architecture，沐曦加速计算架构）编译器流水线在 MetaX GPU 上执行。MACA 在 API 层面与 CUDA 高度兼容，但在物理执行模型上存在若干关键差异：每个 Warp 宽度为 64 Lane、每个加速处理器（AP，Accelerated Processor）拥有独立的片上存储布局，以及 L1 仅作为流式缓存（不缓存重用数据）。这些差异要求我们在分块设计、占用率规划和内存访问模式上采取针对性的优化策略。

本文以对应 CUDA 流式多处理器（SM）的 MetaX C 系列 AP 架构为基础，梳理经过官方文档或实测确认的硬件规格，并推导可落地的 Triton Kernel 调优指南。

## 1. AP 硬件资源

MetaX C 系列 GPU 包含若干个 AP，每个 AP 在功能上等价于 CUDA SM。下表汇总了每个 AP 的确认硬件上限。

### 1.1 执行与占用率上限

| 资源 | MetaX C 系列规格 | 对占用率的影响 |
| :--- | :-------------- | :------------ |
| **每个 Warp 的线程数** | 64 | 切勿假设 32 Lane 宽度；共享内存访问每次拆为两个 32-Lane 事务。 |
| **每个 AP 最大 Warp 数** | 32（= 2048 线程） | 每个 AP 并发并行线程数的硬性上限。 |
| **每个 AP 最大 Block 数** | 32 | 限制同时驻留的 `tl.program_id` Tile 数量。 |
| **每个 Block 最大线程数** | 1024 | 硬件上限；`num_warps = 16`（16 × 64 = 1024 线程）刚好填满一个 Block。 |
| **每线程最大向量寄存器数（MTREG）** | 256 × 32-bit | 受 Block 大小影响：512 线程 Block 最多可用 156 个 MTREG/线程；1024 线程 Block 最多可用 128 个 MTREG/线程。 |

> [!IMPORTANT]
> 每个 Block 的线程数硬件上限为 **1024**，而非 512。FlagGems MetaX 的启发式规则在多数算子中保守地将 `num_warps` 限制为 8（即 512 线程）——这是为留出占用率余量的**软件策略**，并非硬件约束。

运行时查询 AP 数量：

```python
import torch

props = torch.cuda.get_device_properties(torch.cuda.current_device())
num_aps   = props.multi_processor_count   # AP 数量（因 SKU 而异）
warp_size = props.warp_size               # MetaX C 系列为 64
```

占用率定义为：

$$\text{占用率} = \frac{\text{每个 AP 上的 Static Active Warp 数}}{\text{每个 AP 最大支持的 Warp 数（32）}}$$

编译时加上 `--resource-usage` 参数，可查看每线程的寄存器用量，从而推算最大 Static Active Warp 数。

### 1.2 每个 AP 的片上存储

每个 AP 包含以下片上存储，均为**物理固定容量**，超出会导致寄存器溢出或编译失败。

| 存储空间 | 容量 | 说明 |
| :------- | :--- | :--- |
| **MTREG**（多线程寄存器文件） | 512 KiB（2048 × 64 × 4 B） | 向量寄存器堆，在所有驻留 Warp 之间分配。 |
| **STREG**（单线程寄存器文件） | ≈ 3.2 KiB（800 × 4 B） | 标量寄存器堆，AP 上所有线程共享。 |
| **共享内存（Shared Memory）** | 64 KiB | 同一 Block 内线程间低延迟显式数据交换；32 个 Bank，每个 Bank 宽 4 B；每时钟周期只能服务一个 Warp。 |
| **VL1 Cache**（向量 L1） | 32 KiB | **仅作流式缓存，无缓存命中路径**。作为合并缓冲区，将访存请求合并后再转发至 L2。 |
| **L1 常量缓存** | 8 KiB | 用于广播常量的标量（只读）路径。 |

> [!WARNING]
> VL1 是**流式缓存，不产生数据复用收益**。AP 内部的时间局部性不会通过 L1 减少 HBM 流量。所有数据复用必须通过 L2 或共享内存来捕获。

### 1.3 寄存器预算与 Block 大小的关系

MTREG 池（每 AP 512 KiB）在所有驻留 Warp 之间均分。增大 Block 大小会压缩每线程可用的寄存器配额：

| Block 大小（线程数） | 每线程最大 MTREG 数 |
| :------------------ | :----------------- |
| 512 | 156 |
| 1024 | 128 |

当 Kernel 超出可用 MTREG 时，编译器会将数据溢出到 Private Memory（慢速 DRAM 临时存储）。诊断方式：编译时加 `--resource-usage`，查找是否出现 "private memory" 分配。

> [!TIP]
> Kernel 内部申请的数组和结构体默认存入 Private Memory。编译器会尝试将其提升到寄存器，但以下情形会失败：（1）使用运行时计算的间接索引访问，或（2）将变量作为参数传递给未内联的子函数。消除 Private Memory 溢出的方法：使用编译期常量索引，并对所有辅助函数标注 `__forceinline__`。

## 2. 芯片级存储层级

下表汇总了 MetaX 硬件文档中 C 系列芯片存储层级的容量与带宽数据。

| 层级 | 容量 | 带宽与延迟 |
| :--- | :--- | :--------- |
| **全局内存（HBM）** | 64 GiB | DRAM→L2 理论 1843 GB/s（半双工） |
| **L2 Cache**（全芯片共享） | 8 MiB | L2↔L1 全双工 4096 B/cycle；实测命中/缺失延迟低于同类数据中心 GPU 产品 |
| **共享内存** | 每 AP 64 KiB | Shared↔MTREG 128 B/cycle |
| **VL1 Cache**（流式） | 每 AP 32 KiB | VL1↔MTREG 64 B/cycle |
| **L1 常量缓存** | 每 AP 8 KiB | STREG 路径 64 B/cycle |

8 MiB L2 由**芯片上所有 AP 共享**，每个 AP 的全局内存请求均经由 L2 路由至 HBM。

### 2.1 Partial Write 与 HBM ECC

开启 HBM ECC 后，若 Kernel 写 Global 或 Private Memory 时写地址未对齐至 64 B，或未将 64 B 写满，HBM Controller 须进行 **Read-Modify-Write（RMW）**，使写请求串行化，大幅降低写带宽。解决方法：

- 对写操作进行合并，使每个 Warp 写出完整的 64 字节对齐 Cache Line。
- 若原始访问模式为非连续 Scatter，先预取到共享内存，再从共享内存写出。
- 在专用训练节点上，若数值安全，可通过 `maca-smi` 关闭 ECC 以显著提升写带宽。

## 3. 共享内存 Bank 冲突

MetaX C 系列共享内存有 **32 个 Bank，每个 Bank 宽 4 B**，每时钟周期仅服务**一个 Warp**。由于每个 Warp 为 64 个 Lane，单次 Warp 访存被拆为**两个 32-Lane 事务**。若同一 32-Lane 半事务内有两个或更多线程访问同一 Bank，访问将被串行化为多个时钟周期。

无冲突的布局规则与 CUDA 相同：每个 32-Lane 半事务内的线程访问必须映射到 32 个不同的 Bank。Swizzle 技巧 `index = row × n + (col ⊕ (row mod n))` 可在逻辑布局不变的情况下消除冲突：

```python
# Triton：在快速变化维度追加额外列，使 Bank 映射错开
out_shared = tl.allocate_shared(shape=(block_y, block_x + 1), dtype=tl.float32)
```

## 4. GEMM 分块与流水线配置

FlagGems 的 MetaX MM 算子（`src/flag_gems/runtime/backend/_metax/`）提供三种流水线模式和两种场景提示，直接映射到 MACA 编译器的代码生成路径。

### 4.1 流水线模式

| `pipeline` 值 | 说明 | 适用场景 |
| :------------ | :--- | :------- |
| `"basic"` | 同步共享内存预取 | 大多数形状的默认选项，寄存器压力最低。 |
| `"cpasync"` | 异步拷贝流水线 | BK ≥ 64 的大 Tile，内存延迟是瓶颈时使用；配合 `num_stages ≥ 2` 可提升吞吐。 |
| `"null"` | 无预取，直接全局内存加载 | M/N 极小时，流水线开销本身成为瓶颈，可用此模式。 |

### 4.2 场景提示

| `scenario` 值 | 效果 |
| :------------ | :--- |
| `""` | 默认路径。 |
| `"reduceSmemUsage"` | 编译器减少共享内存占用；当大 Tile（BM=BN=256）耗尽单个 AP 共享内存时使用。 |
| `"unprefetch"` | 对特定形状禁用软件预取；对不需要完整流水级的小批量 GEMM 有帮助。 |

### 4.3 MMA 指令形状与 Thread-Value 映射

MetaX C 系列 GPU 通过 `mctlass` 库提供矩阵乘累加指令，命名规范为 `MACA_{M}x{N}x{K}_{D}{A}{B}{C}`，其中 M/N/K 为元素维度，D/A/B/C 分别为累加器类型、左操作数类型、右操作数类型和输出类型。以下 MMA Atom 已在 C 系列硬件上确认支持：

| Atom 名称 | M | N | K | A 类型 | B 类型 | C/D 类型 | Triton dtype |
| :-------- | :-: | :-: | :-: | :----: | :----: | :------: | :----------- |
| `MACA_16x16x16_F32F16F16F32` | 16 | 16 | 16 | FP16 | FP16 | FP32 | `tl.float16` |
| `MACA_16x16x16_F32BF16BF16F32` | 16 | 16 | 16 | BF16 | BF16 | FP32 | `tl.bfloat16` |
| `MACA_16x16x32_F32F16F16F32` | 16 | 16 | 32 | FP16 | FP16 | FP32 | — （双 K 变体） |
| `MACA_16x16x32_F32BF16BF16F32` | 16 | 16 | 32 | BF16 | BF16 | FP32 | — （双 K 变体） |
| `MACA_16x16x32_I32I8I8I32` | 16 | 16 | 32 | INT8 | INT8 | INT32 | `tl.int8` |

基础 FP16/BF16 Atom 对应的 MACA C++ 低级内建函数为：
- `__builtin_mxc_mma_16x16x16f16(a, b, c)` — FP16 输入，FP32 累加
- `__builtin_mxc_mma_16x16x16bf16(a, b, c)` — BF16 输入，FP32 累加

**单个 16×16×16 Atom 的 Thread-Value（TV）映射。** 每个 Atom 使用一个完整的 Warp（64 线程）。16×16 = 256 个 C 元素按**每线程 4 个 FP32 值**分配：

| 线程 Lane T | 负责的 C 行 | 负责的 C 列 |
| :---------- | :---------- | :---------- |
| 0–15 | 0, 1, 2, 3 | T % 16 |
| 16–31 | 4, 5, 6, 7 | T % 16 |
| 32–47 | 8, 9, 10, 11 | T % 16 |
| 48–63 | 12, 13, 14, 15 | T % 16 |

简洁描述：线程 T 持有行 `{(T/16)*4, (T/16)*4+1, (T/16)*4+2, (T/16)*4+3}`，列为 `T%16`。多 Atom Tile 中，N 维通过沿 N 方向叠放 Atom 扩展，线程 T 的列扩展为 `T%16 + atom_n_idx*16`。

**TV 视图（16×16 累加器矩阵的线程归属）：** 每 16 个 Lane 组成一个行组，每个线程在列方向占 1 列、行方向占 4 行：

```text
                 列: 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
              ┌───────────────────────────────────────────────────────────────────┐
 行  0–3   →  │  Lane 0–15：线程 T 持有 (row = T%4 组内偏移, col = T%16)          │
 行  4–7   →  │  Lane 16–31：线程 T 持有 (row = 4 + T%4 组内偏移, col = T%16)     │
 行  8–11  →  │  Lane 32–47：线程 T 持有 (row = 8 + T%4 组内偏移, col = T%16)     │
 行 12–15  →  │  Lane 48–63：线程 T 持有 (row = 12 + T%4 组内偏移, col = T%16)    │
              └───────────────────────────────────────────────────────────────────┘
```

具体展开（以 Lane 0–15 组为例，每组内 4 行）：

```text
      col:   0    1    2    3    4    5    6    7    8    9   10   11   12   13   14   15
 row  0:   T0   T1   T2   T3   T4   T5   T6   T7   T8   T9  T10  T11  T12  T13  T14  T15
 row  1:   T0   T1   T2   T3   T4   T5   T6   T7   T8   T9  T10  T11  T12  T13  T14  T15
 row  2:   T0   T1   T2   T3   T4   T5   T6   T7   T8   T9  T10  T11  T12  T13  T14  T15
 row  3:   T0   T1   T2   T3   T4   T5   T6   T7   T8   T9  T10  T11  T12  T13  T14  T15
 row  4:  T16  T17  T18  T19  T20  T21  T22  T23  T24  T25  T26  T27  T28  T29  T30  T31
 row  5:  T16  T17  T18  T19  T20  T21  T22  T23  T24  T25  T26  T27  T28  T29  T30  T31
 row  6:  T16  T17  T18  T19  T20  T21  T22  T23  T24  T25  T26  T27  T28  T29  T30  T31
 row  7:  T16  T17  T18  T19  T20  T21  T22  T23  T24  T25  T26  T27  T28  T29  T30  T31
 row  8:  T32  T33  T34  T35  T36  T37  T38  T39  T40  T41  T42  T43  T44  T45  T46  T47
 row  9:  T32  T33  T34  T35  T36  T37  T38  T39  T40  T41  T42  T43  T44  T45  T46  T47
 row 10:  T32  T33  T34  T35  T36  T37  T38  T39  T40  T41  T42  T43  T44  T45  T46  T47
 row 11:  T32  T33  T34  T35  T36  T37  T38  T39  T40  T41  T42  T43  T44  T45  T46  T47
 row 12:  T48  T49  T50  T51  T52  T53  T54  T55  T56  T57  T58  T59  T60  T61  T62  T63
 row 13:  T48  T49  T50  T51  T52  T53  T54  T55  T56  T57  T58  T59  T60  T61  T62  T63
 row 14:  T48  T49  T50  T51  T52  T53  T54  T55  T56  T57  T58  T59  T60  T61  T62  T63
 row 15:  T48  T49  T50  T51  T52  T53  T54  T55  T56  T57  T58  T59  T60  T61  T62  T63
```

即：同一列上的 4 个连续行元素由一个线程持有（列内 4 值向量），列号由 `T%16` 决定，行组由 `T/16` 决定。从共享内存加载 A/B 分片时按此映射计算地址即可避免额外 shuffle。

**Triton 中的用法。** `tl.dot(a, b)` 会自动映射到上述 Atom。有两个标志影响实际走的代码路径：

```python
# BF16 输入 → FP32 累加（走 MACA_16x16x16_F32BF16BF16F32）
c = tl.dot(a, b)

# allow_tf32=True：FP32 输入走硬件 TF32 路径。
# 不开启时，FP32 dot 是 3-pass 模拟，吞吐显著更低。
c = tl.dot(a, b, allow_tf32=True)
```

> [!TIP]
> BF16 MMA 的 FLOP/s 显著高于 C 系列的 FP32 模拟路径。对计算受限的 Kernel，使用 BF16 输入 + FP32 累加，或对 FP32 输入开启 `allow_tf32=True`。目标 MetaX C 系列 GPU（如 C550）的具体峰值 TFLOP/s 需在硬件上实测。

### 4.4 代表性分块配置

下表来自 `src/flag_gems/runtime/backend/_metax/mm_metax_expand.yaml` 中经过验证的配置，作为 LibTuner 的调优起点：

| 形状类别 | BM | BN | BK | `num_warps` | `num_stages` | `pipeline` | `GROUP_M` |
| :------- | :- | :- | :- | :---------- | :----------- | :--------- | :-------- |
| 大型方阵 | 128 | 128 | 128 | 4 | 4 | `cpasync` | 8 |
| 中型方阵 | 64 | 64 | 64 | 8 | 3 | `basic` | 1 |
| 高窄矩阵（推理） | 16 | 64 | 32 | 2 | 4 | `basic` | 8 |
| 宽矮矩阵 | 256 | 256 | 32 | 8 | 2 | `cpasync` | 8 |
| 小批量 | 32 | 32 | 64 | 2 | 2 | `basic` | 1 |

> [!TIP]
> `GROUP_M = 8` 是方阵的良好默认值——将 8 个连续 M-Tile 分组，使它们共享 L2 中缓存的 B 矩阵切片，充分利用 8 MiB 共享 L2。对于高度矩形（N 很大、M 很小）的场景，`GROUP_M = 1` 可避免不完整分组带来的 L2 浪费。

### 4.5 分组调度（Grouped Scheduling）提升 L2 复用

```python
pid = tl.program_id(0)
num_pid_m = tl.cdiv(M, BLOCK_M)
num_pid_n = tl.cdiv(N, BLOCK_N)
num_pid_in_group = GROUP_M * num_pid_n
group_id = pid // num_pid_in_group
first_pid_m = group_id * GROUP_M
group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
pid_n = (pid % num_pid_in_group) // group_size_m
```

## 5. Packed FP32 向量运算

MetaX C 系列支持 **Packed FP32 向量指令**（等效于 `v_pk_fma_f32`），每 Lane 每时钟周期可处理两条独立的 FP32 运算，对独立累加链可提供 2× 的吞吐。

Triton Kernel 中，当编译器识别到两条独立 FP32 累加链时会自动生成 Packed 指令。该特性**不减少内存流量**，因此受 HBM 带宽限制的算子不会获得同比提升。

## 6. `num_warps` 启发式规则汇总

FlagGems MetaX 后端根据 Tile 大小和算子类型推导 `num_warps`。下表汇总了 `heuristics_config_utils.py` 中的主要规则。大多数启发式规则将上限设为 **8 个 Warp（512 线程）**——这是**保守的软件默认值**，不是硬件上限（硬件最多支持每 Block 1024 线程 / 16 个 Warp）。

| 算子类别 | Tile 条件 | `num_warps` |
| :------- | :-------- | :---------- |
| 逐元素（通用） | 任意 | 8 |
| Softmax / Mean（inner） | tile < 2048 | 4 |
| Softmax / Mean（inner） | tile ≥ 2048 | 8 |
| Softmax / ArgMax（non-inner） | tile < 512 | 1 或 4 |
| Softmax / ArgMax（non-inner） | tile ≥ 512 | 8 |
| Dropout / Rand / Randn | N ≤ 512 | 4 |
| Dropout / Rand / Randn | N > 512 | 8 |
| BatchNorm | BLOCK_M × BLOCK_N ≤ 4096 | 由 Tile 大小推导 |

启发式辅助函数通过 `512 // warp_size` 计算上限，在 C 系列 GPU（如 C550，`warp_size=64`）上得到 8。需要更高并发度以隐藏延迟的 Kernel 可以使用最多 16 个 Warp（1024 线程），但须满足寄存器与共享内存预算。

## 7. 全局内存合并访问

MetaX 的全局内存访问在 VL1 层以 Cache Line 粒度进行合并。由于 VL1 是流式缓存、无复用收益，**每次未合并的 Warp 访存都会按比例浪费带宽**。具体注意事项：

- 优先使用 Structure-of-Arrays（SoA）而非 Array-of-Structures（AoS）布局，使相邻线程访问连续内存地址。
- 2 的幂次步长容易导致 L2 切片热点——多个 AP 散列到同一 L2 分片，降低有效带宽。若无法避免幂次步长，添加一个小的非 2 的幂次偏置以分散 L2 访问。
- 非 64 字节对齐的写操作会触发 ECC RMW（见第 2.1 节）。

## 8. 延迟隐藏

MetaX AP 实现延迟隐藏的条件为：

$$\text{所需活跃 Warp 数} \geq \lceil L / T_e \rceil$$

其中 $L$ 为延迟（周期数），$T_e$ 为每条指令的执行时间（周期数）。活跃 Warp 过少会使执行单元出现空余周期；过多则导致资源竞争（寄存器压力、共享内存耗尽）和指令 Stall。实践目标是保持足够多的驻留 Block，使 AP 上始终有至少一个 Warp 处于就绪状态可以发射指令。

对于典型的全局内存延迟（L2 Miss 曲线测得约 300–360 周期）和 1 周期的计算发射间隔，单纯依靠 Warp 切换来完全隐藏延迟会超出单个 AP 32 个 Warp 的硬件上限。实践中，应将**高 Warp 占用率**（在工作量允许时启动更多小 Block、控制寄存器与共享内存开销以提高驻留 Block 数）与**指令级并行（ILP）**及单 Warp 多路并发访存（如软件流水线 / `cpasync`）结合起来，使 AP 上始终有就绪 Warp 可以发射指令。

## 9. 常见问题与排查

| 现象 | 诊断与修复 |
| :--- | :--------- |
| **`num_warps` 较小但占用率仍低** | 检查寄存器溢出：用 `--resource-usage` 编译；消除使用动态索引访问的局部数组及未内联的函数，以避免 Private Memory 分配。 |
| **小 M GEMM 吞吐低** | 尝试 `pipeline="null"` 或 `num_stages=2` 配合 `pipeline="basic"`。M < 32 时流水线开销可能占主导。 |
| **大 Tile（BM=BN=256）共享内存不足** | 添加 `scenario="reduceSmemUsage"` 或缩减 BK。 |
| **共享内存 Bank 冲突** | 确保每个 32-Lane 半事务内的线程访问映射到 32 个不同 Bank；使用列填充（+1 个元素）或 Swizzle 公式 `index = row × n + (col ⊕ (row mod n))`。 |
| **写带宽崩溃（Partial Write）** | 将写操作对齐到 64 字节边界；若散列写模式不可避免，经由共享内存中转。在专用训练节点上可考虑关闭 ECC。 |
| **L2 有效带宽低于预期** | 避免步长恰好为 Cache Line 大小的 2 的幂次倍数；添加小的非 2 的幂次偏置以分散 L2 切片访问。 |
| **Warp 规约 `lane_idx` 范围错误** | 明确算法需要 32-Lane 还是 64-Lane 范围，分别使用 `thread_idx % 32` 或 `thread_idx % warp_size`。 |

## 10. 推荐优化流程

1. **建立基线性能**：用 `triton.testing.do_bench` 在代表性 Shape 上测量延迟，按 Memory Bound → Compute Bound → Latency Bound 的层次确定瓶颈。
2. **选择 Tile 起点**：GEMM 参考第 4.3 节表格；逐元素算子从 `BLOCK_SIZE=512, num_warps=8` 出发。
3. **预算寄存器**：确认 `num_warps × warp_size × regs_per_thread ≤ MTREG 池（512 KiB）`。512 线程 Block 每线程最多 156 个 MTREG；1024 线程 Block 每线程最多 128 个。
4. **调优流水线与场景**：GEMM 中用 LibTuner 遍历 `pipeline ∈ {basic, cpasync}` 与 `num_stages ∈ {2, 3, 4}`。
5. **启用分组调度**：方阵使用 `GROUP_M=8`，与 BM/BN/BK 联合调优，最大化 8 MiB L2 复用。
6. **修复合并访问与 Bank 冲突**：检查步长问题；按需施加共享内存填充列或 Swizzle。
7. **验证数值正确性**：每次调整 Tile 大小后，重新运行精度测试套件（`pytest tests/test_<op_id>.py --ref cpu`）。

## 11. 参考资料

- [沐曦通用GPU MXMACA C++编程指南](https://developer.metax-tech.com/api/client/document/preview/1293/index.html)
- [沐曦通用GPU MXMACA 编译器内建函数编程指南](https://developer.metax-tech.com/api/client/document/preview/1395/index.html)
- [沐曦通用GPU运行时API编程指南](https://developer.metax-tech.com/api/client/document/preview/1289/index.html)
- [沐曦通用GPU mcTracer用户手册](https://developer.metax-tech.com/api/client/document/preview/%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E5%B7%A5%E5%85%B7/mcTracer%E4%BD%BF%E7%94%A8%E6%89%8B%E5%86%8C/MXC500/3.9.1/index.html#)
- [沐曦通用GPU mcProfiler用户手册](https://developer.metax-tech.com/api/client/document/preview/%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E5%B7%A5%E5%85%B7/mcProfiler%E4%BD%BF%E7%94%A8%E6%89%8B%E5%86%8C/MXC500/3.9.1/index.html)
- [沐曦通用GPU mcTriton用户指南](https://developer.metax-tech.com/api/client/document/preview/1329/index.html#)
- [沐曦通用GPU mxcc编译器用户指南](https://developer.metax-tech.com/api/client/document/preview/1101/index.html#)
- [曦云系列通用GPU mxvs测试工具套件使用手册](https://developer.metax-tech.com/api/client/document/preview/996/index.html#)
- [GitHub - QingCheng-AI/muxi_native_layout_kernels](https://github.com/QingCheng-AI/muxi_native_layout_kernels)
- [11.国产GPU核心架构与硬件加速指令对比解析-MetaX-C系列概览与编程模型·线程层级与SIMT_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV182Ko6fE9A/?spm_id_from=333.788.videopod.episodes&p=11)
