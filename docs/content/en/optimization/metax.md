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

# MetaX GPU Backend Optimization Guide

Triton kernels execute on MetaX GPUs through the MACA (MetaX Accelerated Computing Architecture) compiler pipeline. While MACA is CUDA-compatible at the API level, its physical execution model differs substantially from NVIDIA: a 64-lane warp, a distinct on-chip memory layout per Accelerated Processor (AP), and a streaming-only L1 cache. These differences require deliberate optimization strategies in tiling, occupancy planning, and memory access patterns.

This guide documents the MetaX C-series AP architecture — the execution unit that corresponds directly to a CUDA Streaming Multiprocessor (SM) — and provides actionable tuning guidance for Triton kernels.

## 1. AP Hardware Resources

MetaX C-series GPUs expose a set of Accelerated Processors (APs), each equivalent to a CUDA SM. The table below summarises the confirmed hardware limits per AP.

### 1.1 Execution & Occupancy Limits

| Resource | MetaX C-Series Specification | Impact on Occupancy |
| :------- | :--------------------------- | :------------------ |
| **Threads per warp** | 64 | Never assume 32-lane width; two 32-lane transactions per warp access to shared memory. |
| **Max warps per AP** | 32 (= 2048 threads) | Hard ceiling on concurrent parallelism per AP. |
| **Max blocks per AP** | 32 | Limits how many `tl.program_id` tiles reside simultaneously. |
| **Max threads per block** | 1024 | Hardware ceiling; `num_warps = 16` (16 × 64 = 1024 threads) fills a block. |
| **Max vector regs per thread (MTREG)** | 256 × 32-bit | Allocation depends on block size: a 512-thread block allows up to 156 MTREGs/thread; a 1024-thread block allows up to 128 MTREGs/thread. |

> [!IMPORTANT]
> The hardware limit for threads per block is **1024**, not 512. The FlagGems MetaX heuristics conservatively cap `num_warps` at 8 (512 threads) for many ops — this is a software choice to leave headroom for occupancy, not a hardware constraint.

Querying the AP count at runtime:

```python
import torch

props = torch.cuda.get_device_properties(torch.cuda.current_device())
num_aps   = props.multi_processor_count   # AP count (varies by SKU)
warp_size = props.warp_size               # 64 on MetaX C-series
```

Occupancy is defined as:

$$\text{Occupancy} = \frac{\text{Static Active Warps per AP}}{\text{Max Warps per AP (32)}}$$

Use `--resource-usage` at compile time to see register consumption per thread and calculate the maximum static active warp count.

### 1.2 On-Chip Memory per AP

Each AP contains the following on-chip memories. These are **fixed-size physical resources**; exceeding them causes register spill or compilation failure.

| Memory Space | Capacity | Description |
| :----------- | :------- | :---------- |
| **MTREG** (Multi-Thread Register File) | 512 KiB (2048 × 64 × 4 B) | Vector register file, partitioned across all resident warps. |
| **STREG** (Single-Thread Register File) | ≈ 3.2 KiB (800 × 4 B) | Scalar register file, shared across all threads on the AP. |
| **Shared Memory** | 64 KiB | Low-latency explicit exchange between threads in a block. 32 banks × 4 B wide; serves one warp per cycle. |
| **VL1 Cache** (Vector L1) | 32 KiB | **Streaming cache only — no cache-hit path.** Acts as a coalescing buffer; memory accesses are coalesced at the VL1 level before reaching L2. |
| **L1 Constant Cache** | 8 KiB | Scalar (read-only) path for broadcast constants. |

> [!WARNING]
> The VL1 is a **streaming cache with no data reuse benefit**. Temporal locality within an AP does not reduce HBM traffic through L1. All reuse must be captured through L2 or Shared Memory.

### 1.3 Register Budget vs. Block Size

The MTREG pool (512 KiB per AP) is split across all resident warps. Increasing block size reduces the per-thread register budget:

| Block Size (threads) | Max MTREGs per Thread |
| :------------------- | :-------------------- |
| 512 | 156 |
| 1024 | 128 |

When a kernel exceeds the available MTREGs, the compiler spills to private memory (a slow DRAM-backed scratch space). To diagnose, compile with `--resource-usage` and look for "private memory" allocations.

> [!TIP]
> Arrays and structs allocated inside kernel functions default to private memory. The compiler attempts to promote them to registers, but fails when: (1) an indirect (runtime-computed) index is used for access, or (2) the variable is passed to a non-inlined function. Eliminate private memory spill by using compile-time-constant indices and marking helper functions `__forceinline__`.

## 2. Chip-Level Memory Hierarchy

The table below summarizes the capacity and bandwidth figures across the MetaX C-series memory hierarchy from MetaX hardware documentation.

| Level | Capacity | Bandwidth / Latency |
| :---- | :------- | :------------------ |
| **Global Memory (HBM)** | 64 GiB | 1843 GB/s DRAM→L2 (half-duplex) |
| **L2 Cache** | 8 MiB (chip-wide, all APs share) | 4096 B/cycle L2↔L1 (full-duplex); low measured hit/miss latency compared to comparable data-center GPUs |
| **Shared Memory** | 64 KiB per AP | 128 B/cycle Shared↔MTREG |
| **VL1 Cache** | 32 KiB per AP (streaming) | 64 B/cycle VL1↔MTREG |
| **L1 Constant Cache** | 8 KiB per AP | 64 B/cycle STREG path |

The 8 MiB L2 is **shared across all APs on the chip**; every AP routes its global memory requests through L2 to HBM.

### 2.1 Partial Write and HBM ECC

When HBM ECC is enabled and a kernel writes to global or private memory without aligning to a 64-byte boundary — or without filling a complete 64-byte line — the HBM controller must perform a **Read-Modify-Write** (RMW). This serialises write requests, drastically reducing write bandwidth. Mitigation options:

- Coalesce stores so each warp writes full, 64-byte-aligned cache lines.
- Prefetch into shared memory and scatter from there if the original access pattern is non-contiguous.
- If numerically safe, disable ECC with `maca-smi` on dedicated training nodes.

## 3. Shared Memory Bank Conflict

MetaX C-series shared memory has **32 banks, each 4 bytes wide**. The hardware serves **one warp per cycle**. Because each warp is 64 lanes, a single warp access is split into **two 32-lane transactions**. If two or more threads in the same 32-lane half-transaction target the same bank, the access serialises into multiple cycles.

The conflict-free layout rule is identical to CUDA: threads within each 32-lane half must map to 32 distinct banks. The `swizzle` technique — `index = row × n + (col ⊕ (row mod n))` — redistributes addresses to eliminate conflicts while keeping data logically in place.

```python
# Triton: pad an extra column along the fast-varying dimension to stagger bank mapping
out_shared = tl.allocate_shared(shape=(block_y, block_x + 1), dtype=tl.float32)
```

## 4. GEMM Tiling & Pipeline Configuration

FlagGems's MetaX MM operator (`src/flag_gems/runtime/backend/_metax/`) exposes three pipeline modes and two scenario hints that map directly to MACA compiler code-generation paths.

### 4.1 Pipeline Modes

| `pipeline` Value | Description | When to Use |
| :--------------- | :---------- | :---------- |
| `"basic"` | Synchronous shared-memory prefetch | Default for most shapes; lowest register pressure. |
| `"cpasync"` | Asynchronous copy pipeline | Large tiles (BK ≥ 64) where memory latency dominates; use with `num_stages ≥ 2`. |
| `"null"` | No prefetch; direct global loads | Very small M/N where pipeline overhead dominates. |

### 4.2 Scenario Hints

| `scenario` Value | Effect |
| :--------------- | :----- |
| `""` | Default path. |
| `"reduceSmemUsage"` | Reduces shared-memory footprint; use when BM=BN=256 tiles exhaust per-AP shared memory. |
| `"unprefetch"` | Disables software prefetch for shapes where full pipeline stages are unnecessary. |

### 4.3 MMA Instruction Shapes and Thread-Value Mapping

MetaX C-series GPUs expose matrix multiply-accumulate instructions through the `mctlass` library under the naming scheme `MACA_{M}x{N}x{K}_{D}{A}{B}{C}`, where M/N/K are tile dimensions in elements and D/A/B/C are accumulator, left operand, right operand, and output types respectively. The following atoms are confirmed available on C-series hardware:

| Atom Name | M | N | K | A Type | B Type | C/D Type | Triton dtype |
| :-------- | :-: | :-: | :-: | :----: | :----: | :------: | :----------- |
| `MACA_16x16x16_F32F16F16F32` | 16 | 16 | 16 | FP16 | FP16 | FP32 | `tl.float16` |
| `MACA_16x16x16_F32BF16BF16F32` | 16 | 16 | 16 | BF16 | BF16 | FP32 | `tl.bfloat16` |
| `MACA_16x16x32_F32F16F16F32` | 16 | 16 | 32 | FP16 | FP16 | FP32 | — (double-K variant) |
| `MACA_16x16x32_F32BF16BF16F32` | 16 | 16 | 32 | BF16 | BF16 | FP32 | — (double-K variant) |
| `MACA_16x16x32_I32I8I8I32` | 16 | 16 | 32 | INT8 | INT8 | INT32 | `tl.int8` |

The MACA C++ low-level builtins for the base FP16/BF16 atoms are:
- `__builtin_mxc_mma_16x16x16f16(a, b, c)` — FP16 input, FP32 accumulate
- `__builtin_mxc_mma_16x16x16bf16(a, b, c)` — BF16 input, FP32 accumulate

**Thread-Value (TV) mapping for a single 16×16×16 atom.** Each atom uses one full warp (64 threads). The 16×16 = 256 C elements are distributed as **4 FP32 values per thread**:

| Thread lane T | Owned C rows | Owned C column |
| :------------ | :----------- | :------------- |
| 0–15 | 0, 1, 2, 3 | T % 16 |
| 16–31 | 4, 5, 6, 7 | T % 16 |
| 32–47 | 8, 9, 10, 11 | T % 16 |
| 48–63 | 12, 13, 14, 15 | T % 16 |

Concisely: thread T holds rows `{(T/16)*4, (T/16)*4+1, (T/16)*4+2, (T/16)*4+3}` at column `T%16`. For multi-atom tiles the N-dimension is extended by tiling atoms along N; thread T's column extends to `T%16 + atom_n_idx*16`.

**TV diagram — which thread owns each element of the 16×16 C accumulator:**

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

Each thread holds 4 consecutive rows in a single column: the column is `T%16`, the row group is `T/16`. The 4 values per thread form a contiguous vector in the M-dimension, so writing back to shared memory requires no extra shuffles when the store stride matches this layout.

**Triton usage.** `tl.dot(a, b)` maps to these atoms automatically. Two flags affect which path is taken:

```python
# BF16 input → FP32 accumulate (MACA_16x16x16_F32BF16BF16F32)
c = tl.dot(a, b)

# allow_tf32=True routes FP32 inputs through the hardware TF32 path.
# Without it, FP32 dot is a 3-pass simulation with much lower throughput.
c = tl.dot(a, b, allow_tf32=True)
```

> [!TIP]
> BF16 MMA delivers substantially higher FLOP/s than the FP32 simulation path on C-series. For compute-bound kernels, use BF16 inputs with FP32 accumulation, or enable `allow_tf32=True` for FP32 inputs. Exact peak TFLOP/s for C550 should be measured on target hardware.

### 4.4 Representative Tile Configurations

Starting points derived from the MetaX MM tuning search space in `src/flag_gems/runtime/backend/_metax/mm_metax_expand.yaml`:

| Shape Class | BM | BN | BK | `num_warps` | `num_stages` | `pipeline` | `GROUP_M` |
| :---------- | :- | :- | :- | :---------- | :----------- | :--------- | :-------- |
| Dense square (large) | 128 | 128 | 128 | 4 | 4 | `cpasync` | 8 |
| Dense square (medium) | 64 | 64 | 64 | 8 | 3 | `basic` | 1 |
| Tall-thin (inference) | 16 | 64 | 32 | 2 | 4 | `basic` | 8 |
| Wide-short | 256 | 256 | 32 | 8 | 2 | `cpasync` | 8 |
| Small-batch | 32 | 32 | 64 | 2 | 2 | `basic` | 1 |

> [!TIP]
> `GROUP_M = 8` is a good default for square matrices — it groups 8 consecutive M-tiles to reuse the corresponding B-slice in the 8 MiB L2. For highly rectangular shapes (large N, small M), `GROUP_M = 1` avoids wasted L2 pressure.

### 4.5 Grouped Scheduling for L2 Reuse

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

## 5. Packed FP32 Vector Operations

MetaX C-series supports **packed FP32 vector instructions** (`v_pk_fma_f32` equivalent), which process two independent FP32 operations per lane per cycle — giving 2× the throughput of scalar FP32 for independent accumulation chains. This is analogous to, though architecturally distinct from, NVIDIA's FMA throughput on CUDA cores.

For Triton kernels this benefit is captured automatically when the compiler sees two independent FP32 chains. It does **not** reduce memory traffic, so bandwidth-bound kernels will not see proportional improvement.

## 6. `num_warps` Heuristics

FlagGems derives `num_warps` from tile size and operation type. The table below summarises the dominant rules in `heuristics_config_utils.py`. The effective ceiling of **8 warps (512 threads)** used in most heuristics is a **conservative software default**, not the hardware limit (which is 1024 threads / 16 warps per block).

| Operation Class | Tile Condition | `num_warps` |
| :-------------- | :------------- | :---------- |
| Elementwise (generic) | Any | 8 |
| Softmax / Mean (inner) | tile < 2048 | 4 |
| Softmax / Mean (inner) | tile ≥ 2048 | 8 |
| Softmax / ArgMax (non-inner) | tile < 512 | 1 or 4 |
| Softmax / ArgMax (non-inner) | tile ≥ 512 | 8 |
| Dropout / Rand / Randn | N ≤ 512 | 4 |
| Dropout / Rand / Randn | N > 512 | 8 |
| BatchNorm | BLOCK_M × BLOCK_N ≤ 4096 | derived |

The heuristic helper reads `512 // warp_size` to cap `num_warps`, yielding 8 on C-series GPUs such as the C550 (`warp_size=64`). Kernels that require more concurrency for latency hiding can use up to 16 warps (1024 threads), subject to register and shared-memory budget.

## 7. Global Memory Coalescing

Memory accesses on MetaX are coalesced at the VL1 level on a cache-line granularity. Because VL1 is a streaming cache with no reuse benefit, **every warp access that is not coalesced wastes bandwidth proportionally**. Specifically:

- Prefer Structure-of-Arrays (SoA) over Array-of-Structures (AoS) layouts so consecutive threads read consecutive memory locations.
- Strides that are powers of two can cause L2 bank hot-spots — where multiple APs hash to the same L2 slice — degrading effective bandwidth. If a strided access is unavoidable, add a small non-power-of-two offset to distribute load across L2 slices.
- Partial writes (non-64-byte-aligned) trigger ECC RMW; see Section 2.1.

## 8. Latency Hiding

The latency-hiding condition for a MetaX AP is:

$$\text{Required Active Warps} \geq \lceil L / T_e \rceil$$

where $L$ is the memory or instruction latency in cycles and $T_e$ is the execution time per instruction. Too few active warps leaves execution units idle; too many causes resource contention (register pressure, shared-memory exhaustion) and instruction stalls. The practical target is enough resident blocks that at least one warp is always ready to issue.

For typical global-memory latency (~300–360 cycles measured on the L2 miss curve) and a 1-cycle compute issue rate, hiding latency purely via warp switching would exceed the AP's 32-warp hardware limit. In practice, combine **high warp occupancy** (launching smaller blocks with modest register/shared-memory footprints so more blocks reside per AP) with **instruction-level parallelism (ILP)** and multiple in-flight memory requests per warp (e.g., software pipelining / `cpasync`) so that at least one warp is always ready to issue.

## 9. Common Pitfalls & Troubleshooting

| Issue | Diagnosis & Mitigation |
| :---- | :--------------------- |
| **Low occupancy despite small `num_warps`** | Check register spill: compile with `--resource-usage`; eliminate dynamic-index local arrays and non-inlined functions that force private memory. |
| **Low throughput on small-M GEMM** | Try `pipeline="null"` or `num_stages=2` with `pipeline="basic"`. Pipeline overhead dominates when M < 32. |
| **Shared-memory exhaustion on large tiles (BM=BN=256)** | Add `scenario="reduceSmemUsage"` or reduce BK. |
| **Bank conflict in shared memory** | Align allocations so threads in each 32-lane half-warp map to 32 distinct banks. Use column padding (+1 element) or the swizzle formula `index = row × n + (col ⊕ (row mod n))`. |
| **Write bandwidth collapse (Partial Write)** | Align stores to 64-byte boundaries. Stage through shared memory if the scatter pattern is unavoidable. Consider disabling ECC on dedicated training nodes. |
| **L2 bandwidth lower than expected** | Avoid strides that are exact powers of two multiplied by the cache-line size; add a small non-power-of-two offset to spread accesses across L2 slices. |
| **Warp reduction uses wrong lane count** | Decide whether the algorithm needs a 32-lane or 64-lane scope; use `thread_idx % 32` for half-warp or `thread_idx % warp_size` for full-warp reduction accordingly. |

## 10. Recommended Optimization Workflow

1. **Profile baseline**: Measure latency on representative shapes using `triton.testing.do_bench`. Identify whether the kernel is memory-bandwidth-bound, compute-bound, or latency-bound using the limiter hierarchy: memory → compute → latency.
2. **Choose a tile starting point**: Use the table in Section 4.3 for GEMM. For elementwise ops start with `BLOCK_SIZE=512, num_warps=8`.
3. **Budget registers**: Confirm `num_warps × warp_size × regs_per_thread ≤ MTREG pool (512 KiB)`. For a 512-thread block each thread can use at most 156 MTREGs; for 1024 threads, 128 MTREGs.
4. **Tune pipeline and scenario**: For GEMM, sweep `pipeline ∈ {basic, cpasync}` and `num_stages ∈ {2, 3, 4}` via LibTuner.
5. **Apply grouped scheduling**: For square matrices use `GROUP_M=8`; tune it alongside BM/BN/BK to maximise the 8 MiB L2 reuse.
6. **Fix coalescing and bank conflicts**: Inspect access patterns for stride issues; apply shared-memory padding or swizzle as needed.
7. **Validate numerics**: After every tile-size change re-run the accuracy suite (`pytest tests/test_<op_id>.py --ref cpu`).

## 11. References

- [沐曦通用GPU MXMACA C++编程指南](https://developer.metax-tech.com/api/client/document/preview/1293/index.html)
- [沐曦通用GPU MXMACA 编译器内建函数编程指南](https://developer.metax-tech.com/api/client/document/preview/1395/index.html)
- [沐曦通用GPU运行时API编程指南](https://developer.metax-tech.com/api/client/document/preview/1289/index.html)
- [沐曦通用GPU mcTracer用户手册](https://developer.metax-tech.com/api/client/document/preview/%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E5%B7%A5%E5%85%B7/mcTracer%E4%BD%BF%E7%94%A8%E6%89%8B%E5%86%8C/MXC500/3.9.1/index.html#)
- [沐曦通用GPU mcTriton用户指南](https://developer.metax-tech.com/api/client/document/preview/1329/index.html#)
- [沐曦通用GPU mcProfiler用户手册](https://developer.metax-tech.com/api/client/document/preview/%E6%80%A7%E8%83%BD%E6%B5%8B%E8%AF%95%E5%8F%8A%E5%88%86%E6%9E%90%E5%B7%A5%E5%85%B7/mcProfiler%E4%BD%BF%E7%94%A8%E6%89%8B%E5%86%8C/MXC500/3.9.1/index.html)
- [沐曦通用GPU mxcc编译器用户指南](https://developer.metax-tech.com/api/client/document/preview/1101/index.html#)
- [曦云系列通用GPU mxvs测试工具套件使用手册](https://developer.metax-tech.com/api/client/document/preview/996/index.html#)
- [GitHub - QingCheng-AI/muxi_native_layout_kernels](https://github.com/QingCheng-AI/muxi_native_layout_kernels)
- [11.国产GPU核心架构与硬件加速指令对比解析-MetaX-C系列概览与编程模型·线程层级与SIMT_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV182Ko6fE9A/?spm_id_from=333.788.videopod.episodes&p=11)
