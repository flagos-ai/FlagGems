---
title: 后端特化与代码复用
weight: 45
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

# 后端特化与代码复用

FlagGems 允许为优化性能或适配硬件约束而提供后端特化实现，但特化应只保留必要的差异。
不要因为修改少量调优参数、启动配置或分支，就复制整份公版算子。
公版中的问题修复应尽可能让各后端共同受益，避免多份重复实现逐渐失去同步。

本文针对已有后端的算子优化；新增后端和架构目录的注册方式见[添加一种新的后端](backend.md)。

## 1. 特化的基本要求

- 位于 `src/flag_gems/ops/` 等公共目录的公版实现，必须能在 NVIDIA Ampere（如 A100）上使用官方上游 Triton 编译器运行。
  厂商专有接口、编译选项和硬件路径应放在 `src/flag_gems/runtime/backend/_<vendor>/` 下。
- 特化实现必须保持被替换算子的接口与语义，包括 dtype、shape、stride、返回值以及原地和 `out` 行为。
  仅针对部分输入优化时，应明确适用条件，其余输入回退到兼容的公版或同后端实现。
- Host 函数负责参数处理、分配输出和启动设备 kernel，不得调用 PyTorch 计算算子作为实现或回退。
  可以使用 `torch.empty_like` 等分配/初始化接口，也可以组合其他 FlagGems 算子。
- 所有算子改动（包括仅调整调优配置）都需要经过精度验证和性能测试，并明确说明硬件约束或性能瓶颈、适用输入范围以及特化的必要性。

## 2. 优先选择改动最少的方式

| 差异 | 推荐方式 |
| --- | --- |
| 仅 tile 大小、warp 数或流水级数不同 | 配置后端专有的 `tune_configs.yaml`，继续使用公版 kernel |
| 启动网格、参数选择或少数输入路径不同 | 编写薄封装，import 公版函数或 kernel |
| 同后端多个算子存在相同计算步骤 | import 同后端已有实现，或提取共享 helper |
| 算法、数据布局或硬件指令有实质差异 | 添加必要的专有 kernel，继续复用可共享的 host 逻辑和辅助函数 |

如果现有公版函数不方便复用，应先考虑提取公共 helper，或增加保持默认行为不变的参数、启动回调等扩展点。
公共层不能反向依赖厂商模块，也不应为每个厂商堆叠特殊分支。
只有计算流程确实无法共享时，才维护独立的 kernel，并说明原因。

## 3. 通过 YAML 调优复用公版 kernel

后端调优文件的标准路径为：

```text
src/flag_gems/runtime/backend/_<vendor>/tune_configs.yaml
```

已注册架构目录也可以包含自己的 `tune_configs.yaml`，例如
`src/flag_gems/runtime/backend/_amd/rdna4/tune_configs.yaml`。
[`TunedConfigLoader`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/runtime/configs_loader.py)
按配置 key 依次查找：**架构特化配置 → 厂商配置 → 默认 NVIDIA 配置**。
找到 key 后使用该层的整个配置列表，并不是逐字段合并；未定义的 key 才继续向下一层查找。
因此只需维护有差异的配置项，不必复制整份默认 YAML。

配置 key 必须与 kernel 中 `runtime.get_tuned_config(...)` 的参数一致，不一定等于算子名。
例如，公版 [`softmax.py`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/ops/softmax.py)
的反向 kernel 使用 `softmax_inner` 和 `softmax_non_inner`。
[`_amd/tune_configs.yaml`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/runtime/backend/_amd/tune_configs.yaml)
中也有这两个 key。下面展示可放入后端文件的配置格式，参数仅为示意，需在目标设备验证：

```yaml
softmax_inner:
  - META:
      TILE_N: 128
    num_warps: 4
    num_stages: 2
  - META:
      TILE_N: 256
    num_warps: 4
    num_stages: 2
```

`META` 中的名称必须与对应 kernel 的元参数匹配，`num_warps`、`num_stages` 等属于启动配置。
只有通过 `runtime.get_tuned_config(...)` 读取参数的 kernel 才会受该 YAML 影响；kernel 内硬编码的配置不会自动被替换。
仅调整 YAML 时，无需新增 Python 算子实现或重复导出公版函数。

对于更复杂的候选空间，也可以在后端目录维护专有 YAML 并显式加载。
例如 MetaX 的 [`baddbmm.py`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/runtime/backend/_metax/ops/baddbmm.py)
通过 `EXPAND_CONFIG_FILENAME` 指向同后端的 `baddbmm_metax_expand.yaml`。
自定义文件需要对应的加载逻辑，不能仅靠放入目录就生效。

## 4. import 公版函数，只保留必要差异

Ascend 的 [`ops/convolution.py`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/runtime/backend/_ascend/ops/convolution.py)
复用了公版卷积的 host 实现和 Triton kernel：

```python
from flag_gems.ops.convolution import _conv_kernel, _convolution_impl
```

该后端为设备的 grid 限制实现 `_make_launcher(grid)`，通过
`_convolution_impl(..., make_launcher=_make_launcher)` 注入启动方式。
较小网格直接启动公版 `_conv_kernel`；较大网格分批启动，并传入 `tile_start`。
这样既适配了硬件限制，也无需复制卷积计算、参数处理和输出分配逻辑。

公版中的私有 helper 也可以在仓库内部复用，但修改其签名时必须检查所有后端调用方。
优先从具体模块导入，并使用清晰的别名区分公版与特化函数。
需要回退公版时，应直接调用所导入的公版函数，避免经由已被覆盖的 `flag_gems.<op>` 再次进入特化函数而导致无限递归。
注意导入顺序，避免循环依赖。

## 5. import 同后端其他算子的实现

同一后端的不同算子可以共享 kernel、host helper 和调优逻辑。
例如 MetaX 的 [`ops/baddbmm.py`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/runtime/backend/_metax/ops/baddbmm.py)
从 `_metax.ops.addmm` 导入 `_affine_gemm`、`_affine_matmul`、`_affine_vector`、
`_AffineTuner` 等实现，复用同后端 `addmm` 的计算与调优逻辑。
这类复用应优先于在 `baddbmm.py` 中复制一套相似实现。

当共享逻辑已被多个算子使用，且放在其中一个算子模块中容易形成循环依赖时，
可将其提取到该后端的公共辅助模块，再由各算子导入。
保持依赖方向清晰；公共代码不要导入后端，某个厂商的实现也不应无条件依赖另一厂商的软件栈。

## 6. 导出与验证

将专有实现放在后端的 `ops/<op_name>.py`（架构特化则放在 `<arch>/ops/<op_name>.py`；若涉及 `flag_gems.deprecated` 中保留的向后兼容算子，则放在后端的 `deprecated/` 目录，新增 vLLM 相关算子应提交至 [FlagGems-vllm](https://github.com/flagos-ai/FlagGems-vllm)），
在该目录的 `__init__.py` 中导入要覆盖的入口，并维护按字母排序的 `__all__`。
例如，已有的 `convolution` 特化入口可以这样导出：

```python
from .convolution import convolution

__all__ = ["convolution"]
```

只导出算子入口，不要把复用的内部 helper 加入 `__all__`。
运行时会应用厂商和架构覆盖，未覆盖的入口继续使用公版。
仅替换已有算子实现时复用原有 ATen 映射与算子元数据；新增公共入口时，
还需按[贡献概述](overview.md)补齐注册、元数据、测试和 benchmark。

提交前请完成以下验证：

1. 在目标后端对照 CPU/native ATen 验证精度，覆盖优化路径和回退路径，
   包括适用的 dtype、边界 shape、非连续输入、原地或 `out` 变体。
2. 在相同设备、输入和测试设置下比较修改前后性能，记录硬件型号、软件环境、
   shape、dtype、延迟和加速比，并检查非目标输入是否退化。
3. 修改公共 helper 时验证受影响的公版与后端调用方，确保公版仍满足 A100 与上游 Triton 的运行要求。
4. 运行适用的静态检查（如 `tools/ci_checks/` 下的 `check_no_torch_fallback.py`、`check_backend_imports.py`、`check_init_exports.py` 和元数据检查等），以及 `pre-commit run --all-files`。

测试前按[设备可见性说明](device-visibility.md)隔离共享设备。
例如，仅调优 softmax 时可使用仓库已有的精度与性能测试（以下为 NVIDIA 示例，其他后端更换可见性变量）：

```shell
CUDA_VISIBLE_DEVICES=0 pytest tests/test_softmax.py --ref cpu
CUDA_VISIBLE_DEVICES=0 pytest benchmark/test_softmax.py -s
pre-commit run --all-files
```

在 PR 中说明复用了哪些公版或同后端实现、保留了哪些差异，并附上精度和性能结果，方便评审判断特化的必要性。
