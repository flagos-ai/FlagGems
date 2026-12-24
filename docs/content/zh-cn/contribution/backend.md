---
title: 添加一种新的后端
weight: 40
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

# 添加一种新的后端

## 1. 介绍

*FlagGems* 项目所提供的 `flag_gems` 加速算子库支持多种不同的硬件后端。
如果您是芯片厂商，希望为自己的硬件贡献特定后端的优化实现，
可以参考本文档将优化集成到 *FlagGems* 中。
已有后端的算子优化与复用要求，请参阅[后端特化与代码复用](backend-specialization.md)。

## 2. 创建后端目录

所有针对具体厂商作了优化的代码都保存在 `src/flag_gems/runtime/backend` 目录之下。
作为起始的第一步，您可以在这个目录下面创建一个新的文件夹，用于区分自己与其他厂商。
请遵守目录的命名约定，格式为 `<_厂商名>`。
例如，所有针对 NVIDIA 所定制的代码都位于目录 `src/flag_gems/runtime/backend/_nvidia`
下面。

## 3. 初始化后端目录

您需要在新建的后端目录下创建一些必要的文件，包括但不限于 `__init__.py` 文件、
`heuristics_config_utils.py` 文件、`tune_configs.yaml` 文件；
此外还需要创建一个名为 `ops` 的文件夹。
下面的例子展示了期望的目录结构布局：

```none
├── __init__.py
├── heuristics_config_utils.py
├── ops
│   ├── __init__.py
│   ├── add.py
│   └── gelu.py
│   `── (other operators ...)
└── tune_configs.yaml
```

### 3.1 关于 `__init__.py` 文件

创建 `__init__.py` 文件的一种简单方式是从现有的厂商目录下复制一份
（比如 `src/flag_gems/runtime/backend/_nvidia/__init__.py`）。
创建了 `__init__.py` 文件之后，您所需要执行的**唯一更改**是配置
`VendorDescriptor` 类的属性。

```python
vendor_info = VendorDescriptor(
    vendor_name="<您要使用的厂商名称>",
    device_name="<设备名称>",
    device_query_cmd="<用来查询硬件信息的命令>"
)
```

`VendorDescriptor` 类的主要属性如下：

- `vendor_name`：按自己需要选择的厂商名字，例如 `nvidia`；
- `device_name`：您的加速器设备的名称，例如 `cuda`；
- `device_query_cmd`：用来检查节点上硬件设备状态的命令，例如 `nvidia-smi`；
- `dispatch_key`：这是一个可选的属性，用来将算子注册到 PyTorch 框架中的
  `torch.library.Library`，例如 `PrivateUse1`。

### 3.2 `heuristics_config_utils.py` 文件

您可以在 `heuristics_config_utils.py` 文件中配置 `triton.heuristics` 相关参数。
您可以参照 `src/flag_gems/runtime/backend/_nvidia/heuristics_config_utils.py`
的内容根据自己的设备特点定制参数。

### 3.3 `tune_configs.yaml` 文件

在 `tune_configs.yaml` 文件中，您可以定制 `triton.autotune` 相关的参数。
不出意外，您可以参照 `src/flag_gems/runtime/backend/_nvidia/tune_configs.yaml`
的内容完成配置。

### 3.4 `ops` 目录

目录 `ops` 用来存放厂商定制的算子实现代码。
例如，如果您希望为自己的设备创建一个定制的 `add` 算子，您应该将算子的实现代码放在
`ops/add.py` 文件中。创建这个文件之后，您还需要相应更新 `ops/__init__.py` 文件
（如下例所展示的那样）。`ops/__init__.py` 文件中的 `__all__` 列表可以确保您为
`add` 和 `gelu` 所给出的实现能够从外部的包中访问到。

```python
from .add import add
from .gelu import gelu

__all__= ["add", "gelu"]
```

## 4. 在仓库各处注册后端

创建后端目录只是工作的一部分。新后端还需要在其他几处完成注册，
运行时才能检测到它，CI 才能测试它，包管理器才能安装正确的依赖。

### 4.1 `src/flag_gems/runtime/common.py` — 厂商枚举与快速检测映射

在 `vendors` 枚举中添加新厂商，并在 `_VENDOR_TORCH_ATTR` 中注册其 torch 属性
（如果该厂商的 torch 扩展在 `torch` 模块上暴露了唯一属性）：

```python
# vendors 枚举 —— 赋予下一个可用整数
class vendors(Enum):
    ...
    EVAS = 18   # 新条目

# _VENDOR_TORCH_ATTR —— 映射厂商名到用于快速检测的 torch.<attr>
_VENDOR_TORCH_ATTR = {
    ...
    "evas": "lpu",   # torch.lpu 存在则判定为该厂商
}
```

如果厂商不暴露 torch 属性，则省略 `_VENDOR_TORCH_ATTR` 条目；运行时会回落到
执行 `device_query_cmd`（见第 3.1 节）来完成检测。

### 4.2 `src/flag_gems/runtime/backend/__init__.py` — `torch.backends` 排除列表

`set_torch_backend_device_fn()` 会尝试导入 `torch.backends.<device_name>`。
如果该模块不存在，需要将 `device_name` 加入排除元组以避免 `ImportError`：

```python
if _state.device_name in (
    "musa", "aipu", "npu", "txda", "raisa", "ptpu", "gcu", "ifwa",
    "lpu",   # 若 torch.backends.<device_name> 不存在，在此添加
):
    _state.torch_device_fn_device = None
```

如果 `torch.backends.<your_device_name>` 是合法的可导入模块，则跳过此步骤。

### 4.3 `src/flag_gems/backends.yaml` — 依赖声明

添加一个后端条目，声明 Python 版本、Triton 或 FlagTree 编译器、环境变量以及
Python 包依赖：

```yaml
backends:
  evas-epoch100:
    python: "3.10"
    flagtree: flagtree==0.7.0+evas3.6
    env:
      FLAGTREE_BACKEND: evas
      GEMS_VENDOR: evas          # 在无法通过 torch 属性或命令自动检测时强制指定厂商
      GLIBC_TUNABLES: glibc.rtld.optional_static_tls=262144
    deps:
      - numpy==1.26.4
      - torch==2.11.0+cpu
      - torch_lpu==2.11.0+tag.cxx11.abi
```

在 `env:` 中设置 `GEMS_VENDOR` 是当厂商无法通过 torch 属性或 `device_query_cmd`
自动检测时的推荐兜底方案。

### 4.4 `pyproject.toml` — 可选依赖组

`[project.optional-dependencies]` 段由 `backends.yaml` 自动生成。
更新 `backends.yaml` 后，执行以下命令重新生成：

```bash
python tools/ci_checks/gen_pyproject_deps.py
```

生成的条目与 `backends.yaml` 中的 `deps:` 列表对应：

```toml
evas-epoch100 = [
    "numpy==1.26.4",
    "torch==2.11.0+cpu",
    "torch_lpu==2.11.0+tag.cxx11.abi",
    "flagtree==0.7.0+evas3.6",
]
```

### 4.5 `.github/backends.json` — CI 运行器配置

添加一个条目，让 CI 系统知道该后端使用哪个 runner 标签、命令别名和 PR 标签：

```json
{
  "backend": "evas-epoch100",
  "vendor": "evas",
  "runner_label": "evas",
  "command_aliases": ["evas"],
  "label": "vendor/EVAS",
  "gpu_check": "tools/gpu_check_evas.sh",
  "enabled": false
}
```

在 CI 中尚无可用的硬件 runner 时，将 `"enabled"` 设为 `false`；
runner 就绪后改为 `true`。对于容器化 runner，参照现有条目（如 `hygon-dtk2604`）
设置 `"containerized": true` 并添加 `"container"` 块。

`daily.yaml`、`unittest.yaml` 和 `command.yaml` 统一通过
`backend-test-matrix.yaml` 解析该配置，再由 `backend-test.yaml` 执行单个后端测试。
命令别名默认使用 `runner_label`；需要选择其他实际 runner 时，添加
`"command_runners": {"别名": "runner标签"}`。新增容器厂商还需在
`.github/scripts/backend-setup.sh` 中补充依赖安装分支，详见
[共享后端测试](../cicd/backend-testing.md)。

条目也可以只保存容器配置。例如 `nvidia-a100` 设置了 `"enabled": false` 且没有
`label`，因此不会成为 `backend-tests` 的测试目标。共享的 `triton-test.yaml`
工作流会读取它的 `container` 块（`runs_on_default`、`image`、`options`）来运行
`triton-test` 作业。

### 4.6 `.github/labeler.yml` — PR 标签规则

添加标签规则，使触碰新后端目录的 PR 自动打上对应标签：

```yaml
vendor/EVAS:
  - changed-files:
      - any-glob-to-any-file:
          - 'src/flag_gems/runtime/backend/_evas/**'
```

## 5. 在同一后端中支持多种设备型号

一个厂商后端可以通过**架构特化目录（arch-specialization directory）**来支持多个世代的
GPU。运行时会自动检测当前设备的架构并加载对应的子目录；没有特化实现的算子会回落到
共享的 `ops/` 层。

### 5.1 架构识别的工作方式

FlagGems 初始化时，`BackendArchEvent.get_arch()` 会将当前设备解析为 `ARCH_MAP` 中的
一个条目。查找按以下候选 key 依次进行（从最具体到最宽泛）：

1. 去掉特性后缀的 `gcnArchName`，例如从 `"gfx938:sramecc+:xnack-"` 中取出
   `"gfx938"`（AMD/Hygon 设备会暴露这个属性）。
2. `torch.cuda.get_device_properties` 返回的 `"{major}.{minor}"`，例如 `"9.0"`。
3. 单独的 `"{major}"`，例如 `"9"`（NVIDIA 后端用它覆盖一整个世代）。

第一个出现在 `ARCH_MAP` 中的 key 生效。如果都不匹配，则跳过架构特化层，
只使用共享的 `ops/` 中的实现。

### 5.2 注册新的设备型号

在后端 `__init__.py` 的 `ARCH_MAP` 中添加一个条目。key 是架构识别字符串
（见上文），value 是要加载的子目录的名称。

```python
# _<vendor>/__init__.py

# 将架构识别 key 映射到对应的特化目录名。
# 两个 key 指向不同目录；若想让两个型号共用一个目录，将 value 设为相同值即可。
ARCH_MAP = {
    "gfx936": "gfx936",   # bw1000
    "gfx938": "gfx938",   # bw1100
}
```

### 5.3 目录结构

在 `ops/` 旁边创建架构子目录：

```none
_<vendor>/
├── __init__.py               # 定义 ARCH_MAP
├── ops/                      # 共享实现（所有设备）
│   ├── __init__.py
│   └── add.py
├── gfx936/                   # 设备型号 A 的特化实现
│   ├── __init__.py
│   └── ops/
│       ├── __init__.py
│       └── flash_attention_backward.py
└── gfx938/                   # 设备型号 B 的特化实现
    ├── __init__.py
    └── ops/
        └── __init__.py       # 暂无 gfx938 专属算子时保持为空
```

架构层的两个 `__init__.py` 文件一开始可以是空文件（或只包含 license 头）。
架构目录内的 `ops/__init__.py` 只导出覆盖或扩展共享层的函数：

```python
# gfx936/ops/__init__.py —— 只导出需要覆盖共享层的函数
from .flash_attention_backward import flash_attention_backward

__all__ = ["flash_attention_backward"]
```

运行时按以下顺序应用覆盖：先加载共享的 `ops/`，再加载架构特化的 `ops/`，
因此架构目录中导出的任何函数都会替换共享层中的同名实现。

### 5.4 共享算子中的硬编码架构守卫

共享 `ops/` 层中的算子有时会在运行时做架构检查，以决定是否走某条优化路径。
当您添加的新设备型号应该走同一条路径时，请把字符串相等比较扩展为集合成员测试：

```python
# 修改前——只覆盖原始设备型号
arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
return arch.split(":", 1)[0] == "gfx936"

# 修改后——同时覆盖两个型号
return arch.split(":", 1)[0] in {"gfx936", "gfx938"}
```

请在后端 `ops/` 目录树中搜索所有 `gcnArchName` 比较，并逐一更新每一个
应该作用于新型号的比较。
