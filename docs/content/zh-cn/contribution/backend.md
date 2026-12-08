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


<!--
# Adding a New Backend

## 1. Introduction
-->
# 添加一种新的后端

## 1. 介绍

<!--
The `flag_gems` accelerated operators library from the *FlagGems* project can be used on multiple backends.
If you are a chip vendor and wish to contribute backend-specific optimizations for your hardware,
you can use this documentation to integrate the optimizations into *FlagGems*..
-->
*FlagGems* 项目所提供的 `flag_gems` 加速算子库可以用在多种不同的后端平台上。
如果您是一个芯片厂商并且贡献一些针对自己的硬件做了特定于后端的优化，
您可以使用本文档来将自己所做的优化集成到 *FlagGems* 中。

<!--
## Create a backend directory

All vendor-specific optimization code reside in the `src/flag_gems/runtime/backend` directory.
You can start by creating a folder for identification under this directory,
following the naming pattern `<_vendor-name>`. As an example, all NVIDIA-specific customization
can be found at `src/flag_gems/runtime/backend/_nvidia`.
-->
## 2. 创建后端目录

所有针对具体厂商作了优化的代码都保存在 `src/flag_gems/runtime/backend` 目录之下。
作为起始的第一步，您可以在这个目录下面创建一个新的文件夹，用于区分自己与其他厂商。
请遵守目录的命名约定，格式为 `<_厂商名>`。
例如，所有针对 NVIDIA 所定制的代码都位于目录 `src/flag_gems/runtime/backend/_nvidia`
下面。

<!--
## 3. Initialize the directory

Create the necessary files, including but not limited to the `__init__.py` file,
the `heuristics_config_utils.py` file, the `tune_configs.yaml` file , as well as a folder named  `ops`.
The expected directory layout is shown in the following example:
-->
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

<!--
### 3.1 About `__init__.py` file

An easy way to to create this file is to copy one from existing vendors
(say `src/flag_gems/runtime/backend/_nvidia/__init__.py`).
After having created your `__init__.py` file, the **only change** you need to make is
to configure the properties for the `VendorDescriptor` class:
-->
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

<!--
The important properties for `VendorDescriptor` are:

- `vendor_name`: the vendor name at your choice, e.g. `nvidia`;
- `device_name`: the name for your acclerator device, e.g. `cuda`;
- `device_query_cmd`: the command line that is used to check the hardware devices
  on the node, e.g. `nvidia-smi`.
- `dispatch_key`: an optional property for registering operators to `torch.library.Library`
  in PyTorch, e.g. `PrivateUse1`.
-->
`VendorDescriptor` 类的主要属性如下：

- `vendor_name`：按自己需要选择的厂商名字，例如 `nvidia`；
- `device_name`：您的加速器设备的名称，例如 `cuda`；
- `device_query_cmd`：用来检查节点上硬件设备状态的命令，例如 `nvidia-smi`；
- `dispatch_key`：这是一个可选的属性，用来将算子注册到 PyTorch 框架中的
  `torch.library.Library`，例如 `PrivateUse1`。

<!--
### 3.2 The `heuristics_config_utils.py` file

In the `heuristics_config_utils.py` file, You will configure the `triton.heuristics` parameters.
You can  refer to `src/flag_gems/runtime/backend/_nvidia/heuristics_config_utils.py`
for an example.
-->
### 3.2 `heuristics_config_utils.py` 文件

您可以在 `heuristics_config_utils.py` 文件中配置 `triton.heuristics` 相关参数。
您可以参照 `src/flag_gems/runtime/backend/_nvidia/heuristics_config_utils.py`
的内容根据自己的设备特点定制参数。

<!--
### 3.3 The `tune_configs.yaml` file

In the `tune_configs.yaml` file, you can customize `triton.autotune` parameters.
Similarly, you can refer to `src/flag_gems/runtime/backend/_nvidia/tune_configs.yaml`
for an example.
-->
### 3.3 `tune_configs.yaml` 文件

在 `tune_configs.yaml` 文件中，您可以定制 `triton.autotune` 相关的参数。
不出意外，您可以参照 `src/flag_gems/runtime/backend/_nvidia/tune_configs.yaml`
的内容完成配置。

<!--
### 3.4 The `ops` directory

The `ops` directory is where vendor-customized operator implementations are stored.
For instance, if you want to create a custom `add` operator, you will place the implementation
in `ops/add.py`. Following that, you should update the `ops/__init__.py` accordingly
as shown in the following example. The `__all__` list in the `ops/__init__.py` file
ensures that your implementation for `add` and `gelu` is accessible from external
packages.
-->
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

<!--
## 4. Supporting Multiple Device Models in One Backend

A single vendor backend can support multiple GPU generations through **arch-specialization
directories**. The runtime automatically detects the current device's architecture and loads
the matching subdirectory, falling back to the shared `ops/` layer for everything else.
-->
## 4. 在同一后端中支持多种设备型号

一个厂商后端可以通过**架构特化目录（arch-specialization directory）**来支持多个世代的
GPU。运行时会自动检测当前设备的架构并加载对应的子目录；没有特化实现的算子会回落到
共享的 `ops/` 层。

<!--
### 4.1 How arch detection works

When FlagGems initializes, `BackendArchEvent.get_arch()` resolves the current device to an
entry in `ARCH_MAP`. The lookup uses these candidate keys, in order from most to least specific:

1. `gcnArchName` stripped of feature suffixes, e.g. `"gfx938"` from `"gfx938:sramecc+:xnack-"`
   (AMD/Hygon devices expose this attribute).
2. `"{major}.{minor}"` from `torch.cuda.get_device_properties`, e.g. `"9.0"`.
3. `"{major}"` alone, e.g. `"9"` (used by the NVIDIA backend to cover a whole generation).

The first key that appears in `ARCH_MAP` wins. If none match, the arch-specialization layer
is skipped and only the shared `ops/` implementations are used.
-->
### 4.1 架构识别的工作方式

FlagGems 初始化时，`BackendArchEvent.get_arch()` 会将当前设备解析为 `ARCH_MAP` 中的
一个条目。查找按以下候选 key 依次进行（从最具体到最宽泛）：

1. 去掉特性后缀的 `gcnArchName`，例如从 `"gfx938:sramecc+:xnack-"` 中取出
   `"gfx938"`（AMD/Hygon 设备会暴露这个属性）。
2. `torch.cuda.get_device_properties` 返回的 `"{major}.{minor}"`，例如 `"9.0"`。
3. 单独的 `"{major}"`，例如 `"9"`（NVIDIA 后端用它覆盖一整个世代）。

第一个出现在 `ARCH_MAP` 中的 key 生效。如果都不匹配，则跳过架构特化层，
只使用共享的 `ops/` 中的实现。

<!--
### 4.2 Registering a new device model

Add an entry to `ARCH_MAP` in your backend's `__init__.py`. The key is the arch detection
string (see above); the value is the name of the subdirectory to load.
-->
### 4.2 注册新的设备型号

在后端 `__init__.py` 的 `ARCH_MAP` 中添加一个条目。key 是架构识别字符串
（见上文），value 是要加载的子目录的名称。

```python
# _<vendor>/__init__.py

# Map each arch detection key to its specialization directory name.
# Both keys below point to separate directories; use the same value
# to share one directory between two generations.
ARCH_MAP = {
    "gfx936": "gfx936",   # bw1000
    "gfx938": "gfx938",   # bw1100
}
```

<!--
### 4.3 Directory layout

Create the arch subdirectory alongside `ops/`:
-->
### 4.3 目录结构

在 `ops/` 旁边创建架构子目录：

```none
_<vendor>/
├── __init__.py          # 定义 ARCH_MAP
├── ops/                 # 共享实现（所有设备）
│   ├── __init__.py
│   └── add.py
├── gfx936/              # 设备型号 A 的特化实现
│   ├── __init__.py
│   └── ops/
│       ├── __init__.py
│       └── flash_attention_backward.py
└── gfx938/              # 设备型号 B 的特化实现
    ├── __init__.py
    └── ops/
        └── __init__.py  # 在需要 gfx938 专属算子之前保持为空
```

<!--
Both `__init__.py` files at the arch level can start as empty files (or contain only the
license header). The `ops/__init__.py` inside the arch directory exports only the functions
that override or extend the shared layer:
-->
架构层的两个 `__init__.py` 文件一开始可以是空文件（或只包含 license 头）。
架构目录内的 `ops/__init__.py` 只导出覆盖或扩展共享层的函数：

```python
# gfx936/ops/__init__.py
from .flash_attention_backward import flash_attention_backward

__all__ = ["flash_attention_backward"]
```

<!--
The runtime applies overrides in this order: shared `ops/` first, then arch-specialized
`ops/`, so any function exported from the arch directory replaces the shared version.
-->
运行时按以下顺序应用覆盖：先加载共享的 `ops/`，再加载架构特化的 `ops/`，
因此架构目录中导出的任何函数都会替换共享层中的同名实现。

<!--
### 4.4 Hardcoded arch guards in shared ops

Ops in the shared `ops/` layer sometimes gate an optimized code path behind a runtime arch
check. When you add a new device model that should take the same path, extend the comparison
from a string equality to a set membership test:
-->
### 4.4 共享算子中的硬编码架构守卫

共享 `ops/` 层中的算子有时会在运行时做架构检查，以决定是否走某条优化路径。
当您添加的新设备型号应该走同一条路径时，请把字符串相等比较扩展为集合成员测试：

```python
# 修改前 —— 只覆盖原始设备型号
arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
return arch.split(":", 1)[0] == "gfx936"

# 修改后 —— 覆盖两个型号
return arch.split(":", 1)[0] in {"gfx936", "gfx938"}
```

<!--
Search for `gcnArchName` comparisons across the backend's `ops/` tree and update each one
that should apply to the new model.
-->
请在后端 `ops/` 目录树中搜索所有 `gcnArchName` 比较，并逐一更新每一个
应该作用于新型号的比较。
