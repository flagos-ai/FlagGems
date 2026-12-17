---
title: Getting Started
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


# Get Started With FlagGems

## 1. Install FlagGems

*FlagGems* can be installed either as a pure Python package
or with C++ extensions for optimized runtime dispatch performance.
See the [Installation Guide](install.md) for detailed guidance
on available installation options and compiler toolchains.

## 2. Verify the installation

After installing `flag_gems` and its dependencies, verify that your environment works as expected:

### 2.1 Verify PyTorch environment

First, check that you can import `torch` and access your target acceleration hardware:

```shell
python -c "import torch; print(torch.__version__)"
```

If you are using a [non-NVIDIA platform](../usage/non-nvidia.md),
ensure your hardware vendor's PyTorch accelerator plugin is installed and operational.
For example, on Moore Threads GPU platforms, verify with:

```shell
python -c "import torch_musa; print(torch_musa.__version__)"
```

### 2.2 Verify the Triton setup

Next, verify that `triton` is installed and functioning properly:

```shell
python -c "import torch, triton; print(triton.__version__)"
```

> [!WARNING]
> On many non-NVIDIA or domestic accelerator platforms, the vendor-customized `triton` package
> shares the same package name (`triton`) with upstream. Please **confirm the package source and version**
> to ensure you are using the vendor-adapted Triton or FlagTree compiler branch.

### 2.3 Verify FlagGems installation

Finally, verify the `flag_gems` installation and version:

```shell
python -c "import flag_gems; print(flag_gems.__version__)"
```

## 3. Start using FlagGems

*FlagGems* provides flexible integration patterns:

### 3.1 Global non-intrusive acceleration

Enable *FlagGems* globally at the entry point of your script. All supported PyTorch ATen operators will be automatically redirected to accelerated Triton kernels:

```python
import flag_gems
import torch

# Enable FlagGems operator acceleration globally
flag_gems.enable()

# Your existing model and workload run without changes...
```

### 3.2 Context manager for targeted scopes

Use the `with flag_gems.use_gems():` context manager to enable acceleration only within specific hotspots, critical code blocks, or benchmark loops:

```python
import flag_gems
import torch

M, N, K = 1024, 1024, 1024
A = torch.randn((M, K), dtype=torch.float16, device=flag_gems.device)
B = torch.randn((K, N), dtype=torch.float16, device=flag_gems.device)

# Accelerate only within this block
with flag_gems.use_gems():
    C = torch.mm(A, B)
```

### 3.3 Direct explicit operator invocation

You can also bypass PyTorch's ATen dispatch mechanism and call operators directly from `flag_gems.ops` or `flag_gems.deprecated`:

```python
import flag_gems
import torch

a = torch.randn(1024, 1024, device=flag_gems.device, dtype=torch.float16)
b = torch.randn(1024, 1024, device=flag_gems.device, dtype=torch.float16)
c = flag_gems.ops.mm(a, b)

# Example: Fused MoE align block size operator
num_tokens = 4096
block_size = 64
topk = 2
num_experts = 128

topk_ids = torch.randint(
    low=0,
    high=num_experts,
    size=(num_tokens, topk),
    device=flag_gems.device,
    dtype=torch.int32,
)
sorted_ids, expert_ids, num_tokens_post_pad = (
    flag_gems.deprecated.moe_align_block_size.moe_align_block_size(
        topk_ids, block_size, num_experts
    )
)
```

For advanced controls (such as operator allowlists, debugging logs, and distributed execution), see the [Usage Guide](../usage/_index.md).
