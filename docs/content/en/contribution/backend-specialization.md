---
title: Backend specialization and code reuse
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

# Backend specialization and code reuse

FlagGems supports backend specialization to improve performance or accommodate hardware constraints.
Keep only the necessary differences in a specialization. A small change to tuning parameters,
launch settings, or a branch does not justify copying an entire generic operator.
Shared implementations let fixes benefit multiple backends and prevent duplicate copies from drifting apart.

This guide covers operator optimization for existing backends. For backend registration and architecture
directories, see [Adding a new backend](backend.md).

## 1. Requirements

- Generic implementations in shared directories (such as `src/flag_gems/ops/`) must run on
  NVIDIA Ampere (for example, A100) with the official upstream Triton compiler. Place
  vendor-specific APIs, compiler options, and hardware paths under `src/flag_gems/runtime/backend/_<vendor>/`.
- Preserve the interface and semantics of the replaced operator, including dtype, shape, stride,
  return values, and in-place and `out` behavior. When optimizing only a subset of inputs,
  explicitly define the applicability conditions and fall back to a compatible generic or
  same-backend implementation for other inputs.
- Host functions handle arguments, allocate outputs, and launch device kernels. They must not call
  PyTorch compute operators for implementation or fallback. Allocation/initialization APIs such as
  `torch.empty_like` and composition with other FlagGems operators are allowed.
- Every operator change, including tuning-only changes, requires accuracy verification and performance
  benchmarking, along with a clear explanation of the hardware constraint or bottleneck, applicable
  inputs, and why specialization is needed.

## 2. Choose the smallest sufficient change

| Difference | Preferred approach |
| --- | --- |
| Only tile sizes, warp counts, or pipeline stages differ | Configure the backend's `tune_configs.yaml` and reuse the generic kernel |
| Launch grids, parameter selection, or a few input paths differ | Write a thin wrapper that imports generic functions or kernels |
| Several operators in the same backend share computation | Import an existing implementation from that backend or extract a shared helper |
| Algorithms, data layouts, or hardware instructions differ substantially | Add the necessary specialized kernels while reusing shared host logic and helpers |

If the generic implementation is difficult to reuse, first consider extracting a shared helper or
adding an extension point (such as a parameter or launch callback) that preserves default behavior.
Shared code must not import vendor modules or accumulate vendor-specific branches.
Maintain an independent kernel only when the computation genuinely requires it, and explain why it cannot be shared.

## 3. Tune generic kernels through YAML

The standard backend tuning file is:

```text
src/flag_gems/runtime/backend/_<vendor>/tune_configs.yaml
```

Registered architecture directories can also contain `tune_configs.yaml`, for example
`src/flag_gems/runtime/backend/_amd/rdna4/tune_configs.yaml`.
[`TunedConfigLoader`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/runtime/configs_loader.py)
looks up each configuration key in this order: **architecture specialization → vendor → default NVIDIA configuration**.
The first matching key supplies the entire configuration list; fields are not merged across layers.
Only absent keys fall through to the next layer, so maintain just the entries that differ instead of copying the entire default YAML.

The configuration key must match the argument to `runtime.get_tuned_config(...)` in the kernel;
it is not necessarily the operator name. For example, backward kernels in the generic
[`softmax.py`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/ops/softmax.py)
use `softmax_inner` and `softmax_non_inner`. Both keys also appear in
[`_amd/tune_configs.yaml`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/runtime/backend/_amd/tune_configs.yaml).
The following illustrates the format for a backend file; validate the example parameters on the target device:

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

Names in `META` must match the kernel's meta parameters. Fields such as `num_warps` and `num_stages`
configure the launch. Only kernels that obtain parameters through `runtime.get_tuned_config(...)`
are affected by this YAML; hardcoded configurations are not automatically replaced.
A YAML-only adjustment does not require a new Python operator implementation or re-exporting generic functions.

For more complex search spaces, a backend can maintain additional YAML files and load them explicitly.
For example, MetaX's [`baddbmm.py`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/runtime/backend/_metax/ops/baddbmm.py)
sets `EXPAND_CONFIG_FILENAME` to the backend's `baddbmm_metax_expand.yaml`.
Custom files need corresponding loading logic; simply placing a file in the directory does not activate it.

## 4. Import generic functions and keep only the differences

Ascend's [`ops/convolution.py`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/runtime/backend/_ascend/ops/convolution.py)
reuses the generic convolution host implementation and Triton kernel:

```python
from flag_gems.ops.convolution import _conv_kernel, _convolution_impl
```

The backend implements `_make_launcher(grid)` for its grid constraints and injects it through
`_convolution_impl(..., make_launcher=_make_launcher)`. Small grids launch the generic `_conv_kernel`
directly; larger grids launch in chunks with `tile_start`.
This accommodates the hardware limit while sharing computation, argument handling, and output allocation.

Private generic helpers can also be reused within the repository, but changes to their signatures
must account for backend callers. Prefer imports from specific modules and clear aliases that distinguish
generic and specialized functions. For a generic fallback, call the imported generic function directly;
calling an overridden `flag_gems.<op>` would re-enter the specialization and cause infinite recursion.
Check import order to avoid circular dependencies.

## 5. Import implementations from other operators in the same backend

Operators in the same backend can share kernels, host helpers, and tuning logic.
For example, MetaX's [`ops/baddbmm.py`](https://github.com/flagos-ai/FlagGems/blob/master/src/flag_gems/runtime/backend/_metax/ops/baddbmm.py)
imports `_affine_gemm`, `_affine_matmul`, `_affine_vector`, `_AffineTuner`, and other helpers
from `_metax.ops.addmm`. This reuses computation and tuning logic from the backend's `addmm`
instead of duplicating a similar implementation in `baddbmm.py`.

If several operators share logic and keeping it in one operator module risks circular dependencies,
extract it into a shared helper module within that backend. Keep dependencies directional:
shared code must not import backends, and one vendor's implementation should not unconditionally depend on another vendor's software stack.

## 6. Exports and validation

Place the specialization in the backend's `ops/<op_name>.py` (or `<arch>/ops/<op_name>.py` for
architecture-specific overrides; for backward-compatible operators in `flag_gems.deprecated`,
use the backend's `deprecated/` directory—note that new vLLM-specific operators belong in
[FlagGems-vllm](https://github.com/flagos-ai/FlagGems-vllm)).
Import the entry points to override in that directory's `__init__.py` and keep `__all__` alphabetically sorted.
For example, an existing `convolution` specialization can be exported as follows:

```python
from .convolution import convolution

__all__ = ["convolution"]
```

Export operator entry points only; keep reused internal helpers out of `__all__`.
The runtime applies vendor and architecture overrides, leaving generic entry points in place when they are not overridden.
Replacing an existing operator reuses its ATen mapping and metadata. For new public entry points,
complete registration, metadata, tests, and benchmarks as described in the [contribution overview](overview.md).

Before submitting:

1. Verify accuracy against CPU/native ATen on the target backend, covering both optimized and fallback paths.
   Include applicable dtypes, boundary shapes, non-contiguous inputs, and in-place or `out` variants.
2. Compare performance before and after the change on the same device, inputs, and test settings.
   Record hardware, software environment, shapes, dtypes, latency, and speedup, and check for regressions on other inputs.
3. If shared helpers change, validate affected generic and backend callers. Ensure the generic implementation
   still meets the A100 and upstream Triton requirement.
4. Run applicable static checks (such as `check_no_torch_fallback.py`, `check_backend_imports.py`,
   `check_init_exports.py`, and metadata checks under `tools/ci_checks/`), as well as `pre-commit run --all-files`.

Follow [Selecting Visible Devices](device-visibility.md) to isolate shared devices before testing.
For example, softmax tuning can use the existing accuracy and performance tests
(the commands below use NVIDIA; change the visibility variable for other backends):

```shell
CUDA_VISIBLE_DEVICES=0 pytest tests/test_softmax.py --ref cpu
CUDA_VISIBLE_DEVICES=0 pytest benchmark/test_softmax.py -s
pre-commit run --all-files
```

In the PR, describe which generic or same-backend implementations are reused, which differences remain,
and provide accuracy and performance results so reviewers can assess the need for specialization.
