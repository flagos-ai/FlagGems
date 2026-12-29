---
title: Adding a new backend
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


# Adding a New Backend

## 1. Introduction

The `flag_gems` accelerated operators library from the *FlagGems* project can be used on multiple backends.
If you are a chip vendor and wish to contribute backend-specific optimizations for your hardware,
you can use this documentation to integrate the optimizations into *FlagGems*.
For operator optimization and reuse within an existing backend, see
[Backend specialization and code reuse](backend-specialization.md).

## 2. Create a backend directory

All vendor-specific optimization code resides in the `src/flag_gems/runtime/backend` directory.
You can start by creating a folder for identification under this directory,
following the naming pattern `<_vendor-name>`. As an example, all NVIDIA-specific customization
can be found at `src/flag_gems/runtime/backend/_nvidia`.

## 3. Initialize the directory

Create the necessary files, including but not limited to the `__init__.py` file,
the `heuristics_config_utils.py` file, the `tune_configs.yaml` file, as well as a folder named `ops`.
The expected directory layout is shown in the following example:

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

### 3.1 About `__init__.py` file

An easy way to create this file is to copy one from existing vendors
(say `src/flag_gems/runtime/backend/_nvidia/__init__.py`).
After having created your `__init__.py` file, the **only change** you need to make is
to configure the properties for the `VendorDescriptor` class:

```python
vendor_info = VendorDescriptor(
    vendor_name="<your vendor name>",
    device_name="<the device name>",
    device_query_cmd="<command for querying hardware info>"
)
```

The important properties for `VendorDescriptor` are:

- `vendor_name`: the vendor name at your choice, e.g. `nvidia`;
- `device_name`: the name for your acclerator device, e.g. `cuda`;
- `device_query_cmd`: the command line that is used to check the hardware devices
  on the node, e.g. `nvidia-smi`.
- `dispatch_key`: an optional property for registering operators to `torch.library.Library`
  in PyTorch, e.g. `PrivateUse1`.

### 3.2 The `heuristics_config_utils.py` file

In the `heuristics_config_utils.py` file, You will configure the `triton.heuristics` parameters.
You can  refer to `src/flag_gems/runtime/backend/_nvidia/heuristics_config_utils.py`
for an example.

### 3.3 The `tune_configs.yaml` file

In the `tune_configs.yaml` file, you can customize `triton.autotune` parameters.
Similarly, you can refer to `src/flag_gems/runtime/backend/_nvidia/tune_configs.yaml`
for an example.

### 3.4 The `ops` directory

The `ops` directory is where vendor-customized operator implementations are stored.
For instance, if you want to create a custom `add` operator, you will place the implementation
in `ops/add.py`. Following that, you should update the `ops/__init__.py` accordingly
as shown in the following example. The `__all__` list in the `ops/__init__.py` file
ensures that your implementation for `add` and `gelu` is accessible from external
packages.

```python
from .add import add
from .gelu import gelu

__all__= ["add", "gelu"]
```

## 4. Registering the backend across the codebase

Creating the backend directory is only part of the work. A new backend also requires
registration in several other places so the runtime can detect it, CI can test it,
and the package manager can install the right dependencies.

### 4.1 `src/flag_gems/runtime/common.py` — vendor enum and quick-detection map

Add the vendor to the `vendors` enum and, if the vendor ships a custom torch extension
that exposes a unique attribute on the `torch` module, add it to `_VENDOR_TORCH_ATTR`:

```python
# vendors enum — assign the next available integer
class vendors(Enum):
    ...
    EVAS = 18   # new entry

# _VENDOR_TORCH_ATTR — maps vendor name to torch.<attr> used for quick detection
_VENDOR_TORCH_ATTR = {
    ...
    "evas": "lpu",   # torch.lpu presence signals this vendor
}
```

If the vendor does not expose a torch attribute, omit the `_VENDOR_TORCH_ATTR` entry;
the runtime falls back to running `device_query_cmd` (see §3.1) for detection.

### 4.2 `src/flag_gems/runtime/backend/__init__.py` — `torch.backends` exclusion list

`set_torch_backend_device_fn()` tries to import `torch.backends.<device_name>`. Devices
that do not have such a module must be listed in the exclusion tuple to suppress the
`ImportError`:

```python
if _state.device_name in (
    "musa", "aipu", "npu", "txda", "raisa", "ptpu", "gcu", "ifwa",
    "lpu",   # add your device_name here if torch.backends.<device_name> does not exist
):
    _state.torch_device_fn_device = None
```

Skip this step if `torch.backends.<your_device_name>` is a valid importable module.

### 4.3 `src/flag_gems/backends.yaml` — dependency specification

Add a backend entry that declares the Python version, Triton or FlagTree compiler,
environment variables, and Python package dependencies:

```yaml
backends:
  evas-epoch100:
    python: "3.10"
    flagtree: flagtree==0.7.0+evas3.6
    env:
      FLAGTREE_BACKEND: evas
      GEMS_VENDOR: evas          # forces vendor detection without a torch attribute
      GLIBC_TUNABLES: glibc.rtld.optional_static_tls=262144
    deps:
      - numpy==1.26.4
      - torch==2.11.0+cpu
      - torch_lpu==2.11.0+tag.cxx11.abi
```

Setting `GEMS_VENDOR` in `env:` is the recommended fallback when the vendor cannot be
auto-detected via a torch attribute or a `device_query_cmd`.

### 4.4 `pyproject.toml` — optional-dependency group

The `[project.optional-dependencies]` section is auto-generated from `backends.yaml`.
After updating `backends.yaml`, regenerate it with:

```bash
python tools/ci_checks/gen_pyproject_deps.py
```

The resulting entry mirrors the `deps:` list from `backends.yaml`:

```toml
evas-epoch100 = [
    "numpy==1.26.4",
    "torch==2.11.0+cpu",
    "torch_lpu==2.11.0+tag.cxx11.abi",
    "flagtree==0.7.0+evas3.6",
]
```

### 4.5 `.github/backends.json` — CI runner configuration

Add an entry so the CI system knows which runner label, command aliases, and PR label
to use for this backend:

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

Set `"enabled": false` while hardware runners are not yet available in CI; flip it to
`true` once a runner is provisioned. For containerized runners, add a `"container"` block
following the pattern of existing entries such as `hygon-dtk2604`.

An entry can also hold only container configuration. For example, `nvidia-a100` has
`"enabled": false` and no `label`, so it is never a `backend-tests` target. The shared
`triton-test.yaml` workflow reads its `container` block (`runs_on_default`, `image`,
`options`) to run the `triton-test` job.

### 4.6 `.github/labeler.yml` — PR label rule

Add a label rule so pull requests touching the new backend directory are automatically
labelled:

```yaml
vendor/EVAS:
  - changed-files:
      - any-glob-to-any-file:
          - 'src/flag_gems/runtime/backend/_evas/**'
```

## 5. Supporting Multiple Device Models in One Backend

A single vendor backend can support multiple GPU generations through **arch-specialization
directories**. The runtime automatically detects the current device's architecture and loads
the matching subdirectory, falling back to the shared `ops/` layer for everything else.

### 5.1 How arch detection works

When FlagGems initializes, `BackendArchEvent.get_arch()` resolves the current device to an
entry in `ARCH_MAP`. The lookup uses these candidate keys, in order from most to least specific:

1. `gcnArchName` stripped of feature suffixes, e.g. `"gfx938"` from `"gfx938:sramecc+:xnack-"`
   (AMD/Hygon devices expose this attribute).
2. `"{major}.{minor}"` from `torch.cuda.get_device_properties`, e.g. `"9.0"`.
3. `"{major}"` alone, e.g. `"9"` (used by the NVIDIA backend to cover a whole generation).

The first key that appears in `ARCH_MAP` wins. If none match, the arch-specialization layer
is skipped and only the shared `ops/` implementations are used.

### 5.2 Registering a new device model

Add an entry to `ARCH_MAP` in your backend's `__init__.py`. The key is the arch detection
string (see above); the value is the name of the subdirectory to load.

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

### 5.3 Directory layout

Create the arch subdirectory alongside `ops/`:

```none
_<vendor>/
├── __init__.py          # defines ARCH_MAP
├── ops/                 # shared implementations (all devices)
│   ├── __init__.py
│   └── add.py
├── gfx936/              # specializations for device model A
│   ├── __init__.py
│   └── ops/
│       ├── __init__.py
│       └── flash_attention_backward.py
└── gfx938/              # specializations for device model B
    ├── __init__.py
    └── ops/
        └── __init__.py  # empty until a gfx938-specific op is needed
```

Both `__init__.py` files at the arch level can start as empty files (or contain only the
license header). The `ops/__init__.py` inside the arch directory exports only the functions
that override or extend the shared layer:

```python
# gfx936/ops/__init__.py
from .flash_attention_backward import flash_attention_backward

__all__ = ["flash_attention_backward"]
```

The runtime applies overrides in this order: shared `ops/` first, then arch-specialized
`ops/`, so any function exported from the arch directory replaces the shared version.

### 5.4 Hardcoded arch guards in shared ops

Ops in the shared `ops/` layer sometimes gate an optimized code path behind a runtime arch
check. When you add a new device model that should take the same path, extend the comparison
from a string equality to a set membership test:

```python
# Before — only covers the original device model
arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
return arch.split(":", 1)[0] == "gfx936"

# After — covers both models
return arch.split(":", 1)[0] in {"gfx936", "gfx938"}
```

Search for `gcnArchName` comparisons across the backend's `ops/` tree and update each one
that should apply to the new model.
