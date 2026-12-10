# EVAS Backend

This directory implements the EVAS Intelligence (`EPOCH100` LPU) backend for FlagGems.

## Overview

- **Target Hardware**: EVAS `evas-epoch100` (`EPOCH100`) PCIe accelerator card
  (dual-die architecture, 8 clusters total).
- **Compiler Backend**: FlagTree EVAS backend (`FLAGTREE_BACKEND=evas`,
  `triton.backends.evas`, `triton.language.extra.evas`).
- **PyTorch Runtime**: `torch_lpu` (`PrivateUse1` backend renamed to `"lpu"`, exposing
  `torch.lpu` and `torch.ops.lpu`).
- **Device Tooling**: EVAS SDK (`EVAS_SDK_ROOT`, `ev-smi`, multi-card physical device
  visibility via `EV_SET_DEVICES`, set before importing `torch_lpu`).

## Registration and Capabilities

`VendorDescriptor` in [`__init__.py`](./__init__.py) registers the backend with:

| Field | Value | Notes |
| --- | --- | --- |
| `vendor_name` | `"evas"` | Matches `vendors.EVAS` and `FLAGTREE_BACKEND=evas` |
| `device_name` | `"lpu"` | Matches `torch_lpu` (`torch.lpu`, `_VENDOR_TORCH_ATTR["evas"]`) |
| `device_query_cmd` | `"ev-smi"` | SDK device management CLI fallback |
| `dispatch_key` | `"PrivateUse1"` | Standard PyTorch PrivateUse1 dispatch key |
| `triton_extra_name` | `"evas"` | Resolves `triton.language.extra.evas.libdevice` |
| `fp64_enabled` / `int64_enabled` | `False` / `False` | Primary dtypes: `float16`, `bfloat16`, `float32`, `fp8`, `int8`/`uint8`/`int16`/`int32`, `bool` (selected wide `int64` / `complex32` / `complex64` kernels are implemented via 32-bit word ops) |

- Consistent with other PrivateUse1 backends (`npu`, `txda`, `gcu`, `ptpu`, `ifwa`),
  `"lpu"` is listed in `flag_gems.runtime.backend.set_torch_backend_device_fn`, so
  `torch_backend_device` resolves cleanly to `None`.
- `_ensure_evas_libdevice_compat()` supplies pure-Triton fallbacks (`atanh`, `sinh`,
  `cosh`, `hypot`, `fast_dividef`, `fast_expf`, `log1p`, `mul_rn`, `signbit`) when not
  defined by `triton.language.extra.evas.libdevice`.
- Operator coverage: 279 exports in [`ops/__init__.py`](./ops/__init__.py), plus
  optional copy overrides, and 14 modules (17 exports) under
  [`deprecated/`](./deprecated/) exported through
  [`deprecated/__init__.py`](./deprecated/__init__.py). See
  [`tune_configs.yaml`](./tune_configs.yaml) for the 73 tuned operator entries.

## Environment Setup and Quick Start

Environment setup follows FlagTree's `EVAS_SDK_ROOT` convention (`EVAS_GCC_INSTALL_DIR`
is optionally passed through unchanged):

```bash
export EVAS_SDK_ROOT=/path/to/evas_sdk
export FLAGTREE_BACKEND=evas
export GEMS_VENDOR=evas
export GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.rtld.optional_static_tls=262144}"
export PATH="${EVAS_SDK_ROOT}/base_env/hgss/bin:${EVAS_SDK_ROOT}/tools/ev-smi/bin:${PATH}"
export LD_LIBRARY_PATH="${EVAS_SDK_ROOT}/base_env/hgss/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
```

Basic usage:

```python
import torch
import flag_gems

x = torch.randn((128, 256), dtype=torch.bfloat16, device=flag_gems.device)
with flag_gems.use_gems():
    y = torch.softmax(x, dim=-1)
```

## Key Design Notes

- **Automatic Dual-Die Scheduling**: Operators are written as standard single-pointer
  Triton kernels without explicit dual-die launch flags or kernel arguments. FlagTree's
  EVAS backend partitions dual-die grids and manages local staging/write-back at compile
  and launch time.
- **Read-Only Data Preparation**: `flag_gems.runtime.backend._evas.utils.readonly_data`
  (re-exported under `flag_gems.runtime.backend._evas` and
  `flag_gems.runtime.backend._evas.utils`) wraps the installed FlagTree EVAS
  `ReadonlyDataCache`, `prepare_for_kernel`, `prepared_replicas`, and
  `recover_pending_copies` interfaces so local-window operators (`rms_norm`,
  `add_rms_norm`, `fused_add_rms_norm`, `mm`, `linear`, `addmm`, `bmm`, `baddbmm`,
  `w8a8_block_fp8_matmul`) and shared-mode lookup/weight operators (`scaled_grouped_mm`,
  `group_mm`, `embedding`) reuse prepared read-only replicas without per-launch staging
  copies.
- **Strided Bit-Exact `clone` and `to_copy` / `copy_e8m0`**:
  - [`ops/clone.py`](./ops/clone.py) performs strided bit-exact word copies on LPU via
    `StridedBuffer` + `pointwise_dynamic` (covering zero-stride broadcasts, slices,
    transposes, autograd, and `torch.compile` metadata propagation) without falling back
    to native `copy_`, preventing `copy_ -> aten::clone` recursion.
  - [`ops/copy_e8m0.py`](./ops/copy_e8m0.py) and
    [`ops/to_copy.py`](./ops/to_copy.py) handle `float8_e8m0fnu`
    decoding, complex casts, and preserve-format copies with owned allocations.
- **RoPE**: [`utils/rope.py`](./utils/rope.py) implements `rotate_pairs` using standard
  Triton `reshape`, `gather`, and fused multiply-add (accumulating in FP32 for
  low-precision inputs and preserving the input dtype/shape).
- **Entry Caching**: [`utils/entry.py`](./utils/entry.py) delegates to the shared
  `LibEntry` cache.

## Testing

Run standard FlagGems operator tests sequentially against CPU references on an idle
EPOCH100 device:

```bash
pytest tests/test_add.py --ref=cpu --quick
```
