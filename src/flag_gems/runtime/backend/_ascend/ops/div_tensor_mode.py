# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend ``div_mode`` / ``div_tensor_mode``.

``torch.div(..., rounding_mode="trunc")`` on float32 runs through the shared
``_npu_round`` composite, which launches true division and a separate
``trunc`` kernel -- two launches and an intermediate buffer (0.17-0.65x of
ATen on the core shapes).  This override fuses the float32 trunc rounding
into one persistent kernel: ``q = a / b`` followed by the sign-aware
floor/ceil select, evaluated in float32.  In-place and out-of-place calls
share the kernel; non-float32 dtypes, broadcast, non-contiguous inputs and
the floor/true rounding modes fall back to the shared implementation.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.div_tensor_mode import div_mode as _generic_div_mode
from flag_gems.ops.div_tensor_mode import div_mode_ as _generic_div_mode_
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_MAX_GRID = 65535
_WIDE_TILE = 8192
_SMALL_TILE = 1024


def _vector_cores(device):
    try:
        properties = triton.runtime.driver.active.utils.get_device_properties(
            device.index
        )
        cores = int(properties.get("num_vectorcore") or 0)
        if cores > 0:
            return cores
    except Exception:
        pass
    return 32


@triton.jit
def _trunc_divide_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    scalar_b,
    BLOCK: tl.constexpr,
    SCALAR_B: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start.to(tl.int64) + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(a_ptr + offsets, mask=mask, other=0.0)
        if SCALAR_B:
            y = tl.full([BLOCK], scalar_b, tl.float32)
        else:
            y = tl.load(b_ptr + offsets, mask=mask, other=1.0)
        q = x / y
        tl.store(
            out_ptr + offsets,
            tl.where(q >= 0, tl.floor(q), tl.ceil(q)),
            mask=mask,
        )


def _fast_path(a, b):
    """Return (n, scalar_b, tile) when the fused trunc kernel applies."""
    if not (isinstance(a, torch.Tensor) and a.device.type == "npu"):
        return None
    if a.dtype is not torch.float32 or not a.is_contiguous():
        return None
    n = a.numel()
    if n >= 2**31 - _WIDE_TILE:
        return None
    if isinstance(b, torch.Tensor):
        if (
            b.device != a.device
            or b.dtype is not torch.float32
            or b.shape != a.shape
            or not b.is_contiguous()
        ):
            return None
        return n, None
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        return None
    return n, float(b)


def _launch(a, b, out, n, scalar_b):
    if n == 0:
        return
    cores = _vector_cores(a.device)
    if n <= cores * _SMALL_TILE:
        block = _SMALL_TILE
    elif out.data_ptr() == a.data_ptr():
        # In-place: write traffic occupies the UB beside the two loads, so the
        # 4096 tile keeps the buffer pressure at the bandwidth optimum.
        block = _WIDE_TILE // 2
    else:
        block = _WIDE_TILE
    grid = min(triton.cdiv(n, block), cores, _MAX_GRID)
    scalar = scalar_b is not None
    with torch_device_fn.device(a.device):
        _trunc_divide_kernel[(grid,)](
            a,
            a if scalar else b,
            out,
            n,
            0.0 if scalar_b is None else scalar_b,
            BLOCK=block,
            SCALAR_B=scalar,
        )


def div_mode(A, B, rounding_mode=None):
    logger.debug("GEMS_ASCEND DIV_MODE")
    if rounding_mode == "trunc" and isinstance(A, torch.Tensor):
        fast = _fast_path(A, B)
        if fast is not None:
            n, scalar_b = fast
            out = torch.empty_like(A)
            _launch(A, B, out, n, scalar_b)
            return out
    return _generic_div_mode(A, B, rounding_mode)


def div_mode_(A, B, rounding_mode=None):
    logger.debug("GEMS_ASCEND DIV_MODE_")
    if rounding_mode == "trunc" and isinstance(A, torch.Tensor):
        fast = _fast_path(A, B)
        if fast is not None:
            n, scalar_b = fast
            _launch(A, B, A, n, scalar_b)
            return A
    return _generic_div_mode_(A, B, rounding_mode)


def div_tensor_mode(self, other, *, rounding_mode=None):
    logger.debug("GEMS_ASCEND DIV_TENSOR_MODE")
    return div_mode(self, other, rounding_mode)


def div_tensor_mode_(self, other, *, rounding_mode=None):
    logger.debug("GEMS_ASCEND DIV_TENSOR_MODE_")
    return div_mode_(self, other, rounding_mode)
