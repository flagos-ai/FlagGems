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

"""Autograd helpers for in-place comparisons with zero derivatives."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.kernel_utils import PreparedLaunch
from flag_gems.utils.shape_utils import broadcastable_to


def check_comparison_write(x, other):
    # Validate even when x is empty and no forward kernel will run.
    if isinstance(other, torch.Tensor) and not broadcastable_to(other.shape, x.shape):
        raise RuntimeError("operand cannot be broadcast to the receiver's shape")
    if not torch.is_grad_enabled() or not x.requires_grad:
        return
    if x.is_leaf:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation."
        )
    if x._base is not None:
        if x._base.is_leaf and x._base.requires_grad:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
        # mark_dirty would report an illegal view only after the kernel wrote x.
        autograd = torch._C._autograd
        if autograd._get_creation_meta(x) != autograd.CreationMeta.DEFAULT:
            raise RuntimeError("this view cannot be modified in-place under autograd")


@triton.jit
def _comparison_backward_kernel(DX, DY, NX, NY, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if DX is not None:
        tl.store(DX + idx, 0, mask=idx < NX)
    if DY is not None:
        tl.store(DY + idx, 0, mask=idx < NY)


@lru_cache(maxsize=128)
def _backward_plan(device, dx_dtype, dy_dtype, nx, ny):
    # Cache compiled code per device and output signature, never tensor storage.
    return PreparedLaunch(
        _comparison_backward_kernel, triton.cdiv(max(nx, ny), 1024), (nx, ny, 1024)
    )


def comparison_backward(grad_output, other_shape, other_dtype, need_self):
    """Write both gradients in one launch. A broadcast operand keeps its own shape."""
    device = grad_output.device
    dx = (
        torch.empty_like(grad_output, memory_format=torch.contiguous_format)
        if need_self
        else None
    )
    dy = None
    if other_shape is not None:
        dy = torch.empty(
            other_shape, device=device, dtype=other_dtype or grad_output.dtype
        )
    nx = 0 if dx is None else dx.numel()
    ny = 0 if dy is None else dy.numel()
    if nx or ny:
        with torch_device_fn.device(device):
            launch = _backward_plan(
                device,
                dx.dtype if dx is not None else None,
                dy.dtype if dy is not None else None,
                nx,
                ny,
            )
            launch(dx, dy)
    return dx, dy
