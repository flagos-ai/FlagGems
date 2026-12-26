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

"""MThreads Triton fast path for ``add`` and ``add_``.

The generic pointwise_dynamic wrapper pays indexing/mask overhead on the
common contiguous same-shape, same-dtype, ``alpha == 1`` case.  This override
serves that case with a flat-offset kernel and delegates everything else to
``flag_gems.ops.add`` so validation, autograd, complex, scalar, broadcast and
non-contiguous paths keep their existing behaviour.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.add import add as _generic_add
from flag_gems.ops.add import add_ as _generic_add_
from flag_gems.runtime import torch_device_fn

__all__ = ["add", "add_"]

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _add_direct_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask, other=0.0)
    b = tl.load(b_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, a + b, mask=mask)


def _can_use_direct_add(A, B, alpha):
    if not (isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor)):
        return False
    if A.device.type != "musa" or B.device.type != "musa" or A.device != B.device:
        return False
    if A.dtype != B.dtype or A.dtype not in _SUPPORTED_DTYPES:
        return False
    if A.shape != B.shape or not (A.is_contiguous() and B.is_contiguous()):
        return False
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        return False
    if float(alpha) != 1.0:
        return False
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return False
    return True


def _launch_direct_add(A, B, out):
    n = A.numel()
    if n == 0:
        return out
    if n <= 128 * 1024:
        block, warps = 128, 4
    elif n <= 2 * 1024 * 1024:
        block, warps = 128, 1
    elif n <= 16 * 1024 * 1024:
        block, warps = 128, 2
    else:
        block, warps = 4096, 8
    with torch_device_fn.device(A.device):
        grid = (triton.cdiv(n, block),)
        _add_direct_kernel[grid](A, B, out, n, BLOCK_SIZE=block, num_warps=warps)
    return out


def _launch_inplace_add(A, B):
    n = A.numel()
    if n == 0:
        return A
    if n <= 128 * 1024:
        block, warps = 256, 8
    elif n <= 64 * 1024 * 1024:
        block, warps = 1024, 4
    else:
        block, warps = 4096, 8
    with torch_device_fn.device(A.device):
        grid = (triton.cdiv(n, block),)
        _add_direct_kernel[grid](A, B, A, n, BLOCK_SIZE=block, num_warps=warps)
    return A


def add(A, B, *, alpha=1):
    logger.debug("GEMS_MTHREADS ADD")
    if _can_use_direct_add(A, B, alpha):
        return _launch_direct_add(A, B, torch.empty_like(A))
    return _generic_add(A, B, alpha=alpha)


def add_(A, B, *, alpha=1):
    logger.debug("GEMS_MTHREADS ADD_")
    if _can_use_direct_add(A, B, alpha):
        return _launch_inplace_add(A, B)
    return _generic_add_(A, B, alpha=alpha)
