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

"""GCU ``_cummin_helper``.

Same structure as the generic helper, but it drives the **backend** scan
kernels: those carry the NaN-propagating tie-break combine and the GCU grid
limits (grid.x <= 65535 / grid.y <= 255).  Importing the generic
``flag_gems.ops.cummin`` launchers here would silently bring back both bugs.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

from .cummin import scan_then_fan, scan_then_fan_col, scan_then_fan_loop

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def _copy_to_out_kernel(src, dst, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    vals = tl.load(src + offset, mask=mask)
    tl.store(dst + offset, vals, mask=mask)


def _write_back(src, dst):
    """Write a contiguous computed result back into the caller-provided output
    tensor ``dst``. Contiguous destinations are written directly by a Triton
    copy kernel; non-contiguous layouts fall back to ``copy_``."""
    if dst.is_contiguous():
        n_elements = src.numel()
        if n_elements == 0:
            return
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _copy_to_out_kernel[grid](
            src.reshape(-1), dst.reshape(-1), n_elements, BLOCK_SIZE
        )
    else:
        dst.copy_(src)


def _cummin_helper(
    input: torch.Tensor,
    values: torch.Tensor,
    indices: torch.Tensor,
    dim: int,
) -> None:
    logger.debug("GEMS_ENFLAME_GCU400 CUMMIN_HELPER")
    assert dim >= -input.ndim and dim < input.ndim, "Invalid dim"
    shape = input.shape
    dim = dim % input.ndim
    M = 1
    N = shape[dim]
    for i in range(dim):
        M *= shape[i]
    input = input.contiguous()
    K = input.numel() // M // N

    compute_dtype = values.dtype
    if input.dtype == torch.float16 or input.dtype == torch.bfloat16:
        compute_dtype = torch.float32

    # Fast path: write the scan result directly into the caller-provided
    # contiguous buffers to avoid an extra allocation + copy.
    if (
        values.is_contiguous()
        and indices.is_contiguous()
        and values.dtype == input.dtype
    ):
        out = values
        out_indices = indices
        if M == 1 and K == 1:
            scan_then_fan_col(input, out, out_indices, N, compute_dtype)
        elif M * K <= 16:
            scan_then_fan(input, out, out_indices, M, N, K, compute_dtype)
        else:
            scan_then_fan_loop(input, out, out_indices, M, N, K, compute_dtype)
        return None

    # General path: compute into freshly allocated contiguous tensors (so the
    # scan kernels, which assume contiguous storage, work for any caller-provided
    # out layout/dtype), then write the results back.
    out = torch.empty_like(input, dtype=values.dtype)
    out_indices = torch.empty_like(input, dtype=torch.int64)

    if M == 1 and K == 1:
        scan_then_fan_col(input, out, out_indices, N, compute_dtype)
    elif M * K <= 16:
        scan_then_fan(input, out, out_indices, M, N, K, compute_dtype)
    else:
        scan_then_fan_loop(input, out, out_indices, M, N, K, compute_dtype)

    _write_back(out, values)
    _write_back(out_indices, indices)

    return None


__all__ = ["_cummin_helper"]
