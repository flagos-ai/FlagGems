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

import logging
import warnings

import torch

from flag_gems.ops.cummax import scan_then_fan, scan_then_fan_col, scan_then_fan_loop

logger = logging.getLogger(__name__)


def _dispatch(input, out, out_indices, M, N, K, compute_dtype):
    if M == 1 and K == 1:
        scan_then_fan_col(input, out, out_indices, N, compute_dtype)
    # Only use the multi-part scan for reductions that fit a single block.
    elif M * K <= 16 and N <= 4096:
        scan_then_fan(input, out, out_indices, M, N, K, compute_dtype)
    else:
        scan_then_fan_loop(input, out, out_indices, M, N, K, compute_dtype)


def cummax_helper(input, values, indices, dim):
    """Write the cumulative maximum values and their per-axis indices into the
    caller-provided ``values`` / ``indices`` buffers.

    Reuses the backend-validated scan kernels from ``cummax``. Boolean inputs
    are promoted to int32 (the int64 scan path is not numerically reliable on
    this backend) and copied back into the original boolean buffer.
    """
    logger.debug("GEMS_KUNLUNXIN CUMMAX_HELPER")
    assert dim >= -input.ndim and dim < input.ndim, "Invalid dim"
    shape = input.shape
    dim = dim % input.ndim
    if input.numel() == 0:
        return None
    N = shape[dim]
    M = 1
    for i in range(dim):
        M *= shape[i]

    is_bool = input.dtype is torch.bool
    compute_input = input.to(torch.int32) if is_bool else input
    compute_input = compute_input.contiguous()
    K = compute_input.numel() // M // N

    compute_dtype = compute_input.dtype
    if compute_input.dtype == torch.float16 or compute_input.dtype == torch.bfloat16:
        compute_dtype = torch.float32

    if (
        not is_bool
        and values.is_contiguous()
        and indices.is_contiguous()
        and values.dtype == compute_input.dtype
    ):
        _dispatch(compute_input, values, indices, M, N, K, compute_dtype)
        return None

    out = torch.empty_like(compute_input)
    out_indices = torch.empty_like(compute_input, dtype=torch.int64)

    _dispatch(compute_input, out, out_indices, M, N, K, compute_dtype)

    values.copy_(out)
    indices.copy_(out_indices)
    return None


def _cummax_helper(input, values, indices, dim):
    warnings.warn(
        "_cummax_helper is deprecated and will be removed in a future release; "
        "use cummax_helper instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return cummax_helper(input, values, indices, dim)
