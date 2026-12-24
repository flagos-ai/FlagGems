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
import numbers

import torch
import triton
import triton.language as tl
from torch import Tensor

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim
from flag_gems.utils import triton_lang_extension as ext

from . import sort_mradix as _sort_mradix
from .contiguous import contiguous
from .copy import copy_
from .sort import sort_stable

logger = logging.getLogger(__name__)

INTERPOLATION_METHODS = ("linear", "lower", "higher", "nearest", "midpoint")
INTERPOLATION_CODES = {name: code for code, name in enumerate(INTERPOLATION_METHODS)}

# gcu400 hardware grid limits: grid.x <= 65535, grid.y <= 255.
_GRID_MAX = 65535
_GRID_Y_MAX = 255
# Gather row-block bound: measured best across 64..80000-row cases on GCU400
# (256-row blocks lose ~2.7x vs 512 for >64K rows; larger only gets worse).
# Grown past the cap only when n_rows would overflow grid.x.
_GATHER_BLOCK_N_CAP = 512
_GATHER_BLOCK_N_MAX = 2048
_GATHER_BLOCK_Q_CAP = 16


@libentry()
@triton.jit
def _quantile_gather_kernel(
    sorted_inp,
    q,
    out,
    n_rows,
    reduction_size,
    q_size,
    q_stride,
    BLOCK_N: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    interpolation: tl.constexpr,
):
    row_offsets = ext.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_row = row_offsets < n_rows
    q_offsets = ext.program_id(1) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    valid_q = q_offsets < q_size
    ctype = sorted_inp.dtype.element_ty

    q_vals = tl.load(q + q_offsets * q_stride, mask=valid_q, other=0.0).to(tl.float32)
    # Out-of-range or NaN q would index past the row end (device-abort risk);
    # clamp instead of a host sync (torch.all + .item()) or a device assert,
    # both of which cost a kernel launch or an RAS-prone abort on this backend.
    q_vals = tl.where(q_vals == q_vals, tl.minimum(tl.maximum(q_vals, 0.0), 1.0), 0.0)
    ranks = q_vals * (reduction_size - 1)
    lower = tl.floor(ranks).to(tl.int32)
    upper = tl.ceil(ranks).to(tl.int32)
    # fp32 rounding of q * (M - 1) can push ceil one past the last column for
    # M > 2**24; clamp the upper index to keep the gather in bounds.
    upper = tl.minimum(upper, reduction_size - 1)

    row_base = row_offsets.to(tl.int64)[:, None] * reduction_size
    mask = valid_row[:, None] & valid_q[None, :]
    lower_vals = tl.load(sorted_inp + row_base + lower[None, :], mask=mask, other=0.0)
    upper_vals = tl.load(sorted_inp + row_base + upper[None, :], mask=mask, other=0.0)
    lower_f = lower_vals.to(tl.float32)
    upper_f = upper_vals.to(tl.float32)

    difference = upper_f - lower_f
    if interpolation == 0:
        # ATen's stable lerp form keeps selected infinite windows finite.
        weight = ranks[None, :] - lower.to(tl.float32)[None, :]
        result = tl.where(
            weight < 0.5,
            lower_f + weight * difference,
            upper_f - difference * (1.0 - weight),
        )
    elif interpolation == 1:
        result = lower_f
    elif interpolation == 2:
        result = upper_f
    elif interpolation == 3:
        rounded = tl_extra_shim.rint(ranks).to(tl.int32)
        result = tl.where(rounded[None, :] == upper[None, :], upper_f, lower_f)
    else:
        # Midpoint is the same stable lerp at weight 0.5.
        result = upper_f - difference * 0.5

    # NaN sorts to the row tail; any row NaN makes all of its quantiles NaN.
    row_last = tl.load(
        sorted_inp + row_offsets.to(tl.int64) * reduction_size + (reduction_size - 1),
        mask=valid_row,
        other=0.0,
    )
    has_nan = row_last != row_last
    result = tl.where(has_nan[:, None], float("nan"), result)

    out_ptrs = out + row_offsets.to(tl.int64)[:, None] * q_size + q_offsets[None, :]
    tl.store(out_ptrs, result.to(ctype), mask=mask)


def _sort_rows(rows2d):
    """Ascending last-dim sort of a contiguous 2-D (n_rows, M) view.

    Goes through the hardware row-radix when the row fits its envelope and
    skips the int64 index widening torch.sort needs but quantile does not.
    Rows of width 1 are already sorted.
    """
    if rows2d.size(-1) == 1:
        return rows2d
    if _sort_mradix.sort_mradix_supported(rows2d):
        sorted_vals, _ = _sort_mradix.sort_mradix(
            rows2d, tuple(rows2d.shape), descending=False
        )
        return sorted_vals
    sorted_vals, _ = sort_stable(rows2d, stable=False, dim=-1, descending=False)
    return sorted_vals


def _gather_launch(
    sorted_vals, q, output, n_rows, M, Q, q_stride, interpolation, device
):
    block_n = min(_GATHER_BLOCK_N_CAP, triton.next_power_of_2(max(n_rows, 1)))
    min_needed = triton.cdiv(max(n_rows, 1), _GRID_MAX)
    if block_n < min_needed:
        block_n = min(_GATHER_BLOCK_N_MAX, triton.next_power_of_2(min_needed))
    block_q = min(_GATHER_BLOCK_Q_CAP, triton.next_power_of_2(max(Q, 1)))
    q_blocks_needed = triton.cdiv(max(Q, 1), _GRID_Y_MAX)
    if block_q < q_blocks_needed:
        block_q = triton.next_power_of_2(q_blocks_needed)
    # grid.x = row blocks (<= 65535 by block_n sizing), grid.y = q blocks
    # (block_q grows to keep it <= 255 for any Q).
    grid = (triton.cdiv(max(n_rows, 1), block_n), triton.cdiv(max(Q, 1), block_q))
    with torch_device_fn.device(device):
        _quantile_gather_kernel[grid](
            sorted_vals,
            q,
            output,
            n_rows,
            M,
            Q,
            q_stride,
            BLOCK_N=block_n,
            BLOCK_Q=block_q,
            interpolation=interpolation,
            num_warps=4,
        )


def quantile(
    inp, q, dim=None, keepdim=False, interpolation="linear", out=None
) -> Tensor:
    logger.debug("GEMS_ENFLAME_GCU400 QUANTILE")
    if inp.dtype not in (torch.float32, torch.float64):
        raise RuntimeError(
            "quantile() input tensor must be either float or double dtype"
        )
    if inp.numel() == 0:
        raise RuntimeError("quantile() input tensor must be non-empty")
    if interpolation not in INTERPOLATION_METHODS:
        raise RuntimeError(
            f"quantile() interpolation must be one of {INTERPOLATION_METHODS}"
        )
    if inp.dtype == torch.float64:
        raise RuntimeError("quantile() float64 input is not supported on this device")

    original_shape = tuple(inp.shape)
    rank = inp.ndim
    if dim is not None:
        if not isinstance(dim, int):
            raise TypeError("quantile() dim must be an integer")
        if dim < -max(rank, 1) or dim >= max(rank, 1):
            raise IndexError("Dimension out of range")
        dim %= max(rank, 1)
    if out is not None:
        if out.dtype != inp.dtype:
            raise RuntimeError("quantile() out tensor must be same dtype as input")
        if out.device != inp.device:
            raise RuntimeError("quantile() out tensor must be on the input device")

    if isinstance(q, numbers.Real):
        if not 0.0 <= q <= 1.0:
            raise RuntimeError("quantile() q values must be in the range [0, 1]")
        q = torch.tensor(float(q), dtype=inp.dtype, device=inp.device)
    elif not isinstance(q, torch.Tensor):
        raise TypeError("quantile() q must be a scalar or tensor")
    if q.ndim > 1:
        raise RuntimeError("quantile() q must be a scalar or 1D tensor")
    if q.dtype != inp.dtype or q.device != inp.device:
        raise RuntimeError("quantile() q must have the same dtype and device as input")
    scalar_q = q.ndim == 0
    q_count = q.numel()
    q_stride = q.stride(0) if q.ndim else 0

    if dim is None:
        reduced_shape = (1,) * rank if keepdim else ()
        m = inp.numel()
        rows = inp
    elif rank:
        reduced_shape = (
            tuple(
                (1 if axis == dim else size) for axis, size in enumerate(original_shape)
            )
            if keepdim
            else original_shape[:dim] + original_shape[dim + 1 :]
        )
        m = inp.shape[dim]
        rows = inp.movedim(dim, -1)
    else:
        reduced_shape = ()
        m = 1
        rows = inp

    output_shape = (() if scalar_q else (q_count,)) + reduced_shape
    n = inp.numel() // m
    output = torch.empty((n, q_count), dtype=inp.dtype, device=inp.device)
    if q_count:
        if not rows.is_contiguous():
            rows = contiguous(rows)
        rows = rows.reshape(n, m)
        sorted_vals = _sort_rows(rows)
        _gather_launch(
            sorted_vals,
            q,
            output,
            n,
            m,
            q_count,
            q_stride,
            INTERPOLATION_CODES[interpolation],
            inp.device,
        )
    result = (
        output.reshape(output_shape) if scalar_q else output.t().reshape(output_shape)
    )
    if out is not None:
        if tuple(out.shape) != output_shape:
            out.resize_(output_shape)
        copy_(out, result)
        return out
    return result
