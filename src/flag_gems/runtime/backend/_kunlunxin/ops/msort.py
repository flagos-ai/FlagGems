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
import os

import torch
import triton

from flag_gems.ops.msort import canonicalize_nan_kernel, gather_sorted_values_kernel
from flag_gems.runtime import torch_device_fn

from .contiguous import contiguous
from .copy import copy_
from .sort import sort_stable

logger = logging.getLogger(__name__)


_INT32_MAX = (1 << 31) - 1


def _columns_per_batch(n_rows):
    # radix_sort_low_mem indexes both data and padded histograms in i32.
    # Its default block is at least 64. Each block uses at most 16 bins,
    # rounded to at least 64 entries and at most twice the unpadded size.
    block = int(os.environ.get("GEMS_XPU_RADIX_BLOCK_N") or 64)
    pitch = max(64, 32 * triton.cdiv(n_rows, block))
    limit = _INT32_MAX // max(n_rows, pitch)
    if not limit:
        raise RuntimeError("msort column exceeds the KL3 i32 index range")
    return limit


def _sort_columns(inp, out):
    # Sort each column as one contiguous row. This avoids both the bitonic
    # hypercube reshape and the generic dim-zero radix histogram on KL3.
    n_rows = inp.shape[0]
    block_size = 1024
    grid = (triton.cdiv(inp.numel(), block_size),)
    keys = inp
    if inp.dtype.is_floating_point:
        # Canonicalize only the keys so negative NaNs also sort last.
        keys = torch.empty_like(inp)
        canonicalize_nan_kernel[grid](inp, keys, inp.numel(), BLOCK_SIZE=block_size)

    columns = contiguous(keys.view(n_rows, -1).T)
    values, indices = sort_stable(columns, stable=True, dim=-1)
    if inp.dtype.is_floating_point:
        # Gather the original values to preserve NaN signs and payloads.
        gather_sorted_values_kernel[grid](
            inp,
            contiguous(indices.T),
            out,
            inp.numel(),
            inp.numel() // n_rows,
            BLOCK_SIZE=block_size,
        )
    else:
        copy_(out, contiguous(values.T).view(inp.shape))


def _prepare_input(inp, out):
    if inp.is_complex():
        raise RuntimeError('"msort" not implemented for complex dtypes')
    if out.dtype != inp.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {inp.dtype}, but got {out.dtype} instead"
        )
    if out.device != inp.device:
        raise RuntimeError(
            f"Expected out tensor to have device {inp.device}, but got {out.device} instead"
        )
    if (
        inp.numel()
        and inp.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
    ):
        # Snapshot an aliased source before resizing or writing the output.
        source = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
        copy_(source, inp)
        inp = source
    if out.shape != inp.shape:
        out.resize_(inp.shape)
    return inp


def msort(inp):
    logger.debug("GEMS_KUNLUNXIN MSORT")
    if inp.is_complex():
        raise RuntimeError('"msort" not implemented for complex dtypes')
    out = torch.empty_like(inp, memory_format=torch.preserve_format)
    return msort_out(inp, out=out)


def msort_out(inp, *, out):
    logger.debug("GEMS_KUNLUNXIN MSORT.OUT")
    inp = _prepare_input(inp, out)
    if inp.ndim == 0 or inp.numel() == 0 or inp.shape[0] == 1:
        return copy_(out, inp)

    with torch_device_fn.device(inp.device):
        source = contiguous(inp)
        target = out if out.is_contiguous() else torch.empty_like(source)
        rows = source.shape[0]
        batch = _columns_per_batch(rows)
        if source.numel() // rows <= batch:
            _sort_columns(source, target)
        else:
            src = source.view(rows, -1)
            dst = target.view(rows, -1)
            for start in range(0, src.shape[1], batch):
                chunk = contiguous(src[:, start : start + batch])
                result = torch.empty_like(chunk)
                _sort_columns(chunk, result)
                copy_(dst[:, start : start + batch], result)
        if target is not out:
            copy_(out, target)
    return out
