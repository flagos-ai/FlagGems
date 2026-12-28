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
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.cosine_similarity import (
    cosine_similarity as _generic_cosine_similarity,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_LAUNCHERS = {}
_CAN_BIND = triton.__version__.startswith("3.6.") and not os.getenv("TRITON_INTERPRET")


@lru_cache(maxsize=16)
def _is_c588(device):
    return "C588" in torch_device_fn.get_device_name(device)


def _launch(kernel, grid, tensors, scalars, num_warps=4):
    # Lite mode adds runtime parameters that only JITFunction.run supplies.
    if not _CAN_BIND or os.getenv("FLAGTREE_LITE_DIST"):
        kernel[grid](*tensors, *scalars, num_warps=num_warps)
        return

    # Callers use a fixed scalar signature per kernel. Include all constants,
    # grid dimensions and pointer alignment classes, including offset views.
    x = tensors[0]
    alignment = tuple(t.data_ptr() & 15 for t in tensors)
    key = (kernel, x.get_device(), x.dtype, alignment, grid, scalars, num_warps)
    run = _LAUNCHERS.get(key)
    if run is not None:
        # CompiledKernel[grid] resolves the current stream at each invocation.
        run(*tensors, *scalars)
        return

    compiled = kernel[grid](*tensors, *scalars, num_warps=num_warps)
    if compiled is not None:
        if len(_LAUNCHERS) >= 128:
            _LAUNCHERS.clear()
        _LAUNCHERS[key] = compiled[grid]


@triton.jit
def _cosine_query(x, query, out, rows, width, eps, M: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0) * M + tl.arange(0, M)
    col = tl.arange(0, D)
    mask = (row[:, None] < rows) & (col[None, :] < width)
    offsets = row[:, None] * width + col[None, :]
    a = tl.load(x + offsets, mask, other=0.0).to(tl.float32)
    # Reuse one query per tile without materializing an expanded matrix.
    b = tl.load(query + col, col < width, other=0.0).to(tl.float32)
    dot = tl.sum(a * b[None, :], axis=1)
    nx = tl.maximum(tl.sqrt(tl.sum(a * a, axis=1)), eps)
    ny = tl.maximum(tl.sqrt(tl.sum(b * b, axis=0)), eps)
    tl.store(out + row, dot / (nx * ny), row < rows)


def _compute(x, query, eps):
    rows, width = x.shape
    out = x.new_empty((rows,))
    block = 1 << (width - 1).bit_length()
    # A single warp helps wide aligned rows. Unaligned rows and short
    # reductions benefit from grouping multiple rows in one program.
    if width >= 768 and width % 16 == 0:
        tile, warps = 1, 1
    else:
        tile, warps = min(8, max(1, 2048 // block)), 4
    grid = ((rows + tile - 1) // tile, 1, 1)
    _launch(
        _cosine_query, grid, (x, query, out), (rows, width, eps, tile, block), warps
    )
    return out


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    logger.debug("GEMS_METAX_XCORE1089 COSINE_SIMILARITY")
    if x1.shape == x2.shape:
        return _generic_cosine_similarity(x1, x2, dim, eps)
    x, query = (x1, x2) if x1.numel() >= x2.numel() else (x2, x1)
    if (
        dim in (1, -1)
        and type(eps) is float
        and x.ndim == 2
        and query.ndim in (1, 2)
        and 128 <= x.shape[1] <= 4096
        and 2 <= x.shape[0] <= 8192
        and query.numel() == query.shape[-1] == x.shape[1]
        and x.dtype == query.dtype
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.is_contiguous()
        and query.is_contiguous()
        and x.is_cuda
        and x.device == query.device
        and not (x.requires_grad or query.requires_grad)
        and _is_c588(x.get_device())
    ):
        if x.get_device() == torch_device_fn.current_device():
            return _compute(x, query, eps)
        with torch_device_fn.device(x.device):
            return _compute(x, query, eps)
    return _generic_cosine_similarity(x1, x2, dim, eps)
