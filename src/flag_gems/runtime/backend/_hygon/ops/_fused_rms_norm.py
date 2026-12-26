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

import torch
import triton
import triton.language as tl

from flag_gems.ops._fused_rms_norm import _fused_rms_norm as _generic_fused_rms_norm
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _rms_norm_rows(
    X,
    W,
    Y,
    INV_RMS,
    rows,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_COLS)
    if TOKEN_STRIDE == HEADS * N:
        base = row * N
    else:
        base = row // HEADS * TOKEN_STRIDE + row % HEADS * N
    mask = (row[:, None] < rows) & (col[None, :] < N)
    x = tl.load(X + base[:, None] + col[None, :], mask, 0).to(tl.float32)
    w = tl.load(W + col, col < N, 0).to(tl.float32)
    inv_rms = 1.0 / tl.sqrt(tl.sum(x * x, 1) / N + EPS)
    tl.store(
        Y + row[:, None] * N + col[None, :],
        x * inv_rms[:, None] * w[None, :],
        mask,
    )
    tl.store(INV_RMS + row, inv_rms, row < rows)


@triton.jit
def _rms_norm_wide_pairs(
    X,
    W,
    Y,
    INV_RMS,
    rows,
    N: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    EPS: tl.constexpr,
):
    col = tl.arange(0, BLOCK_COLS)
    valid_col = col < N
    w = tl.load(W + col, valid_col, 0).to(tl.float32)
    # This traversal gives the HCU compiler a steadier schedule for wide BF16 rows.
    for tile in range(tl.program_id(0), tl.cdiv(rows, 2), tl.num_programs(0)):
        row = tile * 2 + tl.arange(0, 2)
        offset = row[:, None] * N + col[None, :]
        x = tl.load(X + offset, valid_col[None, :], 0).to(tl.float32)
        inv_rms = 1.0 / tl.sqrt(tl.sum(x * x, 1) / N + EPS)
        tl.store(Y + offset, x * inv_rms[:, None] * w[None, :], valid_col[None, :])
        tl.store(INV_RMS + row, inv_rms)


def _fused_rms_norm(x, normalized_shape, weight=None, eps=1e-5):
    if (
        x.ndim < 2
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.numel() < 400000
        or tuple(normalized_shape) != x.shape[-1:]
        or weight is None
        or weight.shape != x.shape[-1:]
        or weight.dtype != x.dtype
        or weight.device != x.device
        or x.is_neg()
        or weight.is_neg()
        or not weight.is_contiguous()
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    ):
        return _generic_fused_rms_norm(x, normalized_shape, weight, eps)

    width = x.shape[-1]
    if width == 5376 and x.is_contiguous() and x.numel() >= 11488 * width:
        heads, token_stride = 1, width
        block_rows, num_warps = 1, 8
    elif width == 128 and x.ndim == 3 and x.stride()[-2:] == (width, 1):
        # The Q and K views of the packed QKV projection have gaps between tokens.
        heads, token_stride = x.shape[-2], x.stride(0)
        block_rows, num_warps = 16, 4
    else:
        return _generic_fused_rms_norm(x, normalized_shape, weight, eps)

    logger.debug("GEMS_HYGON _FUSED_RMS_NORM")
    rows = x.numel() // width
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    inv_rms = torch.empty(rows, device=x.device, dtype=torch.float32)
    block_cols = triton.next_power_of_2(width)
    eps = 1e-5 if eps is None else eps
    with torch_device_fn.device(x.device):
        if width == 5376 and rows % 2 == 0:
            _rms_norm_wide_pairs[(rows // 2,)](
                x, weight, out, inv_rms, rows, width, block_cols, eps, num_warps=8
            )
        else:
            _rms_norm_rows[(triton.cdiv(rows, block_rows),)](
                x,
                weight,
                out,
                inv_rms,
                rows,
                width,
                heads,
                token_stride,
                block_rows,
                block_cols,
                eps,
                num_warps=num_warps,
            )
    return out, inv_rms
