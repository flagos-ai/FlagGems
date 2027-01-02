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

import flag_gems
from flag_gems.ops.cosine_embedding_loss import (
    cosine_embedding_loss as _generic_cosine_embedding_loss,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Row-block 2D tile path (D a power of two, D <= 4096).
# The tile is [ROWS, D]; choosing ROWS <= 64 keeps the row axis inside the
# 64-core cluster (one row per core for ROWS=64) so the axis-1 reductions are
# core-local.  Wide 1-D tiles (>= 1024 lanes) were measured to spend nearly all
# their time in the cross-lane reduction, whereas this layout reaches ~180
# GB/s at D=1024 (45 us for 1024x1024 fp32 including all three sums).
_ROW_BLOCK_MAX_D = 4096
_ROW_BLOCK_MAX_TILE = 131072
_ROW_BLOCK_MAX_ROWS = 64

# Long-row path (D in (4096, 65536], power of two): one program per row,
# BD=8192-lane chunks unrolled with tl.static_range (CH <= 8) and a single
# tuple tl.reduce per chunk (three separate tl.sum trees exceed uni_sram on the
# unrolled body; the tuple reduction shares one tree and is ~2x faster).
_BIG_ROW_BD = 8192
_BIG_ROW_MAX_CHUNKS = 8


@libentry()
@triton.jit
def _cosine_embedding_loss_row_kernel(
    x1_ptr,
    x2_ptr,
    y_ptr,
    out_ptr,
    N,
    margin,
    D: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Unmasked [ROWS, D] tile (D power of two, ROWS divides N).
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    offs = rows[:, None] * D + cols[None, :]

    a = tl.load(x1_ptr + offs).to(tl.float32)
    b = tl.load(x2_ptr + offs).to(tl.float32)
    dot = tl.sum(a * b, axis=1)
    n1 = tl.sum(a * a, axis=1)
    n2 = tl.sum(b * b, axis=1)

    denom = tl.maximum(tl.sqrt(n1), 1e-8) * tl.maximum(tl.sqrt(n2), 1e-8)
    cos = dot / denom
    yv = tl.load(y_ptr + rows).to(tl.float32)
    pos = (yv == 1.0).to(tl.float32)
    neg = (yv == -1.0).to(tl.float32)
    loss = pos * (1.0 - cos) + neg * tl.maximum(cos - margin, 0.0)
    tl.store(out_ptr + rows, loss.to(out_ptr.dtype.element_ty))


@triton.jit
def _add3(a0, a1, a2, b0, b1, b2):
    return a0 + b0, a1 + b1, a2 + b2


@libentry()
@triton.jit
def _cosine_embedding_loss_big_row_kernel(
    x1_ptr,
    x2_ptr,
    y_ptr,
    out_ptr,
    N,
    margin,
    D: tl.constexpr,
    BD: tl.constexpr,
    CH: tl.constexpr,
):
    # One program per row; static-range unrolled BD-lane chunks, each with a
    # single tuple tl.reduce so the three sums share one reduction tree.
    row = tl.program_id(0)
    cols = tl.arange(0, BD)
    dot = tl.zeros((), dtype=tl.float32)
    n1 = tl.zeros((), dtype=tl.float32)
    n2 = tl.zeros((), dtype=tl.float32)
    for c in tl.static_range(CH):
        off = row * D + c * BD + cols
        a = tl.load(x1_ptr + off).to(tl.float32)
        b = tl.load(x2_ptr + off).to(tl.float32)
        d, m1, m2 = tl.reduce((a * b, a * a, b * b), 0, _add3)
        dot += d
        n1 += m1
        n2 += m2
    denom = tl.maximum(tl.sqrt(n1), 1e-8) * tl.maximum(tl.sqrt(n2), 1e-8)
    cos = dot / denom
    yv = tl.load(y_ptr + row).to(tl.float32)
    loss = tl.where(
        yv == 1.0,
        1.0 - cos,
        tl.where(yv == -1.0, tl.maximum(cos - margin, 0.0), 0.0),
    )
    tl.store(out_ptr + row, loss.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit
def _cosine_embedding_loss_final_reduce_kernel(
    mid_ptr,
    out_ptr,
    n_rows,
    inv_scale,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
):
    # MODE 0: n_rows == BLOCK (unmasked single load)
    # MODE 1: n_rows <  BLOCK (masked single load)
    # MODE 2: n_rows >  BLOCK (chunked loop; BLOCK <= 8192 exact-sum ceiling)
    if MODE == 0:
        off = tl.arange(0, BLOCK)
        total = tl.sum(tl.load(mid_ptr + off).to(tl.float32), axis=0)
    elif MODE == 1:
        off = tl.arange(0, BLOCK)
        vals = tl.load(mid_ptr + off, mask=off < n_rows, other=0.0).to(tl.float32)
        total = tl.sum(vals, axis=0)
    else:
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, n_rows, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            acc += tl.load(mid_ptr + idx, mask=idx < n_rows, other=0.0).to(tl.float32)
        total = tl.sum(acc, axis=0)
    tl.store(out_ptr, (total * inv_scale).to(out_ptr.dtype.element_ty))


def _normalize_reduction(reduction):
    # Accept both string and enum/int forms: 0=none, 1=mean, 2=sum
    if isinstance(reduction, str):
        r = reduction.lower()
        if r == "none":
            return 0
        if r == "mean":
            return 1
        if r == "sum":
            return 2
        raise ValueError(f"Invalid reduction: {reduction}")
    if isinstance(reduction, int):
        if reduction in (0, 1, 2):
            return reduction
        raise ValueError(f"Invalid reduction int: {reduction}")
    raise ValueError(f"Unsupported reduction type: {type(reduction)}")


def _pick_row_block(n_rows, d):
    # Largest power-of-two ROWS that divides n_rows and keeps the tile within
    # both the 64-row core-local cap and the 131072-lane uni_sram budget.
    if n_rows <= 0:
        return 1
    cap = min(_ROW_BLOCK_MAX_ROWS, _ROW_BLOCK_MAX_TILE // d)
    rows = 1
    while rows * 2 <= cap and rows * 2 <= n_rows:
        rows *= 2
    while n_rows % rows != 0:
        rows //= 2
    return max(1, rows)


def cosine_embedding_loss(
    input1: torch.Tensor,
    input2: torch.Tensor,
    target: torch.Tensor,
    margin: float = 0.0,
    reduction=1,
):
    logger.debug("GEMS_KUNLUNXIN COSINE_EMBEDDING_LOSS")
    if input1.device.type != flag_gems.device:
        raise AssertionError(
            "cosine_embedding_loss: inputs must be flag_gems device tensors for Triton kernel."
        )
    if input1.device != input2.device or input1.device != target.device:
        raise AssertionError(
            "cosine_embedding_loss: all inputs must be on the same device."
        )
    if input1.shape != input2.shape:
        raise AssertionError(
            "cosine_embedding_loss: input1 and input2 must have the same shape."
        )
    if input1.dim() < 1:
        raise AssertionError(
            "cosine_embedding_loss: inputs must have at least one dimension."
        )
    expected_target_shape = input1.shape[:-1] if input1.dim() >= 2 else ()
    if target.shape != expected_target_shape:
        raise AssertionError(
            f"cosine_embedding_loss: target must have shape {expected_target_shape}, "
            f"got {tuple(target.shape)}."
        )

    if not input1.is_contiguous():
        input1 = input1.contiguous()
    if not input2.is_contiguous():
        input2 = input2.contiguous()
    if not target.is_contiguous():
        target = target.contiguous()

    d = int(input1.shape[-1])
    d_pow2 = d > 0 and (d & (d - 1)) == 0
    row_path_ok = input1.dim() >= 2 and d_pow2 and 8 <= d <= _ROW_BLOCK_MAX_D
    big_path_ok = (
        input1.dim() >= 2
        and d_pow2
        and d > _ROW_BLOCK_MAX_D
        and d % _BIG_ROW_BD == 0
        and (d // _BIG_ROW_BD) <= _BIG_ROW_MAX_CHUNKS
    )
    if not (row_path_ok or big_path_ok):
        return _generic_cosine_embedding_loss(input1, input2, target, margin, reduction)

    red = _normalize_reduction(reduction)
    margin = float(margin)

    x1 = input1.reshape(-1, d)
    x2 = input2.reshape(-1, d)
    y = target.reshape(-1) if target.numel() > 0 else target
    n_rows = x1.shape[0]
    device = input1.device
    out_dtype = input1.dtype

    if red == 0:
        out = torch.empty_strided((n_rows,), (1,), dtype=out_dtype, device=device)
        if n_rows == 0:
            return out.reshape(target.shape) if target.shape != (n_rows,) else out
        out_buf = out
    else:
        if n_rows == 0:
            if red == 2:
                return torch.zeros((), device=device, dtype=out_dtype)
            return torch.full((), float("nan"), device=device, dtype=out_dtype)
        mid = torch.empty_strided((n_rows,), (1,), dtype=torch.float32, device=device)
        out = torch.empty_strided((), (), dtype=out_dtype, device=device)
        out_buf = mid

    with torch_device_fn.device(device):
        if row_path_ok:
            rows = _pick_row_block(n_rows, d)
            grid = n_rows // rows
            _cosine_embedding_loss_row_kernel[(grid,)](
                x1,
                x2,
                y,
                out_buf,
                n_rows,
                margin,
                D=d,
                ROWS=rows,
            )
        else:
            _cosine_embedding_loss_big_row_kernel[(n_rows,)](
                x1,
                x2,
                y,
                out_buf,
                n_rows,
                margin,
                D=d,
                BD=_BIG_ROW_BD,
                CH=d // _BIG_ROW_BD,
            )
        if red != 0:
            inv_scale = 1.0 if red == 2 else (1.0 / float(n_rows))
            if n_rows <= 8192:
                block = triton.next_power_of_2(n_rows)
                mode = 0 if block == n_rows else 1
            else:
                block = 8192
                mode = 2
            _cosine_embedding_loss_final_reduce_kernel[(1,)](
                mid,
                out,
                n_rows,
                inv_scale,
                BLOCK=block,
                MODE=mode,
            )

    if red == 0:
        if target.shape != (n_rows,):
            return out.reshape(target.shape)
        return out
    return out
