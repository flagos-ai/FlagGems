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

from ..ops import mul, mv_cluster

logger = logging.getLogger(__name__)

# A rank-one dot avoids discrete gathers and explicit broadcast intermediates.
# Use fully aligned tiles for dense floating-point vectors, and a masked
# pointwise kernel for irregular shapes.

_DOT_TILES = (
    (128, 256),
    (128, 128),
    (64, 128),
    (64, 64),
    (32, 64),
    (32, 32),
    (16, 16),
)


@triton.jit
def _outer_dot_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IEEE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    ok = tl.arange(0, 1)
    a = tl.load(x_ptr + offs_m[:, None] * 1 + ok[None, :] * 0)
    b = tl.load(y_ptr + ok[:, None] * 0 + offs_n[None, :])
    if out_ptr.dtype.element_ty == tl.float16:
        # A rank-one product has no accumulation error. Store the product
        # directly in fp16 to avoid materializing a full fp32 tile.
        res = tl.dot(a, b, out_dtype=tl.float16)
    elif IEEE:
        res = tl.dot(a, b, input_precision="ieee")
    else:
        res = tl.dot(a, b)
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        res.to(out_ptr.dtype.element_ty),
    )


@triton.jit
def _outer_flat_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    total,
    N,
    SA,
    SB,
    TILE: tl.constexpr,
    INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    if INT64:
        pid = pid.to(tl.int64)
    offs = pid * TILE + tl.arange(0, TILE)
    mask = offs < total
    i = offs // N
    j = offs - i * N
    xv = tl.load(x_ptr + i * SA, mask=mask, other=0.0)
    yv = tl.load(y_ptr + j * SB, mask=mask, other=0.0)
    tl.store(out_ptr + offs, xv * yv, mask=mask)


def _pick_dot_tile(m, n):
    for bm, bn in _DOT_TILES:
        if m % bm == 0 and n % bn == 0:
            return bm, bn
    return None


def _outer_forward(inp, weight):
    assert inp.ndim == 1 and weight.ndim == 1, "Invalid input"
    m = inp.shape[0]
    n = weight.shape[0]
    if inp.dtype != weight.dtype:
        dtype = torch.result_type(inp, weight)
        inp = inp.to(dtype)
        weight = weight.to(dtype)
    out = torch.empty((m, n), dtype=inp.dtype, device=inp.device)
    if m == 0 or n == 0:
        return out
    if inp.is_complex() or weight.is_complex():
        inp1 = inp.contiguous()[:, None].contiguous()
        weight1 = weight.contiguous()[None, :].contiguous()
        return mul(inp1, weight1)
    if (
        inp.stride(0) == 1
        and weight.stride(0) == 1
        and inp.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and m * n < 2**31
    ):
        tile = _pick_dot_tile(m, n)
        if tile is not None:
            bm, bn = tile
            ieee = inp.dtype == torch.float32
            _outer_dot_kernel[(m // bm, n // bn)](
                inp,
                weight,
                out,
                n,
                BM=bm,
                BN=bn,
                IEEE=ieee,
                num_warps=4,
                num_stages=3 if m * n > 1024 * 1024 else 2,
            )
            return out
    total = m * n
    tile = 16384 if total >= 16384 else triton.next_power_of_2(total)
    grid = (triton.cdiv(total, tile),)
    _outer_flat_kernel[grid](
        inp,
        weight,
        out,
        total,
        n,
        inp.stride(0),
        weight.stride(0),
        TILE=tile,
        INT64=max(total, m * inp.stride(0), n * weight.stride(0)) >= 2**31,
        num_warps=4,
    )
    return out


class Outer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, weight):
        logger.debug("GEMS_KUNLUNXIN OUTER")
        assert inp.ndim == 1 and weight.ndim == 1, "Invalid input"
        inp = inp.contiguous()
        weight = weight.contiguous()
        out = _outer_forward(inp, weight)
        ctx.save_for_backward(inp, weight)
        return out

    @staticmethod
    def backward(ctx, out_grad):
        logger.debug("GEMS_KUNLUNXIN OUTER_VJP")
        assert out_grad.ndim == 2, "invalide out_grad shape"

        inp, weight = ctx.saved_tensors

        inp_grad = mv_cluster(out_grad, weight)
        weight_grad = mv_cluster(out_grad.t().contiguous(), inp)

        return inp_grad, weight_grad


def outer(inp, weight):
    if torch.is_grad_enabled() and (inp.requires_grad or weight.requires_grad):
        return Outer.apply(inp, weight)
    return _outer_forward(inp, weight)
