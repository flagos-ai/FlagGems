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
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.linear_backward import linear_backward as _generic_backward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _linear_tile(
    A,
    B,
    C,
    pid,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA_M: tl.constexpr,
    SA_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    nblocks: tl.constexpr = (N + BN - 1) // BN
    i = (pid // nblocks) * BM + tl.arange(0, BM)
    j = (pid % nblocks) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    pa = A + i[:, None] * SA_M + k[None, :] * SA_K
    pb = B + k[:, None] * N + j[None, :]
    for start in range(0, K, BK):
        if M % BM == 0 and N % BN == 0 and K % BK == 0:
            a = tl.load(pa)
            b = tl.load(pb)
        else:
            a = tl.load(pa, (i[:, None] < M) & (start + k[None, :] < K), other=0.0)
            b = tl.load(pb, (start + k[:, None] < K) & (j[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc=acc, input_precision="ieee")
        pa += BK * SA_K
        pb += BK * N
    tl.store(C + i[:, None] * N + j[None, :], acc, (i[:, None] < M) & (j[None, :] < N))


@libentry()
@triton.jit
def _linear_grad(
    X,
    DY,
    W,
    DX,
    DW,
    DB,
    ROWS: tl.constexpr,
    IN: tl.constexpr,
    OUT: tl.constexpr,
    X_TILES: tl.constexpr,
    W_TILES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    XBM: tl.constexpr,
    XBN: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < X_TILES:
        _linear_tile(DY, W, DX, pid, ROWS, IN, OUT, OUT, 1, XBM, XBN, BK)
    elif pid < X_TILES + W_TILES:
        _linear_tile(DY, X, DW, pid - X_TILES, OUT, IN, ROWS, 1, OUT, BM, BN, BK)
    elif DB is not None:
        # Dedicated workgroups reduce adjacent bias channels in the same
        # launch, keeping reductions out of the weight GEMM's K loop.
        col = (pid - X_TILES - W_TILES) * 32 + tl.arange(0, 32)
        acc = tl.zeros((64, 32), tl.float32)
        for start in range(0, ROWS, 64):
            row = start + tl.arange(0, 64)
            v = tl.load(
                DY + row[:, None] * OUT + col[None, :],
                (row[:, None] < ROWS) & (col[None, :] < OUT),
                other=0.0,
            )
            acc += v.to(tl.float32)
        tl.store(DB + col, tl.sum(acc, 0), col < OUT)


def linear_backward(input, grad_output, weight, output_mask):
    if (
        input.ndim < 2
        or weight.ndim != 2
        or not output_mask[0]
        or not output_mask[1]
        or input.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not all(
            t.device == input.device and t.dtype == input.dtype and t.is_contiguous()
            for t in (input, grad_output, weight)
        )
        or input.shape[-1] != weight.shape[1]
        or grad_output.shape != (*input.shape[:-1], weight.shape[0])
        or min(input.numel(), weight.numel()) == 0
        or max(input.numel(), weight.numel(), grad_output.numel()) >= 2**31
    ):
        return _generic_backward(input, grad_output, weight, output_mask)
    logger.debug("GEMS_HYGON LINEAR_BACKWARD")
    rows = math.prod(input.shape[:-1])
    n, k = weight.shape
    dx = torch.empty_like(input)
    dw = torch.empty_like(weight)
    db = input.new_empty(n) if output_mask[2] else None
    # Small batches need more independent input-gradient tiles. The
    # weight gradient has many more rows and benefits from wider tiles.
    if input.dtype == torch.float32:
        bm, bn, bk = 64, (64 if rows <= 64 else 128), 32
        xbm, xbn = (32, 32) if rows <= 64 else ((32, 64) if rows <= 128 else (64, 64))
    elif rows <= 128:
        bm, bn, bk, xbm, xbn = 64, 128, 64, 32, 64
    else:
        bm, bn, bk, xbm, xbn = 128, 128, 64, 64, 64
    xt = triton.cdiv(rows, xbm) * triton.cdiv(k, xbn)
    wt = triton.cdiv(n, bm) * triton.cdiv(k, bn)
    grid = (xt + wt + (triton.cdiv(n, 32) if db is not None else 0),)
    with torch_device_fn.device(input.device):
        _linear_grad[grid](
            input,
            grad_output,
            weight,
            dx,
            dw,
            db,
            rows,
            k,
            n,
            xt,
            wt,
            bm,
            bn,
            bk,
            xbm,
            xbn,
            num_warps=4,
            num_stages=2,
        )
    return dx, dw, db
