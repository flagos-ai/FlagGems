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
import sys

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# GCU caps every grid axis at 65535, so the folded tile grid is clamped and
# strided across programs inside the kernel.
_MAX_GRID_X = 65535


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 256}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 256}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 512}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 8, "BLOCK_N": 512}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 4, "BLOCK_N": 256}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 8, "BLOCK_N": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128}, num_warps=4, num_stages=1),
    ],
    key=["M", "N", "diag"],
)
@triton.jit
def _tril_backward_kernel(
    g_ptr,
    o_ptr,
    M,
    N,
    diag,
    srow,
    scol,
    sbatch,
    batch,
    BATCH_SHAPE: tl.constexpr,
    BATCH_STRIDES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WIDE: tl.constexpr,
    CONTIG: tl.constexpr,
):
    pid_start = tl.program_id(0)
    pid_step = tl.num_programs(0)
    num_n = tl.cdiv(N, BLOCK_N)
    num_m = tl.cdiv(M, BLOCK_M)
    total = num_n * num_m * batch

    for pid in range(pid_start, total, pid_step):
        pid_n = pid % num_n
        rest = pid // num_n
        pid_m = rest % num_m
        pb = rest // num_m

        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        r0 = pid_m * BLOCK_M
        c0 = pid_n * BLOCK_N
        interior = (r0 + BLOCK_M <= M) & (c0 + BLOCK_N <= N)

        if WIDE:
            dst = (pb.to(tl.int64) * M + rows[:, None]) * N + cols[None, :]
        else:
            dst = (pb * M + rows[:, None]) * N + cols[None, :]

        if CONTIG:
            src = dst
        else:
            if len(BATCH_SHAPE) == 0:
                offset = pb.to(tl.int64) * sbatch
            else:
                b = pb
                offset = tl.full((), 0, tl.int64)
                for i in tl.static_range(len(BATCH_SHAPE) - 1, -1, -1):
                    coord = b % BATCH_SHAPE[i]
                    offset += coord.to(tl.int64) * BATCH_STRIDES[i]
                    b = b // BATCH_SHAPE[i]
            src = (
                offset
                + rows[:, None].to(tl.int64) * srow
                + cols[None, :].to(tl.int64) * scol
            )

        rmask = rows < M
        cmask = cols < N
        bmask = rmask[:, None] & cmask[None, :]

        if interior & (c0 + BLOCK_N - 1 <= r0 + diag):
            tl.store(o_ptr + dst, tl.load(g_ptr + src))
        elif c0 > (r0 + BLOCK_M - 1 + diag):
            z = tl.zeros([BLOCK_M, BLOCK_N], dtype=g_ptr.dtype.element_ty)
            if interior:
                tl.store(o_ptr + dst, z)
            else:
                tl.store(o_ptr + dst, z, mask=bmask)
        else:
            keep = bmask & (cols[None, :] <= (rows[:, None] + diag))
            val = tl.load(g_ptr + src, mask=keep, other=0)
            if interior:
                tl.store(o_ptr + dst, val)
            else:
                tl.store(o_ptr + dst, val, mask=bmask)


def _batch_uniform(grad):
    d = grad.dim()
    if d <= 2:
        return True
    stride = grad.stride()
    size = grad.size()
    for i in range(d - 3):
        if stride[i] != stride[i + 1] * size[i + 1]:
            return False
    return True


def tril_backward(
    grad_output: torch.Tensor, self: torch.Tensor, diagonal: int = 0
) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME_GCU400 TRIL_BACKWARD")
    grad = grad_output
    if grad.dim() < 2:
        raise RuntimeError("tril: input tensor must have at least 2 dimensions")
    out = torch.empty(grad.shape, dtype=grad.dtype, device=grad.device)
    if grad.numel() == 0:
        return out

    M, N = grad.shape[-2:]
    B = grad.numel() // (M * N)
    contig = grad.is_contiguous()
    batch_shape = batch_strides = ()
    sbatch = 0
    if not contig and grad.ndim > 2:
        if _batch_uniform(grad):
            sbatch = grad.stride(-3)
        else:
            batch_shape = tuple(grad.shape[:-2])
            batch_strides = grad.stride()[:-2]

    def grid(meta):
        tiles = triton.cdiv(N, meta["BLOCK_N"]) * triton.cdiv(M, meta["BLOCK_M"]) * B
        # The common tril_backward module mirrors this entry and exposes
        # _GRID_LIMIT, which tests monkeypatch to exercise the strided grid.
        common = sys.modules.get("flag_gems.ops.tril_backward")
        limit = getattr(common, "_GRID_LIMIT", None)
        limit = _MAX_GRID_X if limit is None else min(limit, _MAX_GRID_X)
        return (min(tiles, limit),)

    with torch_device_fn.device(grad.device):
        _tril_backward_kernel[grid](
            grad,
            out,
            M,
            N,
            int(diagonal),
            grad.stride(-2),
            grad.stride(-1),
            sbatch,
            B,
            BATCH_SHAPE=batch_shape,
            BATCH_STRIDES=batch_strides,
            WIDE=grad.numel() >= (1 << 31),
            CONTIG=contig,
        )
    return out
