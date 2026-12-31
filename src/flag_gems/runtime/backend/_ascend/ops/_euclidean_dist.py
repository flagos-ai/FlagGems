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

"""Ascend override for ``aten::_euclidean_dist`` (pairwise L2 distances).

The generic kernel launches one program per output element (N x M programs for
a single 64x128 pair) and reloads both rows per output, so a 128x256 pair
takes ~1.2 ms.  The Ascend kernel tiles the output and loads the x2 tile once
per tile, reusing it across BM x1 rows; it also uses an explicit reshape/split
addition tree instead of ``tl.sum(axis=1)`` (custom-axis reductions are slow
on this backend).
"""

import logging
from math import prod

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _euclidean_dist_tile_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    N,
    M,
    D,
    BLOCK_D: tl.constexpr,
    LOG_D: tl.constexpr,
    CHUNK: tl.constexpr,
    BM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offsets = pid_m * CHUNK + tl.arange(0, CHUNK)
    d_offsets = tl.arange(0, BLOCK_D)
    m_mask = m_offsets < M
    d_mask = d_offsets < D
    x2_tile = tl.load(
        x2_ptr + m_offsets[:, None] * D + d_offsets[None, :],
        mask=m_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    for i in tl.static_range(0, BM):
        n = pid_n * BM + i
        if n < N:
            x1_row = tl.load(x1_ptr + n * D + d_offsets, mask=d_mask, other=0.0).to(
                tl.float32
            )
            diff = x1_row[None, :] - x2_tile
            sq = tl.reshape(diff * diff, (CHUNK, BLOCK_D))
            for j in tl.static_range(0, LOG_D):
                sq = tl.reshape(sq, (CHUNK, BLOCK_D >> (j + 1), 2))
                a, b_ = tl.split(sq)
                sq = a + b_
            acc = tl.reshape(sq, (CHUNK,))
            tl.store(out_ptr + n * M + m_offsets, tl.sqrt(acc), mask=m_mask)


@triton.jit
def _euclidean_dist_chunked_tile_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    N,
    M,
    D,
    BLOCK_D: tl.constexpr,
    CHUNK: tl.constexpr,
    BM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offsets = pid_m * CHUNK + tl.arange(0, CHUNK)
    d_offsets = tl.arange(0, BLOCK_D)
    m_mask = m_offsets < M
    for i in tl.static_range(0, BM):
        n = pid_n * BM + i
        if n < N:
            acc = tl.zeros([CHUNK], dtype=tl.float32)
            for d_start in range(0, D, BLOCK_D):
                d_off = d_start + d_offsets
                d_ok = d_off < D
                x2_tile = tl.load(
                    x2_ptr + m_offsets[:, None] * D + d_off[None, :],
                    mask=m_mask[:, None] & d_ok[None, :],
                    other=0.0,
                ).to(tl.float32)
                x1_row = tl.load(x1_ptr + n * D + d_off, mask=d_ok, other=0.0).to(
                    tl.float32
                )
                diff = x1_row[None, :] - x2_tile
                acc += tl.sum(diff * diff, axis=1)
            tl.store(out_ptr + n * M + m_offsets, tl.sqrt(acc), mask=m_mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def _euclidean_dist(x1, x2):
    logger.debug("GEMS_ASCEND _EUCLIDEAN_DIST")
    assert x1.ndim >= 2, "x1 must be at least a 2D tensor"
    assert x2.ndim >= 2, "x2 must be at least a 2D tensor"
    assert (
        x1.shape[-1] == x2.shape[-1]
    ), "x1 and x2 must have the same number of columns"

    N, D = x1.shape[-2:]
    M = x2.shape[-2]
    batch_shape = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])

    x1 = x1.expand(*batch_shape, N, D).contiguous()
    x2 = x2.expand(*batch_shape, M, D).contiguous()
    batch_size = prod(batch_shape)
    out = torch.empty((*batch_shape, N, M), dtype=x1.dtype, device=x1.device)
    if out.numel() == 0 or D == 0:
        return out

    x1f = x1.reshape(batch_size * N, D)
    x2f = x2.reshape(batch_size * M, D)
    of = out.reshape(batch_size * N, M)

    if batch_size == 1:
        if D <= 1024:
            block_d = _next_pow2(D)
            log_d = block_d.bit_length() - 1
            chunk = 32
            bm = 32
            grid = (triton.cdiv(M, chunk), triton.cdiv(N, bm))
            _euclidean_dist_tile_kernel[grid](
                x1f,
                x2f,
                of,
                N,
                M,
                D,
                BLOCK_D=block_d,
                LOG_D=log_d,
                CHUNK=chunk,
                BM=bm,
            )
        else:
            chunk, bm = 16, 8
            grid = (triton.cdiv(M, chunk), triton.cdiv(N, bm))
            _euclidean_dist_chunked_tile_kernel[grid](
                x1f,
                x2f,
                of,
                N,
                M,
                D,
                BLOCK_D=1024,
                CHUNK=chunk,
                BM=bm,
            )
        return out

    # Batched: fall back to the generic implementation for correctness.
    from flag_gems.ops._euclidean_dist import _euclidean_dist as _generic

    return _generic(x1, x2)
