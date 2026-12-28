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


"""Alignment packing for small PPU GEMMs with a long, misaligned reduction."""

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

from .gemm_utils import HAS_PPU_TLE, _needs_wide_bias_offsets, tle

_BLOCK_M = 16
_BLOCK_N = 64
_BLOCK_K = 64
_PACK_BLOCK = 512


if HAS_PPU_TLE:

    @triton.jit
    def _pack_rows(
        src,
        dst,
        pid,
        ROWS: tl.constexpr,
        COLS: tl.constexpr,
        PAD_ROWS: tl.constexpr,
        PITCH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        row = offsets // PITCH
        col = offsets % PITCH
        value = tl.load(src + row * COLS + col, (row < ROWS) & (col < COLS), 0)
        tl.store(dst + offsets, value, row < PAD_ROWS)

    @libentry()
    @triton.jit
    def _pack_operands(
        A,
        B,
        AP,
        BP,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        PAD_N: tl.constexpr,
        PAD_K: tl.constexpr,
        TRANSPOSED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        a_tiles: tl.constexpr = tl.cdiv(M * PAD_K, BLOCK)
        if pid < a_tiles:
            _pack_rows(A, AP, pid, M, K, M, PAD_K, BLOCK)
        elif TRANSPOSED:
            _pack_rows(B, BP, pid - a_tiles, N, K, N, PAD_K, BLOCK)
        else:
            _pack_rows(B, BP, pid - a_tiles, K, N, PAD_K, PAD_N, BLOCK)

    @libentry()
    @triton.jit(do_not_specialize=["alpha", "beta"])
    def _packed_gemm(
        AP,
        BP,
        C,
        Bias,
        alpha,
        beta,
        bias_m,
        bias_n,
        M: tl.constexpr,
        N: tl.constexpr,
        PAD_N: tl.constexpr,
        PAD_K: tl.constexpr,
        TRANSPOSED: tl.constexpr,
        FUSED: tl.constexpr,
        READ_BIAS: tl.constexpr,
        WIDE_BIAS_OFFSETS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        mi = pid % tl.cdiv(M, BM)
        ni = pid // tl.cdiv(M, BM)
        ap = tl.make_block_ptr(
            AP, (M, PAD_K), (PAD_K, 1), (mi * BM, 0), (BM, BK), (1, 0)
        )
        if TRANSPOSED:
            bp = tl.make_block_ptr(
                BP, (PAD_K, N), (1, PAD_K), (0, ni * BN), (BK, BN), (0, 1)
            )
        else:
            bp = tl.make_block_ptr(
                BP, (PAD_K, PAD_N), (PAD_N, 1), (0, ni * BN), (BK, BN), (1, 0)
            )
        acc = tl.zeros((BM, BN), tl.float32)
        for _ in tl.range(PAD_K // BK, num_stages=3):
            a = tle.load(ap, boundary_check=(0,), padding_option="zero", is_async=True)
            b = tle.load(bp, boundary_check=(1,), padding_option="zero", is_async=True)
            acc = tl.dot(a, b, acc=acc)
            ap = tl.advance(ap, (0, BK))
            bp = tl.advance(bp, (BK, 0))
        rows = mi * BM + tl.arange(0, BM)
        cols = ni * BN + tl.arange(0, BN)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        if FUSED:
            acc *= alpha
        if READ_BIAS:
            if WIDE_BIAS_OFFSETS:
                bias_offsets = (
                    rows[:, None].to(tl.int64) * bias_m
                    + cols[None, :].to(tl.int64) * bias_n
                )
            else:
                bias_offsets = rows[:, None] * bias_m + cols[None, :] * bias_n
            acc += beta * tl.load(Bias + bias_offsets, mask, 0).to(tl.float32)
        tl.store(C + rows[:, None] * N + cols[None, :], acc, mask)


def run_packed_gemm(a, b, out, *, bias, alpha, beta, b_transposed):
    m, k = a.shape
    n = b.shape[1]
    pad_k = triton.cdiv(k, _BLOCK_K) * _BLOCK_K
    pad_n = triton.cdiv(n, 32) * 32
    ap = torch.empty((m, pad_k), device=a.device, dtype=a.dtype)
    b_shape = (n, pad_k) if b_transposed else (pad_k, pad_n)
    bp = torch.empty(b_shape, device=b.device, dtype=b.dtype)
    a_tiles = triton.cdiv(m * pad_k, _PACK_BLOCK)
    b_tiles = triton.cdiv(b_shape[0] * b_shape[1], _PACK_BLOCK)
    _pack_operands[(a_tiles + b_tiles,)](
        a, b, ap, bp, m, n, k, pad_n, pad_k, b_transposed, _PACK_BLOCK, num_warps=4
    )

    read_bias = bias is not None and beta != 0
    bias_view = bias.broadcast_to((m, n)) if read_bias else out
    _packed_gemm[(triton.cdiv(m, _BLOCK_M) * triton.cdiv(n, _BLOCK_N),)](
        ap,
        bp,
        out,
        bias_view,
        alpha,
        beta,
        *bias_view.stride(),
        m,
        n,
        pad_n,
        pad_k,
        b_transposed,
        bias is not None,
        read_bias,
        read_bias and _needs_wide_bias_offsets(bias_view),
        _BLOCK_M,
        _BLOCK_N,
        _BLOCK_K,
        num_stages=3,
        num_warps=4,
    )
    return out
