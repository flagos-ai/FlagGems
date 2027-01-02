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

# Kunlunxin (XPU) specialization of aten::batch_norm_stats.
#
# The generic kernel (src/flag_gems/ops/batch_norm_stats.py) cannot compile on
# this backend: it reduces a 2-D [BLOCK_M, BLOCK_N] tile with `tl.sum` without
# an axis, and the XPU pipeline aborts in `convert_layout`
# ('triton_xpu.convert_layout' op requires the same shape for all operands and
# results) and then reports a bogus `out of resource: uni_sram`.
#
# The reduction reconstructed here only uses the shapes this backend lowers
# reliably:
#   * every `tl.sum` reduces the *second* axis of a tile (`axis=1`) or a plain
#     1-D vector; reducing a 2-D tile along `axis=0` never compiles here
#     (TritonXPUUnrollControl), and `tl.trans` on a 2-D tile fails the same way;
#   * the per-element work is a 2-D tile accumulator plus a single narrow
#     `tl.sum` after the loop, never a reduction inside the loop;
#   * no data mask is applied to a 2-D tile. A masked `tl.load(..., other=0.0)`
#     does not honour `other` here, and zeroing a 2-D tile lane-by-lane with
#     `tl.where` silently miscompiles (measured: garbage row sums). The main
#     kernel therefore walks whole tiles only, and a leftover column tail is
#     folded in by a separate 1-D kernel, where both the masked load and the
#     `tl.where` are exact.
#
# Layouts (`count == N * spatial` elements per channel):
#   * spatial > 1: the tensor already is a contiguous [N, C, spatial] plane, so
#     rows are (batch, channel) and each row is a contiguous run of `spatial`
#     values. Rows are reduced directly and the batch rows of one channel are
#     combined afterwards.
#   * spatial == 1: the channel stride is 1 and the reduction runs over the
#     *outer* axis, which needs an axis-0 reduce -- impossible here. The input is
#     materialised channel-major first (`permute_copy`, a strided copy measured
#     at ~45us for 4096x4096 fp16) and then reduced row-wise like above.
#
# Statistics are accumulated relative to the first element of the channel, which
# keeps the float32 accumulators centred: without it E[x^2] - E[x]^2 cancels
# catastrophically for inputs with a large offset.

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .contiguous import contiguous
from .permute_copy import permute_copy

logger = logging.getLogger(__name__)

# Widest [BLOCK_M, BLOCK_N] accumulator tile kept in registers. The tile is
# accumulated (not reduced) per element, so the register budget -- not the
# reduction accuracy -- sets this bound.
_TILE_LANES = 16384
# Rows per program scale with the row length; short rows are only worth
# reducing in wide row blocks.
_MAX_BLOCK_M = 16
_MAX_BLOCK_N = 1024
_FIN_BLOCK = 1024


def _row_tile(n_cols):
    block_n = min(_MAX_BLOCK_N, max(1, triton.next_power_of_2(n_cols)))
    block_m = max(1, min(_MAX_BLOCK_M, _TILE_LANES // block_n))
    return block_m, block_n


def _npo2(value):
    return 1 << (value - 1).bit_length() if value > 1 else 1


@libentry()
@triton.jit
def _bn_stats_rows(
    X,
    OutS,
    OutQ,
    M,
    NFULL,
    N,
    C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROW_CLAMP: tl.constexpr,
):
    """Per-row `sum(x - anchor)` / `sum((x - anchor)^2)` over the first NFULL columns.

    Row `r` belongs to channel `r % C`; its anchor is element ``(0, c, 0)``, i.e.
    column 0 of row `c` of this matrix. Rows past `M` are clamped onto the last
    row and dropped by the store mask. The column tail (if any) is added by
    `_bn_stats_row_tail`.
    """
    pid = tl.program_id(0)
    row = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    if ROW_CLAMP:
        row = tl.minimum(row, M - 1)
    anchor = tl.load(X + (row % C) * N).to(tl.float32)
    anchor = tl.where(tl.abs(anchor) < float("inf"), anchor, 0.0)
    base = row * N
    cols = tl.arange(0, BLOCK_N)[None, :]
    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    accq = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for off in range(0, NFULL, BLOCK_N):
        x = tl.load(X + base + off + cols).to(tl.float32)
        d = x - anchor
        acc += d
        accq += d * d
    sums = tl.sum(acc, axis=1)
    sqsums = tl.sum(accq, axis=1)
    out = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    if ROW_CLAMP:
        ok = out < M
        tl.store(OutS + out, sums, mask=ok)
        tl.store(OutQ + out, sqsums, mask=ok)
    else:
        tl.store(OutS + out, sums)
        tl.store(OutQ + out, sqsums)


@libentry()
@triton.jit
def _bn_stats_row_tail(
    X,
    OutS,
    OutQ,
    N,
    NBASE,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Add the columns `[NBASE, N)` of one row to the row's partial sums."""
    r = tl.program_id(0)
    anchor = tl.load(X + (r % C) * N).to(tl.float32)
    anchor = tl.where(tl.abs(anchor) < float("inf"), anchor, 0.0)
    idx = NBASE + tl.arange(0, BLOCK)
    ok = idx < N
    x = tl.load(X + r * N + tl.where(ok, idx, 0)).to(tl.float32)
    d = tl.where(ok, x - anchor, 0.0)
    tl.store(OutS + r, tl.load(OutS + r) + tl.sum(d, 0))
    tl.store(OutQ + r, tl.load(OutQ + r) + tl.sum(d * d, 0))


@libentry()
@triton.jit
def _bn_stats_finalize(
    X,
    OutS,
    OutQ,
    Mean,
    Inv,
    eps,
    C: tl.constexpr,
    CH_STRIDE: tl.constexpr,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Turn the per-channel sums of a channel-major matrix into mean / invstd."""
    pid = tl.program_id(0)
    c = pid * BLOCK + tl.arange(0, BLOCK)
    ok = c < C
    cs = tl.where(ok, c, 0)
    s = tl.where(ok, tl.load(OutS + cs), 0.0)
    q = tl.where(ok, tl.load(OutQ + cs), 0.0)
    anchor = tl.load(X + cs * CH_STRIDE).to(tl.float32)
    anchor = tl.where(tl.abs(anchor) < float("inf"), anchor, 0.0)
    shifted = s / COUNT
    var = q / COUNT - shifted * shifted
    var = tl.where(var < 0.0, 0.0, var)
    tl.store(Mean + cs, anchor + shifted, mask=ok)
    tl.store(Inv + cs, tl.rsqrt(var + eps), mask=ok)


@libentry()
@triton.jit
def _bn_stats_combine(
    X,
    OutS,
    OutQ,
    Mean,
    Inv,
    eps,
    C: tl.constexpr,
    NROW: tl.constexpr,
    CH_STRIDE: tl.constexpr,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Combine the per-(batch, channel) rows of one channel (row = n * C + c)."""
    c = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.float32)
    accq = tl.zeros([BLOCK], tl.float32)
    for base in range(0, NROW, BLOCK):
        idx = base + lane
        ok = idx < NROW
        i = tl.where(ok, idx, 0)
        acc += tl.where(ok, tl.load(OutS + i * C + c), 0.0)
        accq += tl.where(ok, tl.load(OutQ + i * C + c), 0.0)
    s = tl.sum(acc, 0)
    q = tl.sum(accq, 0)
    anchor = tl.load(X + c * CH_STRIDE).to(tl.float32)
    anchor = tl.where(tl.abs(anchor) < float("inf"), anchor, 0.0)
    shifted = s / COUNT
    var = q / COUNT - shifted * shifted
    var = tl.where(var < 0.0, 0.0, var)
    tl.store(Mean + c, anchor + shifted)
    tl.store(Inv + c, tl.rsqrt(var + eps))


def _row_reduce(mat, channels, device):
    """`(sum, sum_of_squares)` of every row of a contiguous [M, N] matrix."""
    m, n = mat.shape
    block_m, block_n = _row_tile(n)
    n_full = (n // block_n) * block_n
    rows = triton.cdiv(m, block_m) * block_m
    # Padded scratch: a misbehaving store mask must never leave our buffer.
    buf_s = torch.empty(rows, dtype=torch.float32, device=device)
    buf_q = torch.empty(rows, dtype=torch.float32, device=device)
    if n_full > 0:
        _bn_stats_rows[(triton.cdiv(m, block_m),)](
            mat,
            buf_s,
            buf_q,
            m,
            n_full,
            n,
            channels,
            block_m,
            block_n,
            m % block_m != 0,
            num_warps=4,
            buffer_size_limit=2048,
        )
    else:
        buf_s.zero_()
        buf_q.zero_()
    if n_full != n:
        _bn_stats_row_tail[(m,)](
            mat,
            buf_s,
            buf_q,
            n,
            n_full,
            channels,
            _npo2(n - n_full),
            num_warps=4,
            buffer_size_limit=2048,
        )
    return buf_s[:m], buf_q[:m]


def batch_norm_stats(input, eps):
    logger.debug("GEMS_KUNLUNXIN BATCH_NORM_STATS")
    assert input.ndim >= 2, "Input must have at least 2 dimensions (N, C, ...)"
    shape = tuple(input.shape)
    channels = shape[1]
    spatial = math.prod(shape[2:])
    count = shape[0] * spatial
    device = input.device
    if channels == 0 or count == 0:
        # Empty reduction: both statistics are NaN, like the reference.
        nan = float("nan")
        return (
            torch.full((channels,), nan, dtype=torch.float32, device=device),
            torch.full((channels,), nan, dtype=torch.float32, device=device),
        )

    mean = torch.empty(channels, dtype=torch.float32, device=device)
    invstd = torch.empty_like(mean)
    # Both layouts address a contiguous plane; a strided input is materialised
    # first (cheaper than a per-element fallback).
    inp = input if input.is_contiguous() else contiguous(input)

    with torch_device_fn.device(device):
        if spatial == 1:
            # Channels are contiguous and the reduction axis is not, so go
            # through the channel-major copy: the reduce is then along a
            # contiguous row again.
            mat = permute_copy(inp.view(shape[0], channels), (1, 0))
            out_s, out_q = _row_reduce(mat, channels, device)
            block = min(_FIN_BLOCK, _npo2(channels))
            _bn_stats_finalize[(triton.cdiv(channels, block),)](
                mat,
                out_s,
                out_q,
                mean,
                invstd,
                eps,
                channels,
                shape[0],
                count,
                block,
                num_warps=4,
                buffer_size_limit=2048,
            )
        else:
            # Row (n, c) is one contiguous run of `spatial` values.
            mat = inp.view(shape[0] * channels, spatial)
            out_s, out_q = _row_reduce(mat, channels, device)
            nrow = shape[0]
            block = min(2048, _npo2(nrow))
            _bn_stats_combine[(channels,)](
                mat,
                out_s,
                out_q,
                mean,
                invstd,
                eps,
                channels,
                nrow,
                spatial,
                count,
                block,
                num_warps=4,
                buffer_size_limit=2048,
            )
    return mean, invstd
