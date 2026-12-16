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
"""Approximate top-p masking with a log-probability histogram.

Each row accumulates probability mass into buckets and finds the cutoff by
scanning the histogram. The whole cutoff bucket is retained, so the mask can
differ from exact sort-based top-p at the boundary.
"""

from __future__ import annotations

import logging
import math

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

__all__ = ["top_p_threshold"]

# Buckets are uniform in log2-probability, so the resolution follows the softmax
# weighting rather than being spread evenly across a range that is almost all
# negligible.  `lo` also bounds how far below the row maximum a kept token may
# sit.
# A wider range also spreads low-probability tokens over more buckets,
# reducing contention on bin zero.
_DEFAULT_N_BINS = 8192
_DEFAULT_LO = -120.0
_DEFAULT_HI = 0.0
_LN2 = math.log(2.0)

# Limit the blocked path to batches with a small histogram footprint.
_V2_MAX_ROWS = 128
_V2_BLOCK = 4096

# Scratch is keyed by shape so a decode loop reuses it instead of reallocating
# ~100 MB per step.
_scratch: dict = {}
_scratch_v2: dict = {}


@triton.jit
def _top_p_mass_kernel(
    logits,
    e_out,
    idx_out,
    amax_out,
    n_cols,
    stride_r,
    N_BINS: tl.constexpr,
    LO: tl.constexpr,
    STEP: tl.constexpr,
    INV_LN2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per row: row max, then exp and bucket index.

    The first pass finds the maximum used to stabilize exponentiation in
    the second pass.
    """
    row = tl.program_id(0)
    base = row * stride_r

    row_max = float("-inf")
    for off in tl.range(0, n_cols, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x = tl.load(logits + base + cols, mask=cols < n_cols, other=float("-inf"))
        row_max = tl.maximum(row_max, tl.max(x, axis=0))
    # An all -inf row must keep the reference behaviour: every relative value
    # becomes -inf, so its mass is 0 and no token is selected.
    row_max = tl.where(row_max > -3.0e38, row_max, 0.0)
    tl.store(amax_out + row, row_max)

    for off in tl.range(0, n_cols, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(logits + base + cols, mask=mask, other=float("-inf"))
        e = tl.exp(x - row_max)
        bucket = ((x - row_max) * INV_LN2 - LO) / STEP
        bucket = tl.minimum(tl.maximum(bucket, 0.0), N_BINS - 1.0)
        tl.store(e_out + base + cols, e, mask=mask)
        # int64 because that is what scatter_add_ requires; converting here
        # avoids materialising an intermediate int64 tensor in torch.
        tl.store(idx_out + base + cols, bucket.to(tl.int64), mask=mask)


@triton.jit
def _top_p_threshold_kernel(
    hist,
    amax,
    p_ptr,
    thresh_out,
    N_BINS: tl.constexpr,
    LO: tl.constexpr,
    STEP: tl.constexpr,
    LN2: tl.constexpr,
):
    """One program per row: reversed cumsum, locate the cut, emit the threshold."""
    row = tl.program_id(0)
    bins = tl.arange(0, N_BINS)
    h = tl.load(hist + row * N_BINS + bins).to(tl.float32)
    total = tl.sum(h, axis=0)
    # rev[i] = mass of buckets [i, end).  The deciding bucket always holds a
    # large share of the mass (rev ~= p * total, and p >= 0.5 in practice), so
    # the flip-cumsum-flip has no cancellation to worry about.
    rev = tl.flip(tl.cumsum(tl.flip(h, 0), axis=0), 0)
    ok = rev >= tl.load(p_ptr + row) * total
    # rev is decreasing, so the last set index is the deciding bucket.  ok[0] is
    # always set because the target can never exceed the total, which also means
    # a zero default is safe here.
    index = tl.max(tl.where(ok, bins, 0), axis=0)
    tl.store(
        thresh_out + row, tl.load(amax + row) + (LO + index.to(tl.float32) * STEP) * LN2
    )


def _get_scratch(logits: torch.Tensor, n_bins: int) -> dict:
    key = (logits.shape[0], logits.shape[1], logits.device, logits.dtype, n_bins)
    buf = _scratch.get(key)
    if buf is None:
        rows, n_cols = logits.shape
        buf = {
            "e": torch.empty(rows, n_cols, device=logits.device, dtype=torch.float32),
            "idx": torch.empty(rows, n_cols, device=logits.device, dtype=torch.int64),
            "hist": torch.empty(
                rows, n_bins, device=logits.device, dtype=torch.float32
            ),
            "amax": torch.empty(rows, device=logits.device, dtype=torch.float32),
            "thresh": torch.empty(rows, device=logits.device, dtype=torch.float32),
            "p": torch.empty(rows, device=logits.device, dtype=torch.float32),
        }
        _scratch[key] = buf
    return buf


# The blocked path uses a (row, column block) grid. It computes partial row
# maxima before accumulating mass directly into the histogram. The cutoff bin
# is the last bin whose exclusive prefix mass is at most (1 - p) * total.


@triton.jit
def _top_p_rowmax_v2_kernel(logits, pmax, n_cols, stride_r, NBLK, BLOCK: tl.constexpr):
    """Per-block partial row maxima, grid (rows, NBLK)."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    m = cols < n_cols
    x = tl.load(logits + row * stride_r + cols, mask=m, other=float("-inf")).to(
        tl.float32
    )
    tl.store(pmax + row * NBLK + blk, tl.max(x, axis=0))


@triton.jit
def _top_p_mass_v2_kernel(
    logits,
    pmax,
    hist,
    n_cols,
    stride_r,
    NBLK,
    NBLK_P2: tl.constexpr,
    N_BINS: tl.constexpr,
    LO: tl.constexpr,
    STEP: tl.constexpr,
    INV_LN2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Resolve the row max from the partials, then accumulate exp into buckets.

    Grid (rows, NBLK).  Each element costs one read and one atomic add into the
    (rows, n_bins) histogram; nothing else is written.
    """
    row = tl.program_id(0)
    blk = tl.program_id(1)
    bi = tl.arange(0, NBLK_P2)
    partials = tl.load(pmax + row * NBLK + bi, mask=bi < NBLK, other=float("-inf"))
    row_max = tl.max(partials, axis=0)
    # An all -inf row must keep the reference behaviour: every relative value
    # becomes -inf, so its mass is 0 and no token is selected.
    row_max = tl.where(row_max > -3.0e38, row_max, 0.0)

    cols = blk * BLOCK + tl.arange(0, BLOCK)
    m = cols < n_cols
    x = tl.load(logits + row * stride_r + cols, mask=m, other=float("-inf")).to(
        tl.float32
    )
    e = tl.exp(x - row_max)
    bucket = ((x - row_max) * INV_LN2 - LO) / STEP
    bucket = tl.minimum(tl.maximum(bucket, 0.0), N_BINS - 1.0)
    tl.atomic_add(hist + row * N_BINS + bucket.to(tl.int32), e, mask=m)


@triton.jit
def _top_p_amax_v2_kernel(pmax, amax, NBLK, NBLK_P2: tl.constexpr):
    row = tl.program_id(0)
    bi = tl.arange(0, NBLK_P2)
    p = tl.load(pmax + row * NBLK + bi, mask=bi < NBLK, other=float("-inf"))
    mx = tl.max(p, axis=0)
    tl.store(amax + row, tl.where(mx > -3.0e38, mx, 0.0))


@triton.jit
def _top_p_threshold_v2_kernel(
    hist,
    amax,
    p_ptr,
    thresh_out,
    N_BINS: tl.constexpr,
    LO: tl.constexpr,
    STEP: tl.constexpr,
    LN2: tl.constexpr,
):
    """One program per row: forward exclusive cumsum, count, emit the cutoff."""
    row = tl.program_id(0)
    bins = tl.arange(0, N_BINS)
    h = tl.load(hist + row * N_BINS + bins).to(tl.float32)
    total = tl.sum(h, axis=0)
    excl = tl.cumsum(h, axis=0) - h
    target = (1.0 - tl.load(p_ptr + row)) * total
    index = tl.sum((excl <= target).to(tl.int32), axis=0) - 1
    tl.store(
        thresh_out + row, tl.load(amax + row) + (LO + index.to(tl.float32) * STEP) * LN2
    )


@triton.jit
def _top_p_mask_v2_kernel(src, dst, thresh, n_cols, stride_r, BLOCK: tl.constexpr):
    """dst = src where src >= thresh[row] else -inf, grid (rows, NBLK).

    Row-major rather than a flat element grid: n_cols is not a multiple of
    BLOCK, so a flat block would straddle two rows and read the wrong threshold.
    """
    row = tl.program_id(0)
    blk = tl.program_id(1)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    m = cols < n_cols
    x = tl.load(src + row * stride_r + cols, mask=m, other=0.0)
    t = tl.load(thresh + row)
    tl.store(dst + row * stride_r + cols, tl.where(x < t, float("-inf"), x), mask=m)


def _get_scratch_v2(logits: torch.Tensor, n_bins: int, nblk: int) -> dict:
    key = (logits.shape[0], logits.shape[1], logits.device, logits.dtype, n_bins, nblk)
    buf = _scratch_v2.get(key)
    if buf is None:
        rows, _ = logits.shape
        buf = {
            "pmax": torch.empty(rows, nblk, device=logits.device, dtype=torch.float32),
            "hist": torch.empty(
                rows, n_bins, device=logits.device, dtype=torch.float32
            ),
            "amax": torch.empty(rows, device=logits.device, dtype=torch.float32),
            "thresh": torch.empty(rows, device=logits.device, dtype=torch.float32),
            "p": torch.empty(rows, device=logits.device, dtype=torch.float32),
        }
        _scratch_v2[key] = buf
    return buf


def _top_p_threshold_v2(
    logits: torch.Tensor,
    p: torch.Tensor,
    n_bins: int,
    lo: float,
    step: float,
) -> torch.Tensor:
    rows, n_cols = logits.shape
    block = _V2_BLOCK
    nblk = triton.cdiv(n_cols, block)
    nblk_p2 = triton.next_power_of_2(nblk)
    buf = _get_scratch_v2(logits, n_bins, nblk)
    buf["p"].copy_(p.to(device=logits.device, dtype=torch.float32))

    out = torch.empty_like(logits)
    grid = (rows, nblk)
    _top_p_rowmax_v2_kernel[grid](
        logits, buf["pmax"], n_cols, logits.stride(0), nblk, block
    )
    buf["hist"].zero_()
    _top_p_mass_v2_kernel[grid](
        logits,
        buf["pmax"],
        buf["hist"],
        n_cols,
        logits.stride(0),
        nblk,
        nblk_p2,
        n_bins,
        lo,
        step,
        1.0 / _LN2,
        block,
    )
    _top_p_amax_v2_kernel[(rows,)](buf["pmax"], buf["amax"], nblk, nblk_p2)
    _top_p_threshold_v2_kernel[(rows,)](
        buf["hist"], buf["amax"], buf["p"], buf["thresh"], n_bins, lo, step, _LN2
    )
    _top_p_mask_v2_kernel[grid](
        logits, out, buf["thresh"], n_cols, logits.stride(0), block
    )
    return out


def top_p_threshold(
    logits: torch.Tensor,
    p: torch.Tensor,
    n_bins: int = _DEFAULT_N_BINS,
    lo: float = _DEFAULT_LO,
    hi: float = _DEFAULT_HI,
    block: int = 4096,
) -> torch.Tensor:
    """Mask `logits` for top-p sampling without sorting.

    Retains the cutoff bucket and all higher buckets, with remaining logits
    set to -inf. The input is unchanged.

    Args:
        logits: 2-D float32 tensor of shape (rows, vocab).
        p: scalar tensor or 1-D tensor of length `rows`, in (0, 1].
        n_bins: histogram resolution.  Higher places the cut more tightly, at
            the cost of the small per-row histogram; it does not affect the
            bandwidth-bound passes.
        lo, hi: bucket range in log2-probability, relative to the row maximum.

    Returns:
        A tensor of the same shape and dtype, with tokens below the threshold
        set to -inf.

    Raises:
        ValueError: if the input is not a 2-D float32 CUDA tensor, `p` has an
            incompatible shape, or the last dimension is not contiguous.
    """
    if logits.dim() != 2:
        raise ValueError(f"logits must be 2-D, got shape {tuple(logits.shape)}")
    if logits.dtype != torch.float32:
        raise ValueError(f"logits must be float32, got {logits.dtype}")
    if not logits.is_cuda:
        raise ValueError("logits must be on a CUDA device")
    if not logits.is_contiguous():
        # A non-contiguous last dimension would break the row addressing.
        if logits.stride(-1) != 1:
            raise ValueError("logits must have a contiguous last dimension")
        logits = logits.contiguous()

    rows, n_cols = logits.shape
    if n_cols == 0:
        return logits.clone()

    p = torch.as_tensor(p)
    if p.numel() == 1:
        p = p.reshape(1).expand(rows)
    elif p.numel() != rows:
        raise ValueError(f"p must be scalar or have {rows} elements, got {p.numel()}")

    n_bins = int(n_bins)
    step = (hi - lo) / n_bins
    # Use the blocked histogram for smaller batches.
    if rows <= _V2_MAX_ROWS:
        return _top_p_threshold_v2(logits, p, n_bins, lo, step)
    buf = _get_scratch(logits, n_bins)
    buf["p"].copy_(p.to(device=logits.device, dtype=torch.float32))

    _top_p_mass_kernel[(rows,)](
        logits,
        buf["e"],
        buf["idx"],
        buf["amax"],
        n_cols,
        logits.stride(0),
        n_bins,
        lo,
        step,
        1.0 / _LN2,
        block,
    )
    # sum over the histogram equals sum(exp) exactly, every token lands in a
    # bucket, so the total mass comes out of the histogram for free.
    buf["hist"].zero_()
    buf["hist"].scatter_add_(1, buf["idx"], buf["e"])
    _top_p_threshold_kernel[(rows,)](
        buf["hist"],
        buf["amax"],
        buf["p"],
        buf["thresh"],
        n_bins,
        lo,
        step,
        _LN2,
    )
    return logits.masked_fill(logits < buf["thresh"].unsqueeze(1), float("-inf"))
