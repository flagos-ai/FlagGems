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

"""Kunlunxin reverse cumulative sum (cumsum backward).

``cumsum``'s gradient is the inclusive suffix sum of the upstream gradient
along the reduce axis, ``dL/dx_i = sum_{j >= i} dL/dy_j``.  The common kernel
walks that axis as the first tile axis of a 2D ``tl.cumsum``, which this
backend lowers incorrectly (2D axis-0 scans mis-compute; only 1D tiles and the
minor axis of a 2D tile are usable), so the whole operator fails numerically.
Its long-axis path also splits the reduce axis into one program per
(outer, inner tile, chunk), which at ``BLOCK_I=4`` means ~1e9 programs for a
``1024 x 65536`` row set.

This implementation normalizes the problem to ``M`` contiguous rows of length
``N`` (the reduce axis moved last) and computes each row's suffix sum with
either

* one 1D :func:`tl.cumsum` per row when the row is short, or
* a prefix sum as a matmul, ``x @ L`` with ``L[j, k] = 1`` for ``j >= k``,
  walked from the last group of ``G`` columns backwards while a register
  ``carry`` holds the sum of every later group.

``tl.dot`` is the only fast scan primitive here (``tl.cumsum`` is lane-scalar
and roughly an order of magnitude slower per element than the vendor scan), so
every benchmark shape takes the matmul path.  The triangular matrix is
materialized once per ``(G, device, dtype)`` and cached, exactly like the
forward ``cumsum`` row-block kernel.

Neither kernel masks a wide load: the scan/``tl.dot`` inputs are unmasked and
either the lengths are exact multiples of the tile, or the caller zero-pads
into a scratch buffer (non-multiple lengths, or fewer than ``BM`` rows).  This
is the same constraint the forward ``cumsum`` kernels document.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


# Short rows are one program each (one 1D scan per row).  ``TILE_N`` is never
# below 64: ``tl.cumsum`` mis-computes on 8/32-lane tiles on this backend
# (measured), and the forward ``cumsum`` row kernel uses the same floor.
_ROW_MAX_N = 1024
_MIN_SCAN_TILE = 64

# Matmul tile budgets in fp32 lanes: ``BM`` rows times ``G`` group columns plus
# the ``G x G`` triangular matrix.  One group per row needs no carry, so a much
# wider row block fits; a group loop costs extra registers (same split as the
# forward ``cumsum`` row-block kernel's ``_mm_plan``).
_MM_FLAT_BUDGET = 200_000
_MM_LOOP_BUDGET = 32_768
_MM_BM_CAND = (128, 64, 32, 16)
# The fp16 kernel feeds ``tl.dot`` narrow operands directly; this tile is the
# wide 256-column variant the forward ``cumsum`` kernel measured as its best
# fp16 plan.
_MM_F16_G = 256
_MM_F16_BM = 128

# Zero-padded fallback group width for lengths that are not a tile multiple.
_PAD_G = 128

_TRIL_CACHE = {}


@triton.jit
def _fill_lower_triangle(out_ptr, width: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = offsets // width >= offsets % width
    tl.store(out_ptr + offsets, values, mask=offsets < width * width)


def _tril_ones(g, device, dtype):
    """Ones on and below the diagonal, cached per (width, device, dtype)."""
    key = (g, device, dtype)
    u = _TRIL_CACHE.get(key)
    if u is None:
        u = torch.empty((g, g), dtype=dtype, device=device)
        _fill_lower_triangle[(triton.cdiv(g * g, 256),)](u, g, BLOCK=256)
        _TRIL_CACHE[key] = u
    return u


@libentry()
@triton.jit
def cumsum_backward_row_kernel(
    grad_ptr,
    grad_in_ptr,
    N,
    TILE_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """One contiguous row per program: ``sum(x) - cumsum(x) + x`` is its
    inclusive suffix sum, so the reverse scan needs no flipped tile.  A single
    1D ``tl.cumsum`` is the only scan shape this backend lowers correctly."""
    row = ext.program_id(0)
    base = row * N
    offs = tl.arange(0, TILE_N)
    if NEED_MASK:
        mask = offs < N
        x = tl.load(grad_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(grad_ptr + base + offs).to(tl.float32)
    y = tl.sum(x, axis=0) - tl.cumsum(x, axis=0) + x
    if NEED_MASK:
        tl.store(
            grad_in_ptr + base + offs,
            y.to(grad_in_ptr.dtype.element_ty),
            mask=mask,
        )
    else:
        tl.store(grad_in_ptr + base + offs, y.to(grad_in_ptr.dtype.element_ty))


@libentry()
@triton.jit
def cumsum_backward_mm_kernel(
    grad_ptr,
    grad_in_ptr,
    tril_ptr,
    N,
    NG,
    G: tl.constexpr,
    BM: tl.constexpr,
    F16: tl.constexpr,
):
    """Suffix sum of ``BM`` rows in groups of ``G`` columns.

    ``x @ L`` gives the inclusive suffix sum inside one group, and the loop
    walks groups from the last to the first adding the running ``carry`` (the
    sum of every later group), so each element is read and written once.
    ``F16`` keeps the operand dtype for the fp16 dot (every ``L`` entry is an
    exact 1.0 and ``tl.dot`` accumulates in fp32); other dtypes up-cast first,
    matching the precision the kernel would get from a fp32 scan.
    """
    pid = ext.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    kk = tl.arange(0, G)
    jj = tl.arange(0, G)
    if F16:
        tri = tl.load(tril_ptr + jj[:, None] * G + kk[None, :])
    else:
        tri = tl.load(tril_ptr + jj[:, None] * G + kk[None, :]).to(tl.float32)
    carry = tl.zeros([BM], dtype=tl.float32)
    for step in range(0, NG):
        cols = (NG - 1 - step) * G + kk
        if F16:
            x = tl.load(grad_ptr + rm[:, None] * N + cols[None, :])
            y = tl.dot(x, tri) + carry[:, None]
            tl.store(
                grad_in_ptr + rm[:, None] * N + cols[None, :],
                y.to(grad_in_ptr.dtype.element_ty),
            )
            carry = carry + tl.sum(x.to(tl.float32), axis=1)
        else:
            x = tl.load(grad_ptr + rm[:, None] * N + cols[None, :]).to(tl.float32)
            y = tl.dot(x, tri, input_precision="ieee") + carry[:, None]
            tl.store(
                grad_in_ptr + rm[:, None] * N + cols[None, :],
                y.to(grad_in_ptr.dtype.element_ty),
            )
            carry = carry + tl.sum(x, axis=1)


def _mm_plan(m, n, f16):
    """``(G, BM)`` for the exact-multiple matmul path, or ``None``.

    ``G`` must be a power of two that divides ``N`` because the kernel is
    unmasked; ``BM`` must divide ``M`` for the same reason.  Measured plan on
    the P800 core shapes: ``N == 256`` prefers a 64-row block (a 128-row block
    is slower there), ``N >= 512`` prefers ``G = 128, BM = 128``, and fp16
    takes the wide 256-column group with 128 rows (1.96x at 1024x65536 against
    1.86x at G=128, both above the fp32 plan).
    """
    if n < 64:
        return None
    if n <= 256 and (n & (n - 1)) == 0:
        g = n
    elif f16 and n % _MM_F16_G == 0 and m >= _MM_F16_BM:
        g = _MM_F16_G
    elif n % 128 == 0:
        g = 128
    elif n % 64 == 0:
        g = 64
    else:
        return None
    ng = n // g
    budget = _MM_FLAT_BUDGET if ng == 1 else _MM_LOOP_BUDGET
    cand = (64, 32, 16) if (g == _MM_F16_G and ng == 1) else _MM_BM_CAND
    for bm in cand:
        if bm > m or m % bm:
            continue
        lanes = bm * g + g * g
        if lanes <= budget or (f16 and g == _MM_F16_G and bm == _MM_F16_BM):
            return g, bm
    return None


def _pad_plan(m, n):
    """``(G, BM, Mpad, Npad)`` for the zero-padded fallback.

    Only reached for a reduce length above ``_ROW_MAX_N`` that is not a tile
    multiple (and, defensively, for a row count below the smallest matmul
    block).  Padding the row count up to ``BM`` lets the same unmasked kernel
    run; the extra rows are discarded.
    """
    g = _PAD_G
    bm = _MM_BM_CAND[0]
    m_pad = (m + bm - 1) // bm * bm
    n_pad = (n + g - 1) // g * g
    return g, bm, m_pad, n_pad


def _launch_mm(grad, grad_in, m, n, g, bm, f16):
    f16 = f16 and grad.dtype is torch.float16
    tri_dtype = torch.float16 if f16 else torch.float32
    tri = _tril_ones(g, grad.device, tri_dtype)
    grid = (m // bm,)
    cumsum_backward_mm_kernel[grid](
        grad,
        grad_in,
        tri,
        n,
        n // g,
        G=g,
        BM=bm,
        F16=f16,
        num_warps=4,
        buffer_size_limit=2048,
    )


def cumsum_backward(grad_output, input, dim=None):
    """Reverse cumulative sum of ``grad_output`` along ``dim``.

    Args:
        grad_output: Gradient w.r.t. the ``cumsum`` output.
        input: Original input tensor (used only for shape/dtype/device).
        dim: Cumulative axis. When omitted the last dimension is used.

    Returns:
        Gradient w.r.t. the input, with the same shape and dtype as ``input``.
    """
    logger.debug("GEMS_KUNLUNXIN CUMSUM_BACKWARD")

    ndim = grad_output.ndim
    if ndim == 0:
        # A 0-D scan has a single element, so the suffix sum is the gradient.
        return grad_output.to(input.dtype).clone()

    if dim is None:
        dim = ndim - 1
    dim = int(dim) % ndim

    if input.numel() == 0:
        return torch.empty(input.shape, dtype=input.dtype, device=input.device)

    reduce_len = input.shape[dim]
    if reduce_len == 1:
        # The suffix sum of a length-1 axis is the element itself.
        return grad_output.to(input.dtype).reshape(input.shape).contiguous()
    if grad_output.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        # Only floating-point inputs carry a gradient; the supported set
        # matches the sibling cumsum/cumprod backward kernels.
        raise TypeError(f"unsupported dtype for cumsum_backward: {grad_output.dtype}")

    # Normalize to [M, N] rows with the reduce axis last so every kernel scans
    # a contiguous row; the result is moved back to the input layout below.
    if dim == ndim - 1:
        rows = grad_output.contiguous()
        moved = False
    else:
        rows = grad_output.movedim(dim, -1).contiguous()
        moved = True
    n = rows.shape[-1]
    m = rows.numel() // n

    f16 = grad_output.dtype is torch.float16
    plan = _mm_plan(m, n, f16)
    with torch_device_fn.device(grad_output.device):
        if plan is not None:
            g, bm = plan
            out = torch.empty((m, n), dtype=input.dtype, device=input.device)
            _launch_mm(rows, out, m, n, g, bm, f16)
        elif n <= _ROW_MAX_N:
            tile = max(_MIN_SCAN_TILE, triton.next_power_of_2(n))
            out = torch.empty((m, n), dtype=input.dtype, device=input.device)
            cumsum_backward_row_kernel[(m,)](
                rows,
                out,
                n,
                TILE_N=tile,
                NEED_MASK=int(tile != n),
                num_warps=4,
                buffer_size_limit=2048,
            )
        else:
            # Length (or row count) not a tile multiple: zero-pad a scratch
            # buffer so no kernel ever masks a wide load, then keep [M, N].
            g, bm, m_pad, n_pad = _pad_plan(m, n)
            padded = torch.zeros((m_pad, n_pad), dtype=rows.dtype, device=rows.device)
            padded[:m, :n] = rows.reshape(m, n)
            out_pad = torch.empty(
                (m_pad, n_pad), dtype=input.dtype, device=input.device
            )
            _launch_mm(padded, out_pad, m_pad, n_pad, g, bm, f16)
            out = out_pad[:m, :n].contiguous()

    if moved:
        # ``rows`` was input.shape with ``dim`` moved last; undo that move.
        out = out.reshape(
            [input.shape[i] for i in range(ndim) if i != dim] + [n]
        ).movedim(-1, dim)
    return out.reshape(input.shape).contiguous()


__all__ = ["cumsum_backward"]
