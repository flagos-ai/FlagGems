# Copyright 2026, The FlagOS Contributors.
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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Backward of the row renormalization performed by ``aten::embedding_renorm_``.
#
# ``aten::embedding_renorm_`` has no derivative registered in ATen and no
# ``embedding_renorm_backward`` schema exists (this Torch build: 2.8.0a0;
# autograd raises ``NotImplementedError`` for ``embedding_renorm``).  The
# first-order gradient is therefore provided as an explicit entry point,
# same pattern as ``cumsum_backward`` / ``dot_backward`` /
# ``digamma_backward``.
#
# Forward map, per row ``x`` selected by ``indices``:
#
#     n = (sum_j |x_j|^p)^(1/p)
#     y = x * c,  c = max_norm / (n + eps)   if n > max_norm
#     y = x                               otherwise
#
# The VJP of that row map, for upstream gradient ``g``:
#
#     grad_weight = c * g - C * T * |x|^(p-1) * sign(x)
#     T = sum_j g_j x_j
#     C = max_norm / (n + eps)^2 * n^(1-p)
#
# Rows outside ``indices`` propagate ``g`` unchanged.  A per-row uint8 flag
# array (zero-fill + scatter of indices) drives the row-tiled fused kernel
# in a single pass over V rows; duplicate index writers store the same
# byte so there is no race.  The fused path is dispatched when
# ``num_indices * D >= 1e6``; smaller cases use the per-index row kernel
# (BLOCK_D = next_power_of_2(D), num_warps = min(4, BLOCK_D // 64)).
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def _copy_kernel(src, dst, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    tl.store(dst + offs, tl.load(src + offs, mask=mask), mask=mask)


@libentry()
@triton.jit
def _zero_i8(ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(ptr + offs, tl.zeros([BLOCK], dtype=tl.int8), mask=mask)


@libentry()
@triton.jit
def _mark_i8(ptr, idx_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    i = tl.load(idx_ptr + offs, mask=mask, other=0)
    tl.store(ptr + i, tl.full([BLOCK], 1, tl.int8), mask=mask)


@triton.jit
def _p2(base, e):
    # base ** e via exp2/log2; the caller guards base == 0 (log2(0) = -inf
    # would poison the multiply with NaN before exp2 clamps it back).
    return tl.exp2(e * tl.log2(base))


@triton.jit
def _p2_safe(base, e):
    # base ** e with base == 0 defined as 0 (for any exponent, including 0).
    is_zero = base == 0.0
    safe = tl.where(is_zero, 1.0, base)
    return tl.where(is_zero, 0.0, tl.exp2(e * tl.log2(safe)))


@libentry()
@triton.jit
def _renorm_bwd_row(
    weight_ptr,
    grad_ptr,
    out_ptr,
    idx_ptr,
    D,
    max_norm,
    p,
    BLOCK_D: tl.constexpr,
    IS_P2: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.load(idx_ptr + pid)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    base = row * D

    x = tl.load(weight_ptr + base + offs, mask=m, other=0.0)
    g = tl.load(grad_ptr + base + offs, mask=m, other=0.0)

    if IS_FP64:
        fdt: tl.constexpr = tl.float64
        xw = x
        gw = g
    else:
        fdt: tl.constexpr = tl.float32
        xw = x.to(tl.float32)
        gw = g.to(tl.float32)

    one = tl.zeros([], dtype=fdt) + 1.0
    zero = tl.zeros([], dtype=fdt)

    if IS_P2:
        n = tl.sqrt(tl.sum(xw * xw, axis=0))
    else:
        n = _p2_safe(tl.sum(_p2_safe(tl.abs(xw), p), axis=0), 1.0 / p)

    denom = n + 1e-7
    rescaled = n > max_norm
    c = tl.where(rescaled, max_norm / denom, one)

    if IS_P2:
        coef = tl.where(rescaled, (max_norm / (denom * denom)) * (one / n), zero)
        t = tl.sum(gw * xw, axis=0)
        grad = c * gw - coef * t * xw
    else:
        coef = tl.where(
            rescaled, (max_norm / (denom * denom)) * _p2_safe(n, 1.0 - p), zero
        )
        sgn = tl.where(xw > 0, one, tl.where(xw < 0, -one, zero))
        apm = _p2_safe(tl.abs(xw), p - 1.0)
        t = tl.sum(gw * xw, axis=0)
        grad = c * gw - coef * t * apm * sgn

    tl.store(out_ptr + base + offs, grad.to(g.dtype), mask=m)


@libentry()
@triton.jit
def _renorm_bwd_fused(
    weight_ptr,
    grad_ptr,
    out_ptr,
    flags_ptr,
    V,
    D,
    max_norm,
    p,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_P2: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_D)
    rmask = rows < V
    cmask = cols < D
    m2 = rmask[:, None] & cmask[None, :]
    off = rows[:, None] * D + cols[None, :]

    g = tl.load(grad_ptr + off, mask=m2, other=0.0)
    fl = tl.load(flags_ptr + rows, mask=rmask, other=0)
    sel = (fl != 0)[:, None] & m2

    x = tl.load(weight_ptr + off, mask=sel, other=0.0)

    if IS_FP64:
        fdt: tl.constexpr = tl.float64
        xw = x
        gw = g
    else:
        fdt: tl.constexpr = tl.float32
        xw = x.to(tl.float32)
        gw = g.to(tl.float32)

    one = tl.zeros([], dtype=fdt) + 1.0
    zero = tl.zeros([], dtype=fdt)

    if IS_P2:
        n = tl.sqrt(tl.sum(xw * xw, axis=1))
    else:
        n = _p2_safe(tl.sum(_p2_safe(tl.abs(xw), p), axis=1), 1.0 / p)

    n_safe = tl.maximum(n, 1.0e-30)
    denom = n + 1e-7
    rescaled = (n > max_norm)[:, None]
    c = tl.where(rescaled, max_norm / denom[:, None], one)

    if IS_P2:
        coef = tl.where(
            rescaled,
            (max_norm / (denom * denom))[:, None] * (one / n_safe)[:, None],
            zero,
        )
        t = tl.sum(gw * xw, axis=1)
        grad = c * gw - coef * t[:, None] * xw
    else:
        coef = tl.where(
            rescaled,
            (max_norm / (denom * denom))[:, None] * _p2_safe(n_safe, 1.0 - p)[:, None],
            zero,
        )
        sgn = tl.where(xw > 0, one, tl.where(xw < 0, -one, zero))
        apm = _p2_safe(tl.abs(xw), p - 1.0)
        t = tl.sum(gw * xw, axis=1)
        grad = c * gw - coef * t[:, None] * apm * sgn

    res = tl.where(sel, grad.to(g.dtype), g)
    tl.store(out_ptr + off, res, mask=m2)


def embedding_renorm_backward(grad_output, weight, indices, max_norm, norm_type):
    """VJP of the row renormalization performed by ``aten::embedding_renorm_``.

    Given the upstream gradient of the renormed weight and the forward inputs,
    return the gradient of the original weight rows. See the module docstring
    for the formula.
    """
    logger.debug("GEMS_ENFLAME_GCU400 EMBEDDING_RENORM_BACKWARD")
    with torch_device_fn.device(weight.device):
        out = _embedding_renorm_backward_impl(
            grad_output, weight, indices, max_norm, norm_type
        )
    return out


def _embedding_renorm_backward_impl(grad_output, weight, indices, max_norm, norm_type):
    # The copy/row/fused kernels address grad_output and weight with flat
    # row-major offsets and indices with flat element offsets, so every input
    # must be materialized contiguous first: autograd can hand us a grad_output
    # with broadcast (stride-0) or transposed strides, and empty_like would
    # otherwise preserve those strides while the kernels write flat.
    grad_output = grad_output.contiguous()
    weight = weight.contiguous()
    indices = indices.contiguous()
    out = torch.empty_like(grad_output)
    V, D = weight.shape
    n_idx = indices.numel()
    p = float(norm_type)
    is_p2 = p == 2.0
    is_fp64 = weight.dtype == torch.float64
    block_d = triton.next_power_of_2(max(int(D), 1))

    if n_idx * int(D) >= 1000000:
        # Single fused pass: one read of grad_output, one write of out.
        BLOCK_ROWS = max(1, 2048 // block_d)
        flags = torch.empty(V, dtype=torch.int8, device=weight.device)
        ZB = 1024
        _zero_i8[(triton.cdiv(V, ZB),)](flags, V, BLOCK=ZB, num_warps=4)
        MB = 1024
        _mark_i8[(triton.cdiv(n_idx, MB),)](
            flags, indices, n_idx, BLOCK=MB, num_warps=4
        )
        elems = BLOCK_ROWS * block_d
        nw = max(1, min(8, elems // 512))
        # GCU400 miscompiles the 2D tile store for BLOCK_ROWS == 4 with num_warps >= 4 (Sip fault).
        if BLOCK_ROWS == 4 and nw > 2:
            nw = 2
        _renorm_bwd_fused[(triton.cdiv(V, BLOCK_ROWS),)](
            weight,
            grad_output,
            out,
            flags,
            V,
            int(D),
            float(max_norm),
            p,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_D=block_d,
            IS_P2=is_p2,
            IS_FP64=is_fp64,
            num_warps=nw,
        )
        return out

    numel = out.numel()
    if numel > 0:
        # Pure copy kernel: 4096 elements per program amortises the launch
        # overhead on the tiny tables where this path runs.
        BLOCK = 4096
        _copy_kernel[(triton.cdiv(numel, BLOCK),)](
            grad_output, out, numel, BLOCK=BLOCK, num_warps=4
        )
    if n_idx > 0:
        nw = max(1, min(4, block_d // 64))
        _renorm_bwd_row[(n_idx,)](
            weight,
            grad_output,
            out,
            indices,
            int(D),
            float(max_norm),
            p,
            BLOCK_D=block_d,
            IS_P2=is_p2,
            IS_FP64=is_fp64,
            num_warps=nw,
        )
    return out


class EmbeddingRenormFunction(torch.autograd.Function):
    """``embedding_renorm_`` forward paired with the Triton VJP above.

    ``aten::embedding_renorm_`` has no derivative registered in ATen (an
    in-place op; ATen autograd raises for it), so the FlagGems forward must be
    paired with an ``autograd.Function`` to make the fused backward reachable
    through ``flag_gems.embedding_renorm_``.
    """

    @staticmethod
    def forward(ctx, weight, indices, max_norm, norm_type):
        from .embedding_renorm_ import _embedding_renorm_impl

        # The forward renormalizes ``weight`` rows IN PLACE, so by the time
        # backward runs, ``weight`` already holds post-mutation values. The
        # VJP is a function of the PRE-mutation row values, so save a snapshot
        # clone taken before the kernel mutates the tensor.
        ctx.save_for_backward(weight.clone(), indices)
        ctx.max_norm = max_norm
        ctx.norm_type = norm_type
        return _embedding_renorm_impl(weight, indices, max_norm, norm_type)

    @staticmethod
    def backward(ctx, grad_output):
        weight, indices = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        grad = embedding_renorm_backward(
            grad_output, weight, indices, ctx.max_norm, ctx.norm_type
        )
        return grad, None, None, None
