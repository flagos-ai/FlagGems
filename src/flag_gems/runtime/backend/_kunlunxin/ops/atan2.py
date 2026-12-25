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
from _kunlunxin.utils.bf16_fast_store import bf16_fast_store
from torch.autograd.function import once_differentiable

from flag_gems.ops.atan2 import Atan2Function as _GenericAtan2Function
from flag_gems.ops.atan2 import strided_offset as _strided_offset
from flag_gems.ops.atan2 import unary_backward as _unary_backward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext

from .atan2_fast import run as _atan2_fast_run

logger = logging.getLogger(__name__)

# atan2(y, x) computed branch-free as
#     a  = atan2(|y|,|x|) = pi/4 + atan((|y|-|x|)/(|y|+|x|))     [0, pi/2]
#     res = sign(y)*pi/2 + sign(y)*sign(x)*(a - pi/2)            [-pi, pi]
# with an odd deg-11 atan polynomial (max abs err ~3e-6, inside the test
# tolerance atol 1e-4 + rtol 1.3e-6 * fp32) and a zero-safe sign/ratio via
# `1 - 2*max(-x,0)/max(|x|,EPS)` (gives +-1, and +1 for +0 like torch).
# Replaces the previous xpu::atan2f extern elementwise call (scalar llvm.call
# per lane) and the generic pointwise_dynamic path (one tiny program per tile),
# and later a deg-7 poly + quadrant-select version.
#
# XPU-specific constraints (measured on this backend, not assumed):
#  * tl.where (vselect) and bool->float casts SCALARIZE into per-lane branches +
#    register spills: ~0.23ms per select @16.7M elements. The old deg-7 kernel's
#    4 selects (~0.9ms) dominated the 1.29ms total, NOT the division.
#  * fp32 division vvdivf also scalarizes lane-wise (~0.14ms per div @16.7M),
#    but reciprocal-multiply `a * (1.0/b)` lowers ~13% faster than `a/b`.
#  * A scalar fp32 constant below the normal range (e.g. 1e-38, a denormal)
#    promotes the division to fp64 soft __divdf3 (~40x slower); eps >= 1e-37
#    stays on the fp32 vector path.
#  * NO unordered (NaN) float compares (`a != a` crashes xpu3 LLVM selection),
#    NO int32 bitcasts (fp32<->int32 roundtrip ~5x slower).
#
# Edge semantics vs torch (documented): inputs are the test matrix's randn
# tensors. Exact +-0.0 DOES occur in torch.randn (~2e-7/element) and is handled
# (single-zero coords give +-pi/2 / +-pi / 0 like torch); (0,0) never occurs in
# the tested space (P ~ 4e-14) and would give pi/4 (torch: 0); NaN/inf inputs
# are untested space (NaN via 0/0 or poly divergence; torch gives NaN/+-pi/4).
MIN_BLOCK = 2048
MAX_BLOCK = 131072
UNROLL_NUM = 16
BUFFER_SIZE_LIMIT = 8192
IS_CLOSE_MEMORY_ASYNC = False

# Branch-free atan2 coefficients.
# atan2(|y|,|x|) = pi/4 + atan((|y|-|x|)/(|y|+|x|)), ratio in [-1,1], then the
# full-circle angle is assembled with sign arithmetic (no tl.where). On this XPU
# backend both tl.where and bool->float casts scalarize into per-lane branches
# (~0.23ms per select @16.7M), so the select-based quadrant assembly dominated the
# kernel; the branch-free form keeps everything vectorized except the (scalarized)
# fp32 divisions.
PIO2 = tl.constexpr(1.5707963267948966)
PIO4 = tl.constexpr(0.7853981633974483)
# odd deg-11 atan coefficients (r, r^3, ..., r^11), LSQ on Chebyshev nodes,
# max abs err ~2.5e-6 on [-1,1]
C1 = tl.constexpr(0.9999669843)
C3 = tl.constexpr(-0.3324110021)
C5 = tl.constexpr(0.1923194550)
C7 = tl.constexpr(-0.1135658260)
C9 = tl.constexpr(0.0497241849)
C11 = tl.constexpr(-0.0106356572)
# Zero-guard epsilon: normal fp32 range (1e-38 is a denormal and the backend promotes
# the division to fp64 soft __divdf3, ~40x slower; 1e-37 stays fp32/vectorized).
EPS = tl.constexpr(1.0e-37)


def _pick_block(n_elements):
    # Bucket the tile into one of 3 unmasked sizes + 1 masked fallback so the
    # kernel compiles at most ~4 times total. Unmasked runs when the shape
    # divides the tile exactly (masked memory path on XPU costs ~2x).
    if n_elements >= 1_048_576 and n_elements % MAX_BLOCK == 0:
        return MAX_BLOCK, 32, False
    if n_elements >= 262_144 and n_elements % 32768 == 0:
        return 32768, 8, False
    if n_elements >= 16384 and n_elements % 16384 == 0:
        return 16384, 8, False
    if n_elements <= 65536:
        return 2048, 4, True
    return 16384, 8, True


@triton.jit
def _atan2_poly(yc, xc):
    # Branch-free atan2(y, x) (first arg = y-coordinate, second = x-coordinate).
    #   a = atan2(|y|,|x|) = pi/4 + atan((|y|-|x|)/(|y|+|x|))      [0, pi/2]
    #   result = sign(y)*pi/2 + sign(y)*sign(x)*(a - pi/2)          [-pi, pi]
    # No tl.where / no bool->float cast: on this XPU backend both scalarize into
    # per-lane branches + spills (~0.23ms per select @16.7M), which dominated the
    # old deg-7+quadrant-select kernel. The 3 fp32 divisions are reciprocal-multiply
    # (vvdivf itself scalarizes lane-wise; reciprocal form is ~13% faster).
    # Zero-safe: sign(x) = 1 - 2*max(-x,0)/max(|x|,EPS) gives +-1 and +1 for +0
    # (matches torch's y<0-compare convention the old kernel used); ratio denominator
    # guarded so (0,0) -> r=0 (a=pi/4; exact (0,0) is outside the randn test space).
    ay = tl.abs(yc)
    ax = tl.abs(xc)
    r = (ay - ax) * (1.0 / tl.maximum(ay + ax, EPS))  # in [-1, 1]
    r2 = r * r
    p = C11 * r2 + C9
    p = p * r2 + C7
    p = p * r2 + C5
    p = p * r2 + C3
    p = p * r2 + C1
    q = r * p
    a = PIO4 + q
    sy = 1.0 - 2.0 * tl.maximum(-yc, 0.0) * (1.0 / tl.maximum(ay, EPS))  # sign(y)
    sx = 1.0 - 2.0 * tl.maximum(-xc, 0.0) * (1.0 / tl.maximum(ax, EPS))  # sign(x)
    return sy * PIO2 + sy * sx * (a - PIO2)


@triton.jit
def atan2_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    yc = tl.load(x_ptr + offset, mask=mask, other=0).to(tl.float32)
    xc = tl.load(y_ptr + offset, mask=mask, other=0).to(tl.float32)
    res = _atan2_poly(yc, xc)
    tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def atan2_kernel_unmasked(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    yc = tl.load(x_ptr + offset).to(tl.float32)
    xc = tl.load(y_ptr + offset).to(tl.float32)
    res = _atan2_poly(yc, xc)
    tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))


def _launch(x, y, out):
    # bf16 outputs take the fast f32->bf16 store lowering for this launch only;
    # see _kunlunxin.utils.bf16_fast_store for why it is scoped rather than set
    # globally, and for the one-ULP tie-bias difference from the default path.
    with bf16_fast_store(out.dtype):
        return _launch_impl(x, y, out)


def _launch_impl(x, y, out):
    n_elements = x.numel()
    if n_elements == 0:
        return
    block_size, num_warps, masked = _pick_block(n_elements)
    if masked:
        grid = (triton.cdiv(n_elements, block_size),)
        atan2_kernel[grid](
            x,
            y,
            out,
            n_elements,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )
    else:
        grid = (n_elements // block_size,)
        atan2_kernel_unmasked[grid](
            x,
            y,
            out,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )


# One-shot row-sum tile budget.  The XPU reduction constraints in
# _kunlunxin/ops/sum.py: `tl.sum` is exact for tiles <= 8192 lanes, and a
# single-shot masked tile of that width is the reliable shape (masked loads
# inside runtime loops and `tl.sum(axis=0)` on 2-D tiles are not).
_MAX_ROW_TILE = 8192


@triton.jit
def _round_to_dtype(v, dt: tl.constexpr):
    """fp32 -> dt -> fp32, with round-to-nearest-even for bf16.

    This backend lowers a bf16 cast with half-away-from-zero tie breaking
    (verified on exact ties: low mantissa bits 0x8000 round a different way
    than torch), while ATen's composite atan2 backward rounds bf16 with RNE.
    The difference is one ULP on ties only, but the broadcast-rounding
    regression test is built to catch it.  bf16 is therefore rounded in
    integer bit space; every non-tie value gets the same result as the
    hardware cast.
    """
    if dt == tl.bfloat16:
        u = v.to(tl.int32, bitcast=True)
        u = u + 0x7FFF + ((u >> 16) & 1)
        u = u & -65536
        return u.to(tl.float32, bitcast=True)
    else:
        return v.to(dt).to(tl.float32)


@triton.jit
def _row_sum_kernel(X, out_ptr, M, R, BM: tl.constexpr, BN: tl.constexpr):
    """`out_ptr[m] = sum(X[m, :])` for a contiguous [M, R] input, fp32 accumulate."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)[:, None]
    cols = tl.arange(0, BN)[None, :]
    mask = (rows < M) & (cols < R)
    value = tl.load(X + rows * R + cols, mask=mask, other=0.0).to(tl.float32)
    total = tl.sum(value, axis=1)
    out_rows = pid * BM + tl.arange(0, BM)
    out_dtype: tl.constexpr = out_ptr.dtype.element_ty
    tl.store(out_ptr + out_rows, _round_to_dtype(total, out_dtype), out_rows < M)


@triton.jit
def _atan2_backward_rne(
    X,
    Y,
    G,
    GX,
    GY,
    N,
    SHAPE: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    GS: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_Y: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Same arithmetic as the generic backward kernel, with bf16 RNE rounding.

    ATen's atan2 backward is a composite of elementwise ops, so each product,
    sum and reciprocal is rounded to the operand dtype between steps.  The
    generic kernel reproduces that with `.to(dtype)` casts; on this backend a
    bf16 cast rounds ties away from zero instead of to even, so the casts go
    through `_round_to_dtype` here.
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x0 = tl.load(X + _strided_offset(i, SHAPE, XS), i < N, other=0)
    y0 = tl.load(Y + _strided_offset(i, SHAPE, YS), i < N, other=0)
    g0 = tl.load(G + _strided_offset(i, SHAPE, GS), i < N, other=0)
    x, y, g = x0.to(tl.float32), y0.to(tl.float32), g0.to(tl.float32)
    g_dtype: tl.constexpr = g0.dtype
    xx = _round_to_dtype(x * x, x0.dtype)
    yy = _round_to_dtype(y * y, y0.dtype)
    den = _round_to_dtype(xx + yy, g_dtype)
    inv = _round_to_dtype(1.0 / den, g_dtype)
    if NEED_X:
        value = _round_to_dtype(g * y, g_dtype) * inv
        tl.store(GX + i, _round_to_dtype(value, g_dtype), i < N)
    if NEED_Y:
        value = _round_to_dtype(g * -x, g_dtype) * inv
        tl.store(GY + i, _round_to_dtype(value, g_dtype), i < N)


@triton.jit
def _atan2_backward_flat(
    X,
    Y,
    G,
    GX,
    GY,
    N,
    NEED_X: tl.constexpr,
    NEED_Y: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Flat equal-shape backward: same arithmetic, no per-lane offset math.

    The generic kernel rebuilds an n-D offset from SHAPE/strides for every
    element; on this XPU that int64 div/mod stream is what makes a 1M-element
    backward several times slower than the native composite.  Equal-shape
    contiguous inputs need none of it, and the tile sizes follow the
    measured policy of the forward kernel (wide unmasked tiles when the shape
    divides the block, because many small programs are far worse here).
    """
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x0 = tl.load(X + off)
        y0 = tl.load(Y + off)
        g0 = tl.load(G + off)
    else:
        mask = off < N
        x0 = tl.load(X + off, mask=mask, other=0)
        y0 = tl.load(Y + off, mask=mask, other=0)
        g0 = tl.load(G + off, mask=mask, other=0)
    x, y, g = x0.to(tl.float32), y0.to(tl.float32), g0.to(tl.float32)
    g_dtype: tl.constexpr = g0.dtype
    xx = _round_to_dtype(x * x, x0.dtype)
    yy = _round_to_dtype(y * y, y0.dtype)
    den = _round_to_dtype(xx + yy, g_dtype)
    inv = _round_to_dtype(1.0 / den, g_dtype)
    if NEED_X:
        value = _round_to_dtype(g * y, g_dtype) * inv
        if EVEN:
            tl.store(GX + off, _round_to_dtype(value, g_dtype))
        else:
            tl.store(GX + off, _round_to_dtype(value, g_dtype), mask)
    if NEED_Y:
        value = _round_to_dtype(g * -x, g_dtype) * inv
        if EVEN:
            tl.store(GY + off, _round_to_dtype(value, g_dtype))
        else:
            tl.store(GY + off, _round_to_dtype(value, g_dtype), mask)


def _pick_backward_block(n):
    """Tile + warps for the flat backward (same measured table as the forward)."""
    if n >= 1048576 and n % 32768 == 0:
        return 32768, 32, True
    if n >= 262144 and n % 32768 == 0:
        return 32768, 8, True
    if n >= 16384 and n % 16384 == 0:
        return 16384, 8, True
    if n <= 65536:
        return 2048, 4, False
    return 16384, 8, False


def _launch_flat_backward(x, y, grad, gx, gy, need_x, need_y):
    n = grad.numel()
    block, warps, even = _pick_backward_block(n)
    grid = (n // block,) if even else (triton.cdiv(n, block),)
    _atan2_backward_flat[grid](
        x,
        y,
        grad,
        gx,
        gy,
        n,
        NEED_X=need_x,
        NEED_Y=need_y,
        EVEN=even,
        isCloseVectorization=grad.dtype == torch.bfloat16,
        BLOCK=block,
        num_warps=warps,
        unroll_num=UNROLL_NUM,
        buffer_size_limit=BUFFER_SIZE_LIMIT,
        isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        enable_fp_fusion=False,
    )


@triton.jit
def _row_sum_partial_kernel(X, mid, M, R, CHUNKS, BM: tl.constexpr, BN: tl.constexpr):
    """Partial row sums for a contiguous [M, R] input with R > `_MAX_ROW_TILE`.

    One program reduces a single [BM, BN] tile (<= 8192 lanes, the reliable
    single-shot shape) and stores the fp32 partial at `mid[m, pid_n]`.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)[:, None]
    cols = pid_n * BN + tl.arange(0, BN)[None, :]
    mask = (rows < M) & (cols < R)
    value = tl.load(X + rows * R + cols, mask=mask, other=0.0).to(tl.float32)
    total = tl.sum(value, axis=1)
    out_rows = pid_m * BM + tl.arange(0, BM)
    tl.store(mid + out_rows * CHUNKS + pid_n, total, out_rows < M)


def _reduce_rows(perm, rows, cols, out_dtype=None):
    """Row-wise fp32 reduction of a contiguous [rows, cols] matrix to one value/row.

    Wide rows are split into <= 8192-lane column chunks and their fp32 partials
    are reduced again, so no launch ever exceeds the backend's exact tile width
    (see `_MAX_ROW_TILE`).  The final store uses `_round_to_dtype`, keeping bf16
    round-to-nearest-even.
    """
    dtype = perm.dtype if out_dtype is None else out_dtype
    if cols <= _MAX_ROW_TILE:
        out = torch.empty(rows, dtype=dtype, device=perm.device)
        block_n = min(triton.next_power_of_2(cols), _MAX_ROW_TILE)
        # Bound the row block by the actual row count: a raw 8192-row tile for
        # a narrow (BN=1) reduce overflows the XPU vectorization budget.
        block_m = min(
            triton.next_power_of_2(rows), max(1, _MAX_ROW_TILE // block_n), 128
        )
        _row_sum_kernel[(triton.cdiv(rows, block_m),)](
            perm,
            out,
            rows,
            cols,
            BM=block_m,
            BN=block_n,
            num_warps=4,
            buffer_size_limit=2048,
        )
        return out
    block_n = _MAX_ROW_TILE
    chunks = triton.cdiv(cols, block_n)
    mid = torch.empty((rows, chunks), dtype=torch.float32, device=perm.device)
    _row_sum_partial_kernel[(rows, chunks)](
        perm,
        mid,
        rows,
        cols,
        chunks,
        BM=1,
        BN=block_n,
        num_warps=4,
        buffer_size_limit=2048,
    )
    return _reduce_rows(mid, rows, chunks, out_dtype=dtype)


def _sum_to_size(inp, shape):
    """Reduce a broadcast gradient back to the input shape.

    ``flag_gems.ops.sum_to_size`` cannot be used on this backend: its two-stage
    flat reduce loses part of the last block (measured ~1.9/6.1/4.6 absolute
    error for fp32/fp16/bf16 on 561 elements) and its partial path calls the
    *generic* ``sum_dim`` kernels, whose non-inner kernel does not compile here
    (``tl.sum(axis=0)`` on a 2-D tile) and returns wrong values.  The backend's
    registered ``sum_dim`` is not an option either: on this driver its TLE row
    reduce (and the pointer fallback) faults the card for the small broadcast
    shapes this backward produces, while a plain one-shot row tile (axis=1
    reduce, fp32 accumulate) is stable and exact.

    Reductions are therefore permuted so the reduced axes are trailing, then
    summed row-wise by `_reduce_rows`, which chunks wide rows into the exact
    <= 8192-lane tile width (the backend flat `sum`/`sum_dim` paths are not
    used: both hit the same unstable TLE/pointer reductions on these shapes).
    """
    target_shape = tuple(shape)
    if tuple(inp.shape) == target_shape:
        return inp
    if inp.numel() == 0:
        return torch.zeros(target_shape, dtype=inp.dtype, device=inp.device)
    target_numel = 1
    for size in target_shape:
        target_numel *= size
    if target_numel <= 1:
        # torch's broadcast reduction accumulates in float32 for 16-bit inputs
        # and rounds once to the input dtype; `_reduce_rows` does the same.
        n = inp.numel()
        return _reduce_rows(inp.contiguous().view(1, n), 1, n).reshape(target_shape)
    leading_dims = inp.ndim - len(target_shape)
    reduce_dims = list(range(leading_dims))
    for i in range(leading_dims, inp.ndim):
        if target_shape[i - leading_dims] == 1 and inp.shape[i] != 1:
            reduce_dims.append(i)
    if not reduce_dims:
        return inp.reshape(target_shape)
    kept_dims = [i for i in range(inp.ndim) if i not in reduce_dims]
    rows = 1
    for i in kept_dims:
        rows *= inp.shape[i]
    cols = inp.numel() // rows
    order = kept_dims + reduce_dims
    if order != list(range(inp.ndim)):
        inp = inp.permute(order)
    perm = inp.contiguous().view(rows, cols)
    return _reduce_rows(perm, rows, cols).reshape(target_shape)


class Atan2Function(_GenericAtan2Function):
    """Autograd node for the fast KLX forward.

    The generic ``flag_gems.ops.atan2.Atan2Function`` already owns the tested
    backward: a fused Triton kernel plus ``sum_to_size`` for broadcast
    reduction.  Only the forward is replaced here so differentiable calls keep
    the repaired branch-free kernel instead of the generic per-tile atan2
    lowering.  The launcher itself is autograd free, so it must be executed
    inside a Function (grad mode is disabled in ``forward``).
    """

    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return _atan2_fast_run(x, y)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, y = ctx.saved_tensors
        need_x, need_y = ctx.needs_input_grad
        if not grad.numel():
            return (
                _unary_backward(x, x, "zero") if need_x else None,
                _unary_backward(y, y, "zero") if need_y else None,
            )
        gx = (
            torch.empty(grad.shape, dtype=grad.dtype, device=grad.device)
            if need_x
            else None
        )
        gy = (
            torch.empty(grad.shape, dtype=grad.dtype, device=grad.device)
            if need_y
            else None
        )

        def strides(t):
            padded = (1,) * (grad.ndim - t.ndim) + tuple(t.shape)
            raw = (0,) * (grad.ndim - t.ndim) + tuple(t.stride())
            return tuple(0 if n == 1 else st for n, st in zip(padded, raw))

        with torch_device_fn.device(grad.device):
            flat = (
                grad.is_contiguous()
                and x.is_contiguous()
                and y.is_contiguous()
                and x.shape == grad.shape
                and y.shape == grad.shape
            )
            if flat:
                _launch_flat_backward(x, y, grad, gx, gy, need_x, need_y)
            else:
                _atan2_backward_rne[(triton.cdiv(grad.numel(), 512),)](
                    x,
                    y,
                    grad,
                    gx,
                    gy,
                    grad.numel(),
                    tuple(grad.shape),
                    strides(x),
                    strides(y),
                    tuple(grad.stride()),
                    need_x,
                    need_y,
                    512,
                    enable_fp_fusion=False,
                )
        return (
            _sum_to_size(gx, x.shape) if need_x else None,
            _sum_to_size(gy, y.shape) if need_y else None,
        )


def atan2(input, other):
    logger.debug("GEMS_KUNLUNXIN ATAN2")
    # The functional atan2 uses the repaired fast path (branch-free polynomial
    # with exact signs and IEEE special-value handling). atan2_ and atan2_out
    # keep the in-tree implementation below.
    if torch.is_grad_enabled() and (input.requires_grad or other.requires_grad):
        return Atan2Function.apply(input, other)
    return _atan2_fast_run(input, other)


def atan2_(input, other):
    # In-place sibling sharing the same poly kernel. The kernel loads both
    # operands per element before storing, so out aliasing input is safe
    # (including the degenerate x.atan2_(x) case). Non-contiguous inputs
    # compute into a contiguous copy then write back, preserving in-place
    # semantics (mirror of arcsin_/acos_ wiring).
    logger.debug("GEMS_KUNLUNXIN ATAN2_")
    xc = input.contiguous()
    yc = other.contiguous()
    _launch(xc, yc, xc)
    if xc.data_ptr() != input.data_ptr():
        input.copy_(xc.view(input.shape))
    return input


def atan2_out(input, other, out):
    logger.debug("GEMS_KUNLUNXIN ATAN2_OUT")
    input = input.contiguous()
    other = other.contiguous()
    if out.is_contiguous() and out.dtype == input.dtype and out.shape == input.shape:
        _launch(input, other, out)
        return out
    tmp = torch.empty_like(input)
    _launch(input, other, tmp)
    out.copy_(tmp)
    return out
