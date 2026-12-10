"""Kunlunxin override for aten::trapezoid.dx / aten::trapz.dx.

The generic ``trapezoid_kernel_dx`` fails to compile on XPU3
("'tt.addptr' op requires the same encoding for all operands"), so every
benchmark case errors out. The trapezoidal rule with constant spacing is

    dx * (sum(y) - 0.5 * y[..., 0] - 0.5 * y[..., -1]),

so the override folds the whole thing -- row reduce plus the two endpoint
corrections -- into one pointer-path Triton kernel. It deliberately does not
reuse ``sum_dim``: the TLE row reduce that ``sum_dim`` prefers faults on the CI
card for a multi-row fp16 tile (a poisoned-stream ``status 719`` surfaces only
at the next sync, so ``sum_dim``'s compile-exception fallback never fires).
The kernel below follows the ``_sum_row_pointer_kernel`` shape -- a persisted
``[BLOCK_M, BLOCK_N]`` fp32 accumulator with a single narrow ``tl.sum`` after
the loop, never reducing inside the loop (which miscompiles for converted
16-bit tiles on this backend). The backward
(``dx * [0.5, 1, ..., 1, 0.5]`` broadcast) also runs as a Triton kernel.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.shape_utils import dim_compress

logger = logging.getLogger(__name__)

_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.float32: tl.float32,
    torch.bfloat16: tl.bfloat16,
}

# One program's tile, in lanes; same budget as the sum pointer kernels.
_TRAPZ_TILE_LANES = 65536


@triton.jit(
    do_not_specialize=["N"],
)
def _trapz_fwd_kernel(
    y_ptr,
    out_ptr,
    M,
    N,
    dx,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    # ``out[m] = dx * (sum(y[m, :]) - 0.5 * (y[m, 0] + y[m, N-1]))`` for a
    # contiguous [M, N] input. Same accumulate-after-the-loop structure as
    # ``_sum_row_pointer_kernel``: a persisted [BLOCK_M, BLOCK_N] fp32
    # accumulator, elementwise adds in the loop and a single narrow ``tl.sum``
    # after it. Reducing inside the loop miscompiles for 16-bit tiles here.
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    x = y_ptr + rows * N
    o = out_ptr + rows
    row_mask = rows < M

    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        if NEED_MASK:
            a = tl.load(x + cols, row_mask & (cols < N), other=0)
        else:
            a = tl.load(x + cols)
        acc += a.to(tl.float32)
    total = tl.sum(acc, axis=1)[:, None]

    # Endpoint correction. The tail rows (rows >= M) are clamped to row 0 so the
    # two scalar reads stay in-bounds; their result is discarded by the masked
    # store below.
    rows_c = tl.where(rows < M, rows, 0)
    first = tl.load(y_ptr + rows_c * N).to(tl.float32)
    last = tl.load(y_ptr + rows_c * N + (N - 1)).to(tl.float32)

    res = dx * (total - 0.5 * (first + last))
    if NEED_MASK:
        tl.store(o, res.to(OUT_DTYPE), row_mask)
    else:
        tl.store(o, res.to(OUT_DTYPE))


@triton.jit
def _trapz_bwd_kernel(
    go_ptr,
    out_ptr,
    M,
    N,
    dx,
    OUT_DTYPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One program per row: a tiny [BLOCK_M, BLOCK_N] tile store is miscompiled
    # on XPU3 (sporadic wrong rows), so keep the store one-dimensional.
    r = tl.program_id(0)
    g = tl.load(go_ptr + r).to(tl.float32)
    k = tl.arange(0, BLOCK_N)
    mask = k < N
    w = 1.0 - 0.5 * (k == 0).to(tl.float32) - 0.5 * (k == (N - 1)).to(tl.float32)
    tl.store(out_ptr + r * N + k, (g * (w * dx)).to(OUT_DTYPE), mask=mask)


def _normalize_dim(dim, ndim):
    if ndim == 0:
        raise IndexError(f"Dimension specified as {dim} but tensor has no dimensions")
    if not (-ndim <= dim < ndim):
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-ndim}, {ndim - 1}], but got {dim})"
        )
    return dim % ndim


def _normalize_dx(dx):
    # Mirror ATen: dx must be a real number; bool/complex (incl. 0-d tensors)
    # are rejected before any float() coercion.
    dx_val = dx.item() if isinstance(dx, torch.Tensor) else dx
    if isinstance(dx_val, (bool, complex)) or not isinstance(dx_val, (int, float)):
        raise RuntimeError("trapezoid: Currently, we only support dx as a real number.")
    return float(dx_val)


def _compressed_order(y, dim):
    # Same ordering rule as flag_gems.utils.dim_compress (sorted by stride).
    batch_dim = [i for i in range(y.ndim) if i != dim]
    return batch_dim + [dim]


def _launch_trapz_fwd(y2, M, N, dx, out):
    block_n = min(triton.next_power_of_2(N), 2048)
    block_m = max(1, min(triton.next_power_of_2(M), _TRAPZ_TILE_LANES // block_n))
    need_mask = (M % block_m != 0) or (N % block_n != 0)
    _trapz_fwd_kernel[(triton.cdiv(M, block_m),)](
        y2,
        out,
        M,
        N,
        dx,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        NEED_MASK=need_mask,
        OUT_DTYPE=_TL_DTYPE[y2.dtype],
        buffer_size_limit=2048,
    )


class _TrapzFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, dx, dim):
        shape = y.shape
        N = shape[dim]
        out_shape = shape[:dim] + shape[dim + 1 :]
        order = _compressed_order(y, dim)
        ctx.dim = dim
        ctx.dx = dx
        ctx.N = N
        ctx.y_shape = shape
        ctx.y_dtype = y.dtype
        ctx.order = order
        if N <= 1:
            ctx.yc_shape = None
            return torch.zeros(out_shape, dtype=y.dtype, device=y.device)

        yc = dim_compress(y, dim)
        M = yc.numel() // N
        ctx.yc_shape = yc.shape
        y2 = yc.reshape(-1, N)

        with torch_device_fn.device(y.device):
            out = torch.empty((M,), dtype=y.dtype, device=y.device)
            _launch_trapz_fwd(y2, M, N, dx, out)
        return out.reshape(out_shape)

    @staticmethod
    def backward(ctx, grad_output):
        dim = ctx.dim
        N = ctx.N
        y_shape = ctx.y_shape
        y_dtype = ctx.y_dtype
        order = ctx.order
        yc_shape = ctx.yc_shape
        if N <= 1:
            return (
                torch.zeros(y_shape, dtype=y_dtype, device=grad_output.device),
                None,
                None,
            )

        # Align the upstream grad with the integration dim and compress it the
        # same way as y (pure device-side data movement).
        go_u = grad_output.unsqueeze(dim)
        go_c = go_u.movedim(dim, -1).contiguous().reshape(-1)
        M = go_c.numel()

        grad_c = torch.empty(yc_shape, dtype=y_dtype, device=grad_output.device)
        bn = min(4096, triton.next_power_of_2(N))
        with torch_device_fn.device(grad_output.device):
            _trapz_bwd_kernel[(M,)](
                go_c,
                grad_c,
                M,
                N,
                ctx.dx,
                OUT_DTYPE=_TL_DTYPE[y_dtype],
                BLOCK_N=bn,
                num_warps=1,
                buffer_size_limit=2048,
            )
        inv = [order.index(i) for i in range(len(order))]
        grad_y = grad_c.permute(inv).contiguous().view(y_shape)
        return grad_y, None, None


def trapz(y, dx=1.0, dim=-1):
    logger.debug("GEMS_KUNLUNXIN TRAPEZOID_DX")
    dim = _normalize_dim(dim, y.ndim)
    if y.shape[dim] == 0:
        out_shape = y.shape[:dim] + y.shape[dim + 1 :]
        return torch.zeros(out_shape, dtype=y.dtype, device=y.device)

    if y.dtype == torch.bool:
        raise RuntimeError(
            "trapezoid: received a bool input for `y`, but bool is not supported"
        )
    if y.is_complex():
        raise RuntimeError(
            "trapz: complex inputs are not supported by the FlagGems Triton kernel"
        )

    dx = _normalize_dx(dx)
    if not y.is_floating_point() or y.dtype == torch.float64:
        # Integer inputs are promoted to fp32 (aten); fp64 is silently
        # downcast by this backend, so normalize it here as well.
        y = y.to(torch.float32)

    return _TrapzFn.apply(y, dx, dim)
