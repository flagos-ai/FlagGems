import logging
import weakref
from collections import OrderedDict

import torch
import triton
import triton.language as tl

from flag_gems.ops.norm import reduction_gradient as _reduction_gradient
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

from .vector_norm import vector_norm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Flat L2-norm (norm p == 2 / p == None, dim == None) fast path.
#
# Design (XPU): the old many-stage Kahan tree launched numel/8 tiny programs
# per stage (~190ms for big tensors). This path instead treats the flat input
# as rows of ROWLEN=8192 lanes -- the documented XPU-safe lane count for a
# tl.sum without buffer_size_limit -- and reduces them with a mask-free 2D
# [BLOCK_M, BLOCK_N] row kernel (reduce-INSIDE [BLOCK_M, 1] accumulator, the
# amax-proven form), then keeps re-reducing until a scalar, taking sqrt at the
# very end. Non-divisible remainders are accumulated by exact unmasked tail
# kernels (no masked loads: the XPU masked-tail + tl.sum combination reads
# out-of-range lanes). All accumulation is fp32; the sqrt result is cast to
# x.dtype on store, matching torch.norm's semantics for NaN/+-inf too.
_ROW_LEN = 8192
_L2_SMALL_LIMIT = _ROW_LEN
_FP16_BLOCK_M = (128, 64, 256, 32, 16, 8, 4, 2)
_FP32_BLOCK_M = (64, 128, 32, 16, 8, 4, 2)
_FP16_BLOCK_N = (1024, 512, 256, 128, 64, 32, 16)
_FP32_BLOCK_N = (512, 1024, 256, 128, 64, 32, 16)


def _pick_row_tile(n_rows, is_fp32):
    """Pick a mask-free (BLOCK_M, BLOCK_N) pair: n_rows % BLOCK_M == 0 and
    ROW_LEN % BLOCK_N == 0, preferring the sweep-tuned sweet spots."""
    bms = _FP32_BLOCK_M if is_fp32 else _FP16_BLOCK_M
    bns = _FP32_BLOCK_N if is_fp32 else _FP16_BLOCK_N
    bm = next((m for m in bms if n_rows % m == 0), 1)
    bn = next((b for b in bns if _ROW_LEN % b == 0), 1)
    return bm, bn


@libentry()
@triton.jit
def _l2_small_kernel(X, Out, N):
    """Exact unmasked sum-of-squares over 0 < N <= ROW_LEN elements."""
    total = tl.zeros((), dtype=tl.float32)
    full = (N // 8) * 8
    for off in tl.range(0, full, 8):
        v = tl.load(X + off + tl.arange(0, 8)).to(tl.float32)
        total += tl.sum(v * v)
    for off in tl.range(0, N - full):
        v = tl.load(X + full + off).to(tl.float32)
        total += v * v
    tl.store(Out, tl.sqrt(total))


@libentry()
@triton.jit
def _l2_tail_kernel(X, Out, TAIL_BASE, TAIL_N, SQUARED: tl.constexpr):
    """Exact unmasked chunk accumulation (squares when SQUARED). All reads are
    strictly in-bounds, so no mask is needed."""
    base = TAIL_BASE.to(tl.int64)
    total = tl.zeros((), dtype=tl.float32)
    full = (TAIL_N // 8) * 8
    for off in tl.range(0, full, 8):
        v = tl.load(X + base + off + tl.arange(0, 8)).to(tl.float32)
        if SQUARED:
            v = v * v
        total += tl.sum(v)
    for off in tl.range(0, TAIL_N - full):
        v = tl.load(X + base + full + off).to(tl.float32)
        if SQUARED:
            v = v * v
        total += v
    tl.store(Out, total)


@libentry()
@triton.jit
def _l2_row_kernel(
    X,
    Partial,
    N_ROWS,
    ROW_LEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SQUARED: tl.constexpr,
):
    """Mask-free 2D row reduction: each program reduces BLOCK_M rows, each of
    ROW_LEN lanes (looped in BLOCK_N chunks), into one fp32 partial per row.
    Callers guarantee N_ROWS % BLOCK_M == 0 and ROW_LEN % BLOCK_N == 0."""
    pid = ext.program_id(0).to(tl.int64)
    row_ids = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    acc = tl.zeros([BLOCK_M, 1], dtype=tl.float32)
    for off in range(0, ROW_LEN, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        a = tl.load(X + row_ids * ROW_LEN + cols).to(tl.float32)
        if SQUARED:
            a = a * a
        acc += tl.sum(a, axis=1)[:, None]
    tl.store(Partial + row_ids, acc)


@libentry()
@triton.jit
def _l2_final_kernel(Partial, Out, N):
    """Exact unmasked sum of <= 8192 fp32 partials, then sqrt into Out."""
    total = tl.zeros((), dtype=tl.float32)
    full = (N // 8) * 8
    for off in tl.range(0, full, 8):
        total += tl.sum(tl.load(Partial + off + tl.arange(0, 8)).to(tl.float32))
    for off in tl.range(0, N - full):
        total += tl.load(Partial + full + off).to(tl.float32)
    tl.store(Out, tl.sqrt(total))


def _norm_scalar_l2(x):
    n = x.numel()
    x1 = x.view(-1)
    out = torch.empty_strided((), (), dtype=x.dtype, device=x.device)
    if n <= _L2_SMALL_LIMIT:
        _l2_small_kernel[(1,)](x1, out, n)
        return out

    rows = n // _ROW_LEN
    tail = n - rows * _ROW_LEN
    mid_cnt = rows + (1 if tail else 0)
    mid = torch.empty_strided((mid_cnt,), (1,), dtype=torch.float32, device=x.device)
    is_fp32 = x.dtype == torch.float32

    bm, bn = _pick_row_tile(rows, is_fp32)
    _l2_row_kernel[(rows // bm,)](x1, mid, rows, _ROW_LEN, bm, bn, SQUARED=True)
    if tail:
        _l2_tail_kernel[(1,)](x1, mid[rows:], rows * _ROW_LEN, tail, SQUARED=True)

    while mid_cnt > _ROW_LEN:
        rows2 = mid_cnt // _ROW_LEN
        rem2 = mid_cnt - rows2 * _ROW_LEN
        next_cnt = rows2 + (1 if rem2 else 0)
        nxt = torch.empty_strided(
            (next_cnt,), (1,), dtype=torch.float32, device=x.device
        )
        bm2, bn2 = _pick_row_tile(rows2, False)
        if rows2:
            _l2_row_kernel[(rows2 // bm2,)](
                mid, nxt, rows2, _ROW_LEN, bm2, bn2, SQUARED=False
            )
        if rem2:
            _l2_tail_kernel[(1,)](
                mid, nxt[rows2:], rows2 * _ROW_LEN, rem2, SQUARED=False
            )
        mid = nxt
        mid_cnt = next_cnt

    _l2_final_kernel[(1,)](mid, out, mid_cnt)
    return out


# Block width for the flat L2 gradient: one read of x (and one write of the
# gradient) per element; 4096 keeps the masked lane count in the safe range.
_L2_BWD_BLOCK = 4096


@libentry()
@triton.jit
def _l2_backward_kernel(X, G, Y, Out, N, BLOCK: tl.constexpr):
    """d||x||_2/dx = x * (g / y) for a full reduction; one scalar scale per
    program keeps the vector path multiply-only (no per-element division)."""
    pid = ext.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G).to(tl.float32)
    y = tl.load(Y).to(tl.float32)
    scale = tl.where(y == 0.0, 0.0, g / y)
    tl.store(Out + offs, x * scale, mask=mask)


@libentry()
@triton.jit
def _l2_backward_val_kernel(X, Out, N, SCALE, BLOCK: tl.constexpr):
    """By-value scale variant: on XPU a scalar tensor load inside the kernel
    disables the block-DMA lowering (~5x slower on 16M elements), so the
    cached host value is passed as a kernel argument instead."""
    pid = ext.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    tl.store(Out + offs, x * SCALE, mask=mask)


# Host snapshot of a 0-dim device operand, cached by object identity +
# version (same policy as _foreach_binary_tensor._scalar_host_value): a live
# tensor whose version counter has not changed yields the cached value without
# a per-call device sync, while a new/mutated tensor re-reads it.
_SCALAR_CACHE = OrderedDict()
_SCALAR_CACHE_MAX = 8
_VAL_MIN_ELEMS = 1 << 16


def _scalar_host_value(t):
    if t.dtype.is_complex:
        return None
    if t.device.type == "cpu":
        try:
            return float(t)
        except Exception:
            return None
    try:
        version = t._version
    except Exception:
        try:
            return float(t.item())
        except Exception:
            return None
    key = id(t)
    entry = _SCALAR_CACHE.get(key)
    if entry is not None and entry[0]() is t and entry[1] == version:
        _SCALAR_CACHE.move_to_end(key)
        return entry[2]
    try:
        value = float(t.item())
    except Exception:
        return None
    _SCALAR_CACHE[key] = (weakref.ref(t), version, value)
    _SCALAR_CACHE.move_to_end(key)
    while len(_SCALAR_CACHE) > _SCALAR_CACHE_MAX:
        _SCALAR_CACHE.popitem(last=False)
    return value


def _l2_bwd_geometry(n):
    if n >= 262144:
        return 131072, 32
    if n >= 65536:
        return 32768, 16
    if n >= 16384:
        return 16384, 16
    if n >= 4096:
        return 4096, 8
    if n >= 1024:
        return 1024, 4
    return 128, 4


def _l2_backward(x, grad_out, y):
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n = x.numel()
    if n == 0:
        return out
    if n >= _VAL_MIN_ELEMS:
        g_val = _scalar_host_value(grad_out)
        y_val = _scalar_host_value(y)
        if g_val is not None and y_val is not None:
            scale = 0.0 if y_val == 0.0 else (g_val / y_val)
            block, num_warps = _l2_bwd_geometry(n)
            grid = (triton.cdiv(n, block),)
            _l2_backward_val_kernel[grid](
                x,
                out,
                n,
                scale,
                block,
                num_warps=num_warps,
                unroll_num=16,
                buffer_size_limit=8192,
                isCloseMemoryAsync=False,
            )
            return out
    _l2_backward_kernel[(triton.cdiv(n, _L2_BWD_BLOCK),)](
        x, grad_out, y, out, n, _L2_BWD_BLOCK
    )
    return out


def _norm_forward(x, p, dim, keepdim):
    return vector_norm(x, ord=p, dim=dim, keepdim=keepdim)


class _NormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, dim, keepdim):
        y = _norm_forward(x, p, dim, keepdim)
        ctx.save_for_backward(x, y)
        ctx.p = p
        ctx.dim = dim
        ctx.keepdim = keepdim
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, y = ctx.saved_tensors
        p = ctx.p
        if p == 0:
            return None, None, None, None
        if p == 2 and ctx.dim is None and x.is_contiguous():
            grad = _l2_backward(x, grad_out, y)
        else:
            grad = _reduction_gradient(x, grad_out, y, ctx.dim, ctx.keepdim, p=float(p))
        return grad, None, None, None


def _needs_autograd(x):
    return x.requires_grad and torch.is_grad_enabled()


def norm(x, p=2, dim=None, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN NORM")
    p = 2 if p is None else p
    if _needs_autograd(x):
        return _NormFunction.apply(x, p, dim, keepdim)
    return _norm_forward(x, p, dim, keepdim)


def norm_scalar(x, p=2):
    logger.debug("GEMS_KUNLUNXIN NORM_SCALAR")
    if _needs_autograd(x):
        return _NormFunction.apply(x, 2 if p is None else p, None, False)
    if (
        p in (None, 2)
        and x.is_contiguous()
        and x.numel() > 0
        and x.dtype in (torch.float16, torch.float32, torch.bfloat16)
    ):
        return _norm_scalar_l2(x)
    return norm(x, p=p, dim=None, keepdim=False)


def norm_scalaropt_dim(x, p, dim, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN NORM_SCALAR_OPT_DIM")
    return norm(x, p=p, dim=dim, keepdim=keepdim)
