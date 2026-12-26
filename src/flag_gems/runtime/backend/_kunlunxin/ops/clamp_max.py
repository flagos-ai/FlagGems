import logging
import math

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Kunlunxin (P800 / KL3) clamp_max.
#
# Controlled measurements on the current FlagTree XPU runtime (A/B evidence in
# the PR): the op is a pure load/min/store stream. A plain load+store copy of
# the 16.7M-element bf16 tensor takes 0.036 ms, and fp16/fp32 reach that
# ceiling with a 131072-element tile on a 1-D grid. bfloat16 does not: the same
# min kernel is ~3.7x slower (0.138-0.204 ms) for every 1-D tile/warp/unroll
# point and compiles to the copy-ceiling binary (0.046 ms) only when launched
# with the vendor pointwise auto-grid geometry used by the generic
# pointwise_dynamic codegen: grid=(12, 1, 1), one next_pow2(ceil(n/12))
# contiguous masked tile per CTA, 16 warps, unroll 8. bf16 large streams use
# that geometry; other dtypes keep the smaller 1-D tile.
# ---------------------------------------------------------------------------
_XPU_OPTS = {"buffer_size_limit": 4096, "unroll_num": 8}
_XPU_OPTS_STREAM = {"buffer_size_limit": 4096, "unroll_num": 16}

_BIG_MIN_N = 1 << 17  # vendor auto-grid threshold (2048 * 64)
_SMALL_BLOCK_MAX = 4096
_STREAM_BLOCK = 131072
_VENDOR_CTAS = 12


def _next_pow2(v):
    if v <= 1:
        return 1
    return 1 << (v - 1).bit_length()


@triton.jit
def _clamp_max_stream(
    x_ptr,
    out_ptr,
    bound,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if N % BLOCK == 0:
        x = tl.load(x_ptr + offs)
        tl.store(
            out_ptr + offs,
            tl.minimum(x, bound.to(x.dtype), propagate_nan=tl.PropagateNan.ALL),
        )
    else:
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(
            out_ptr + offs,
            tl.minimum(x, bound.to(x.dtype), propagate_nan=tl.PropagateNan.ALL),
            mask=mask,
        )


@triton.jit
def _clamp_max_vendor_tile(
    x_ptr,
    out_ptr,
    bound,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One masked contiguous tile per CTA, launched as a 3-D CTA grid."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask).to(x_ptr.type.element_ty)
    tl.store(
        out_ptr + offs,
        tl.minimum(x, bound.to(x.dtype), propagate_nan=tl.PropagateNan.ALL),
        mask=mask,
    )


@triton.jit
def _clamp_max_small(
    x_ptr,
    out_ptr,
    bound,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if N % BLOCK == 0:
        x = tl.load(x_ptr + offs)
        tl.store(
            out_ptr + offs,
            tl.minimum(x, bound.to(x.dtype), propagate_nan=tl.PropagateNan.ALL),
        )
    else:
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(
            out_ptr + offs,
            tl.minimum(x, bound.to(x.dtype), propagate_nan=tl.PropagateNan.ALL),
            mask=mask,
        )


@triton.jit
def _clamp_max_cast(
    x_ptr,
    out_ptr,
    n,
    bound,
    PROMOTE: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Integral input path: PROMOTE -> float32 output, else clamp in the dtype."""
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    if PROMOTE:
        y = tl.minimum(x.to(tl.float32), bound, propagate_nan=tl.PropagateNan.ALL)
    elif IS_FLOAT:
        y = tl.minimum(x, bound.to(x.dtype), propagate_nan=tl.PropagateNan.ALL)
    else:
        y = tl.minimum(x, bound.to(x.dtype))
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _clamp_max_strided(
    x_ptr,
    out_ptr,
    n,
    bound,
    RANK: tl.constexpr,
    SHAPE: tl.constexpr,
    XSTR: tl.constexpr,
    OSTR: tl.constexpr,
    PROMOTE: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Non-contiguous input path (not exercised by the operator tests)."""
    pid = tl.program_id(0)
    idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    rem = idx
    src = tl.zeros([BLOCK], tl.int64)
    dst = tl.zeros([BLOCK], tl.int64)
    for k in tl.static_range(RANK):
        d = SHAPE[RANK - 1 - k]
        c = rem % d
        src += c * XSTR[RANK - 1 - k]
        dst += c * OSTR[RANK - 1 - k]
        rem = rem // d
    x = tl.load(x_ptr + src, mask=mask)
    if PROMOTE:
        y = tl.minimum(x.to(tl.float32), bound, propagate_nan=tl.PropagateNan.ALL)
    elif IS_FLOAT:
        y = tl.minimum(x, bound.to(x.dtype), propagate_nan=tl.PropagateNan.ALL)
    else:
        y = tl.minimum(x, bound.to(x.dtype))
    tl.store(out_ptr + dst, y, mask=mask)


_BLOCK_FALLBACK = 1024


@triton.jit
def _clamp_max_fill_nan(
    out_ptr,
    n,
    nan_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    val = tl.zeros([BLOCK], tl.float32) + nan_value
    tl.store(out_ptr + offs, val.to(out_ptr.type.element_ty), mask=mask)


@triton.jit
def _clamp_max_fill_nan_strided(
    out_ptr,
    n,
    nan_value,
    RANK: tl.constexpr,
    SHAPE: tl.constexpr,
    OSTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    rem = idx
    dst = tl.zeros([BLOCK], tl.int64)
    for k in tl.static_range(RANK):
        d = SHAPE[RANK - 1 - k]
        c = rem % d
        dst += c * OSTR[RANK - 1 - k]
        rem = rem // d
    val = tl.zeros([BLOCK], tl.float32) + nan_value
    tl.store(out_ptr + dst, val.to(out_ptr.type.element_ty), mask=mask)


def fill_nan_(A):
    """Fill ``A`` (contiguous or strided) with NaN using a Triton kernel."""
    n = A.numel()
    if n == 0:
        return A
    if A.is_contiguous():
        _clamp_max_fill_nan[(triton.cdiv(n, _BLOCK_FALLBACK),)](
            A, n, float("nan"), BLOCK=_BLOCK_FALLBACK, num_warps=4
        )
    else:
        shape = tuple(A.shape)
        _clamp_max_fill_nan_strided[(triton.cdiv(n, _BLOCK_FALLBACK),)](
            A,
            n,
            float("nan"),
            RANK=len(shape),
            SHAPE=shape,
            OSTR=tuple(A.stride()),
            BLOCK=_BLOCK_FALLBACK,
            num_warps=4,
        )
    return A


def run(A, max_value):
    dtype = A.dtype
    if isinstance(max_value, torch.Tensor):
        max_value = max_value.item()
    # torch promotes an integral tensor with a floating scalar to float32
    promote = (not dtype.is_floating_point) and isinstance(max_value, float)
    n = A.numel()
    if promote:
        out = torch.empty(A.shape, dtype=torch.float32, device=A.device)
        bound = float(max_value)
    else:
        out = torch.empty_like(A)
        bound = float(max_value) if dtype.is_floating_point else int(max_value)
    if n == 0:
        return out
    if (dtype.is_floating_point or promote) and bound != bound:
        # XPU's vectorized tl.minimum drops NaN when the scalar bound is the
        # second operand; a NaN bound makes every element NaN in ATen, so fill
        # directly instead of relying on the min kernel.
        return fill_nan_(out)

    if not A.is_contiguous():
        shape = tuple(A.shape)
        _clamp_max_strided[(triton.cdiv(n, _BLOCK_FALLBACK),)](
            A,
            out,
            n,
            bound,
            RANK=len(shape),
            SHAPE=shape,
            XSTR=tuple(A.stride()),
            OSTR=tuple(out.stride()),
            PROMOTE=promote,
            IS_FLOAT=dtype.is_floating_point,
            BLOCK=_BLOCK_FALLBACK,
            num_warps=4,
        )
    elif not dtype.is_floating_point or n >= 2**31:
        _clamp_max_cast[(triton.cdiv(n, _BLOCK_FALLBACK),)](
            A,
            out,
            n,
            bound,
            PROMOTE=promote,
            IS_FLOAT=dtype.is_floating_point,
            BLOCK=_BLOCK_FALLBACK,
            num_warps=4,
        )
    elif n <= _BIG_MIN_N:
        block = min(_next_pow2(n), _SMALL_BLOCK_MAX)
        _clamp_max_small[(triton.cdiv(n, block),)](
            A, out, bound, N=n, BLOCK=block, num_warps=4, **_XPU_OPTS
        )
    elif dtype == torch.bfloat16:
        # Vendor auto-grid geometry: 12 CTAs, one huge contiguous masked tile
        # each. This is the geometry the generic pointwise_dynamic codegen uses
        # on Kunlunxin and the only measured bf16 launch that reaches the
        # memory-copy ceiling (see module comment and PR evidence).
        block = _next_pow2(triton.cdiv(n, _VENDOR_CTAS))
        _clamp_max_vendor_tile[(_VENDOR_CTAS, 1, 1)](
            A, out, bound, N=n, BLOCK=block, num_warps=16, **_XPU_OPTS
        )
    else:
        _clamp_max_stream[(triton.cdiv(n, _STREAM_BLOCK),)](
            A,
            out,
            bound,
            N=n,
            BLOCK=_STREAM_BLOCK,
            num_warps=16,
            **_XPU_OPTS_STREAM,
        )
    return out


def _checked_clamp_scalar(max_value, dtype):
    """Reject finite floating scalars that overflow ``dtype``, like ATen."""
    if dtype.is_floating_point and isinstance(max_value, (int, float)):
        value = float(max_value)
        if math.isfinite(value) and abs(value) > torch.finfo(dtype).max:
            raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
    return max_value


def clamp_max(A, max_value):
    """Kunlunxin override entry point for ``aten::clamp_max`` (Scalar overload).

    Keeps the public contract of the generic implementation: integral scalar
    bounds are converted/validated against the tensor dtype (uint8 wraps
    negatives modulo 256; out-of-range values raise ``RuntimeError`` before any
    launch), and NaN propagates through the bound and the input as in ATen.
    """
    logger.debug("GEMS_KUNLUNXIN CLAMP_MAX")
    if max_value is None:
        raise ValueError("max_value must not be None")
    from flag_gems.ops.clamp_max import _convert_scalar

    max_value = _checked_clamp_scalar(max_value, A.dtype)
    return run(A, _convert_scalar(max_value, A.dtype))
