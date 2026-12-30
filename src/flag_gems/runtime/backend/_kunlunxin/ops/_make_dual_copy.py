"""Triton implementation of ``aten::_make_dual_copy``.

``_make_dual_copy(primal, tangent, level)`` returns an *independent* tensor that
holds ``primal``'s values (it must not alias ``primal``).  ``tangent`` and
``level`` carry forward-AD metadata only and contribute nothing to the returned
values, so the whole operator is a bit-exact device-side copy of ``primal``.

The copy is performed by a Triton kernel:
  * contiguous inputs  -> flat 1D grid over the payload reinterpreted at the
    widest bit-identical integer width (64 bit when the byte count allows it),
    which minimises the number of memory instructions per byte moved; the bound
    mask is elided when the element count is a multiple of the tile;
  * strided inputs     -> flat logical index domain unravelled with the
    (collapsed) element strides of both operands.
Every dtype is copied bit-exactly: the integer reinterpretation is a zero-copy
layout view, so NaN payloads, signed zeros, bool and complex payloads survive.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_SBLOCK = 2048
_SWARPS = 4
_MAX_RANK = 4
_I64_LIMIT = 2147483648

_INT_FOR_SIZE = {
    1: torch.int8,
    2: torch.int16,
    4: torch.int32,
    8: torch.int64,
}
# Contiguous fast path tile shape, in payload elements of the reinterpreted
# width.  Measured behaviour (rounds 4-9): latency is dominated by the number of
# CTAs, so large payloads use the widest tile at 32 warps (32 elements per lane,
# 1024 threads) to minimise the CTA count; a small payload is a single CTA and
# is measurably cheaper at 16 warps, so the shape is chosen by payload size.
_BIG_ELEMS = 1 << 20
_BIG_LANE_BYTES = 256
_BIG_WARPS = 32
# One tile per CTA: on 4096^2 (fp16/fp32) a 32768-element 64-bit tile at 32
# warps measured ~2% faster at the wrapper level than two tiles per CTA.
_BIG_TILES = 1
_SMALL_BLOCK = 16384
_SMALL_WARPS = 16
_SMALL_TILES = 1
# Payload byte size above which the copy is purely bandwidth bound and a 64-bit
# element width (with a halved tile, so bytes per lane and per CTA are unchanged)
# is worth using.
_WIDE_BYTES = 1 << 22


@triton.jit
def _copy_flat_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    TILES: tl.constexpr,
    EVEN: tl.constexpr,
    I64: tl.constexpr,
):
    pid = tl.program_id(0)
    if I64:
        base = pid.to(tl.int64) * (BLOCK * TILES)
    else:
        base = pid * (BLOCK * TILES)
    for tile in tl.static_range(TILES):
        offs = base + tile * BLOCK + tl.arange(0, BLOCK)
        if EVEN:
            tl.store(
                dst_ptr + offs,
                tl.load(src_ptr + offs, cache_modifier=".cg"),
                cache_modifier=".cs",
            )
        else:
            mask = offs < n_elements
            tl.store(
                dst_ptr + offs,
                tl.load(src_ptr + offs, mask=mask, cache_modifier=".cg"),
                mask=mask,
                cache_modifier=".cs",
            )


@triton.jit
def _copy_strided_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    s3,
    s2,
    s1,
    i0,
    i1,
    i2,
    i3,
    o0,
    o1,
    o2,
    o3,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    rem = offs
    c3 = rem % s3
    rem = rem // s3
    c2 = rem % s2
    rem = rem // s2
    c1 = rem % s1
    rem = rem // s1
    c0 = rem
    src_off = c0 * i0 + c1 * i1 + c2 * i2 + c3 * i3
    dst_off = c0 * o0 + c1 * o1 + c2 * o2 + c3 * o3
    mask = offs < n_elements
    tl.store(dst_ptr + dst_off, tl.load(src_ptr + src_off, mask=mask), mask=mask)


def _kernel_dtype(tensor):
    """Integer view dtype used to move the payload bit-exactly (None: native)."""
    dtype = tensor.dtype
    if dtype is torch.bool:
        return torch.int8
    if dtype is torch.float64:
        return torch.int64
    if dtype.is_complex:
        return _INT_FOR_SIZE.get(dtype.itemsize >> 1)
    return None


def _collapse(shape, istride, ostride):
    """Merge adjacent dimensions that are contiguous w.r.t. both layouts."""
    dims = []
    for size, isd, osd in zip(shape, istride, ostride):
        if size == 1:
            continue
        if dims:
            psize, pid_, pod = dims[-1]
            if pid_ == isd * size and pod == osd * size:
                dims[-1] = (psize * size, isd, osd)
                continue
        dims.append((size, isd, osd))
    return dims


def _launch_strided(src, dst):
    dims = _collapse(src.shape, src.stride(), dst.stride())
    if not dims:
        dims = [(1, 0, 0)]
    if len(dims) > _MAX_RANK:
        # Rare: extremely high-rank non-contiguous input.  Slice the leading
        # dimension (zero-copy) and recurse until the rank fits the kernel.
        for idx in range(src.shape[0]):
            _launch_strided(src[idx], dst[idx])
        return
    dims = [(1, 0, 0)] * (_MAX_RANK - len(dims)) + dims
    (s0, i0, o0), (s1, i1, o1), (s2, i2, o2), (s3, i3, o3) = dims
    n = src.numel()
    grid = (max(1, (n + _SBLOCK - 1) // _SBLOCK),)
    _copy_strided_kernel[grid](
        src,
        dst,
        n,
        s3,
        s2,
        s1,
        i0,
        i1,
        i2,
        i3,
        o0,
        o1,
        o2,
        o3,
        BLOCK=_SBLOCK,
        num_warps=_SWARPS,
    )


def _run_strided(primal, out):
    if primal.dtype.is_complex:
        src = torch.view_as_real(primal)
        dst = torch.view_as_real(out)
        src = src.view(_INT_FOR_SIZE[src.element_size()])
        dst = dst.view(_INT_FOR_SIZE[dst.element_size()])
    else:
        kd = _kernel_dtype(primal)
        if kd is None:
            src, dst = primal, out
        else:
            src = primal.view(kd)
            dst = out.view(kd)
    _launch_strided(src, dst)


def _wide_pair(primal, dst):
    """Reinterpret both operands at a bit-identical integer width.

    Returns ``(src, dst_view, width)`` or ``None`` when no legal reinterpretation
    exists (the caller then falls back to the strided/index kernel).
    """
    dtype = primal.dtype
    esz = primal.element_size()
    n = primal.numel()
    if primal.dim() == 0:
        # A 0-dim tensor cannot be reinterpreted at a different element size.
        primal = primal.reshape(1)
        dst = dst.reshape(1)
        last = esz
    else:
        last = primal.shape[-1] * esz
    total = n * esz
    align = primal.data_ptr() | dst.data_ptr()
    # Measured on this target: latency is driven by the number of CTAs and, once
    # the tile is wide enough, by streamed bandwidth.  A 32-bit element is the
    # fallback width; payloads large enough to be purely bandwidth bound also try
    # a 64-bit element (half the transactions at the same bytes per lane), which
    # the caller pairs with a halved tile so the tile geometry is unchanged.
    width = 8 if total >= _WIDE_BYTES else 4
    while width > 1 and (total % width or last % width or align % width):
        width >>= 1
    target = _INT_FOR_SIZE[width]
    if dtype is target:
        return primal, dst, width
    try:
        return primal.view(target), dst.view(target), width
    except RuntimeError:
        return None


def _launch_flat_fast(src, dst, n):
    """Low-overhead positional launch for small contiguous same-dtype copies.

    This build's Triton launch proxy memoizes the binder only when the launch
    passes no keyword arguments (``JITFunction.__getitem__`` falls back to
    ``run`` on kwargs); the measured host cost difference at these sizes is
    large relative to the copy itself.  Everything is therefore positional and
    the default warp count is used, with a block sized to keep the grid small.
    """
    block = 4096 if n >= 4096 else max(16, 1 << (n - 1).bit_length())
    grid = ((n + block - 1) // block,)
    _copy_flat_kernel[grid](src, dst, n, block, 1, n % block == 0, False)


_FAST_DTYPES = frozenset(
    (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    )
)
# Below this payload element count the copy is launch-bound, so the positional
# fast path (default warps) beats the tuned wide-element path.
_SMALL_FAST_MAX = 1 << 16


def run(primal, tangent=None, level=0, out=None, *args, **kwargs):
    """Return an independent copy of ``primal`` (values, shape and dtype)."""
    negate = primal.is_neg()
    if negate:
        # KLX resolve_neg can copy the physical values unchanged.
        primal = torch._neg_view(primal)
    if primal.is_conj():
        # Conjugate views carry an unresolved bit: integer views and
        # view_as_real reject them, and native _make_dual_copy returns the
        # conjugated logical values. Materialize those values before copying.
        primal = primal.resolve_conj()
    if negate:
        from flag_gems import neg

        if primal.dtype == torch.bool:
            # ATen has no neg implementation for bool (neg_cpu is not
            # implemented), so a negative bool view has no materialized value;
            # native _make_dual_copy rejects it instead of copying raw storage.
            raise NotImplementedError(
                "_make_dual_copy does not support negative torch.bool views"
            )
        if primal.is_complex():
            primal = torch.view_as_complex(neg(torch.view_as_real(primal)))
        else:
            primal = neg(primal)
    if out is None and args:
        out = args[0]
    if out is not None and (
        out.dtype != primal.dtype
        or out.shape != primal.shape
        or out.device != primal.device
    ):
        out = None
    dst = out if out is not None else torch.empty_like(primal)

    if primal.is_contiguous() and dst.is_contiguous():
        n = primal.numel()
        if n == 0:
            return dst
        if n <= _SMALL_FAST_MAX and primal.dtype in _FAST_DTYPES:
            _launch_flat_fast(primal, dst, n)
            return dst
        pair = _wide_pair(primal, dst)
        if pair is not None:
            src, dstk, width = pair
            n = src.numel()
            if n >= _BIG_ELEMS:
                # Keep 128 payload bytes per lane (1024 lanes = 32 warps), so
                # the 64-bit width halves the tile and leaves the bytes per lane
                # and per CTA identical to the 32-bit configuration.
                block = _BIG_LANE_BYTES * 1024 // width
                warps = _BIG_WARPS
                tiles = _BIG_TILES
            else:
                block = _SMALL_BLOCK
                warps = _SMALL_WARPS
                tiles = _SMALL_TILES
            span = block * tiles
            even = n > 0 and (n % span == 0)
            grid = (max(1, (n + span - 1) // span),)
            _copy_flat_kernel[grid](
                src,
                dstk,
                n,
                BLOCK=block,
                TILES=tiles,
                EVEN=even,
                I64=(n >= _I64_LIMIT),
                num_warps=warps,
            )
            return dst

    _run_strided(primal, dst)
    return dst


# ---------------------------------------------------------------------------
# Public FlagGems/ATen entry point.
#
# The KernelGen candidate exposes only ``run(primal, tangent, level, out=...)``.
# Master registers the functional overload here; the ``.out`` overload already
# has its own Kunlunxin override (``_kunlunxin/ops/make_dual_copy.py``), so this
# module must not import or redefine ``_make_dual_copy_out``.
# ---------------------------------------------------------------------------
def _make_dual_copy(primal, tangent, level):
    """Return an independent copy of ``primal`` (functional overload)."""
    logger.debug("GEMS_KUNLUNXIN _MAKE_DUAL_COPY")
    return run(primal, tangent, level)
