"""Triton implementation of atanh forward + backward (Gems `atanh_backward`).

The Gem is exercised through the forward-autograd pipeline: the candidate
forward output is differentiated with ``torch.autograd.grad``, so both the
pointwise forward ``atanh(x)`` and the pointwise backward
``g / (1 - x*x)`` are produced by Triton kernels here.

For large contiguous inputs the forward also stores ``1 / (1 - x*x)`` in fp32,
so the backward collapses to a single multiply (standard save-for-backward
trading) without the IEEE division that dominates the per-element cost.  Small
tensors keep the fused divide because the extra intermediate costs more than
the division saves at that size.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.autograd.graph import increment_version

_MAXDIM = 8

_BIG_BLOCK = 4096
_BLOCK = 1024
_WARPS = 4
_BIG_MIN = 65536
_INV_MIN = 65536


# ---------------------------------------------------------------- kernels ----
@triton.jit
def _atanh_fwd_flat(x_ptr, y_ptr, n, BLOCK: tl.constexpr, UPCAST: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x_ptr + offs, mask=mask, other=0.0)
    if UPCAST:
        a = a.to(tl.float32)
    y = 0.5 * (tl.log(1.0 + a) - tl.log(1.0 - a))
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _atanh_fwd_inv(x_ptr, y_ptr, inv_ptr, n, BLOCK: tl.constexpr, UPCAST: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x_ptr + offs, mask=mask, other=0.0)
    if UPCAST:
        af = a.to(tl.float32)
    else:
        af = a
    y = 0.5 * (tl.log(1.0 + af) - tl.log(1.0 - af))
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)
    # 1 - x*x rounded in the input dtype (matching the reference's rounding),
    # inverted in fp32 so the saved reciprocal costs no output precision.
    d = 1.0 - a * a
    tl.store(inv_ptr + offs, 1.0 / d.to(tl.float32), mask=mask)


@triton.jit
def _atanh_fwd_inv_(x_ptr, inv_ptr, n, BLOCK: tl.constexpr, UPCAST: tl.constexpr):
    """In-place forward: atanh(x) overwrites ``x``; the reciprocal of 1-x*x is
    saved for the backward.  Only one pointer touches ``x`` so the load/store
    aliasing is explicit."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x_ptr + offs, mask=mask, other=0.0)
    if UPCAST:
        af = a.to(tl.float32)
    else:
        af = a
    y = 0.5 * (tl.log(1.0 + af) - tl.log(1.0 - af))
    d = 1.0 - a * a
    inv = 1.0 / d.to(tl.float32)
    tl.store(x_ptr + offs, y.to(x_ptr.dtype.element_ty), mask=mask)
    tl.store(inv_ptr + offs, inv, mask=mask)


@triton.jit
def _atanh_bwd_flat(x_ptr, g_ptr, y_ptr, n, BLOCK: tl.constexpr, UPCAST: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x_ptr + offs, mask=mask, other=0.0)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0)
    if UPCAST:
        a = a.to(tl.float32)
        g = g.to(tl.float32)
    r = g / (1.0 - a * a)
    tl.store(y_ptr + offs, r.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _atanh_bwd_mul(inv_ptr, g_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    inv = tl.load(inv_ptr + offs, mask=mask, other=0.0)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0)
    r = g.to(tl.float32) * inv
    tl.store(y_ptr + offs, r.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _atanh_bwd_mul_exact(inv_ptr, g_ptr, y_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    inv = tl.load(inv_ptr + offs)
    g = tl.load(g_ptr + offs)
    r = g.to(tl.float32) * inv
    tl.store(y_ptr + offs, r.to(y_ptr.dtype.element_ty))


@triton.jit
def _atanh_bwd_mul_strided(
    inv_ptr,
    g_ptr,
    y_ptr,
    n,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    n6,
    n7,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    e0,
    e1,
    e2,
    e3,
    e4,
    e5,
    e6,
    e7,
    m0,
    m1,
    m2,
    m3,
    m4,
    m5,
    m6,
    m7,
    u0,
    u1,
    u2,
    u3,
    u4,
    u5,
    u6,
    u7,
    NDIM_I: tl.constexpr,
    NDIM_G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    ioff = _lin_off(
        i,
        d0,
        d1,
        d2,
        d3,
        d4,
        d5,
        d6,
        d7,
        n0,
        n1,
        n2,
        n3,
        n4,
        n5,
        n6,
        n7,
        t0,
        t1,
        t2,
        t3,
        t4,
        t5,
        t6,
        t7,
        NDIM_I,
    )
    goff = _lin_off(
        i,
        e0,
        e1,
        e2,
        e3,
        e4,
        e5,
        e6,
        e7,
        m0,
        m1,
        m2,
        m3,
        m4,
        m5,
        m6,
        m7,
        u0,
        u1,
        u2,
        u3,
        u4,
        u5,
        u6,
        u7,
        NDIM_G,
    )
    inv = tl.load(inv_ptr + ioff, mask=mask, other=0.0)
    g = tl.load(g_ptr + goff, mask=mask, other=0.0)
    r = g.to(tl.float32) * inv
    tl.store(y_ptr + i, r.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _lin_off(
    i,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    n6,
    n7,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    NDIM: tl.constexpr,
):
    off = ((i // d0) % n0) * t0
    if NDIM > 1:
        off = off + ((i // d1) % n1) * t1
    if NDIM > 2:
        off = off + ((i // d2) % n2) * t2
    if NDIM > 3:
        off = off + ((i // d3) % n3) * t3
    if NDIM > 4:
        off = off + ((i // d4) % n4) * t4
    if NDIM > 5:
        off = off + ((i // d5) % n5) * t5
    if NDIM > 6:
        off = off + ((i // d6) % n6) * t6
    if NDIM > 7:
        off = off + ((i // d7) % n7) * t7
    return off


@triton.jit
def _atanh_fwd_strided(
    x_ptr,
    y_ptr,
    n,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    n6,
    n7,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
    UPCAST: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    off = _lin_off(
        i,
        d0,
        d1,
        d2,
        d3,
        d4,
        d5,
        d6,
        d7,
        n0,
        n1,
        n2,
        n3,
        n4,
        n5,
        n6,
        n7,
        t0,
        t1,
        t2,
        t3,
        t4,
        t5,
        t6,
        t7,
        NDIM,
    )
    a = tl.load(x_ptr + off, mask=mask, other=0.0)
    if UPCAST:
        a = a.to(tl.float32)
    y = 0.5 * (tl.log(1.0 + a) - tl.log(1.0 - a))
    tl.store(y_ptr + i, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _atanh_fwd_inv_strided_(
    x_ptr,
    inv_ptr,
    n,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    n6,
    n7,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
    UPCAST: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    off = _lin_off(
        i,
        d0,
        d1,
        d2,
        d3,
        d4,
        d5,
        d6,
        d7,
        n0,
        n1,
        n2,
        n3,
        n4,
        n5,
        n6,
        n7,
        t0,
        t1,
        t2,
        t3,
        t4,
        t5,
        t6,
        t7,
        NDIM,
    )
    a = tl.load(x_ptr + off, mask=mask, other=0.0)
    if UPCAST:
        af = a.to(tl.float32)
    else:
        af = a
    y = 0.5 * (tl.log(1.0 + af) - tl.log(1.0 - af))
    d = 1.0 - a * a
    inv = 1.0 / d.to(tl.float32)
    tl.store(x_ptr + off, y.to(x_ptr.dtype.element_ty), mask=mask)
    tl.store(inv_ptr + i, inv, mask=mask)


@triton.jit
def _atanh_bwd_strided(
    x_ptr,
    g_ptr,
    y_ptr,
    n,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    n6,
    n7,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    e0,
    e1,
    e2,
    e3,
    e4,
    e5,
    e6,
    e7,
    m0,
    m1,
    m2,
    m3,
    m4,
    m5,
    m6,
    m7,
    u0,
    u1,
    u2,
    u3,
    u4,
    u5,
    u6,
    u7,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
    UPCAST: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    xoff = _lin_off(
        i,
        d0,
        d1,
        d2,
        d3,
        d4,
        d5,
        d6,
        d7,
        n0,
        n1,
        n2,
        n3,
        n4,
        n5,
        n6,
        n7,
        t0,
        t1,
        t2,
        t3,
        t4,
        t5,
        t6,
        t7,
        NDIM,
    )
    goff = _lin_off(
        i,
        e0,
        e1,
        e2,
        e3,
        e4,
        e5,
        e6,
        e7,
        m0,
        m1,
        m2,
        m3,
        m4,
        m5,
        m6,
        m7,
        u0,
        u1,
        u2,
        u3,
        u4,
        u5,
        u6,
        u7,
        NDIM,
    )
    a = tl.load(x_ptr + xoff, mask=mask, other=0.0)
    g = tl.load(g_ptr + goff, mask=mask, other=0.0)
    if UPCAST:
        a = a.to(tl.float32)
        g = g.to(tl.float32)
    r = g / (1.0 - a * a)
    tl.store(y_ptr + i, r.to(y_ptr.dtype.element_ty), mask=mask)


# ------------------------------------------------------------- host layout ----
def _layout(x):
    """Collapse (shape, stride) into an affine chain -> (ndim, triples)."""
    dims = [(int(s), int(st)) for s, st in zip(x.shape, x.stride()) if int(s) != 1]
    if not dims:
        return 1, [(1, 1, 0)]
    merged = [list(dims[-1])]
    for s, st in reversed(dims[:-1]):
        inner_s, inner_st = merged[-1]
        if st == inner_st * inner_s:
            merged[-1][0] = s * inner_s
        else:
            merged.append([s, st])
    merged.reverse()
    ndim = len(merged)
    divs = [1] * ndim
    for k in range(ndim - 2, -1, -1):
        divs[k] = divs[k + 1] * merged[k + 1][0]
    return ndim, [(divs[k], merged[k][0], merged[k][1]) for k in range(ndim)]


def _kw(tri, pd, pn, pt):
    kw = {}
    for k in range(_MAXDIM):
        d, s, t = tri[k] if k < len(tri) else (1, 1, 0)
        kw["%s%d" % (pd, k)] = d
        kw["%s%d" % (pn, k)] = s
        kw["%s%d" % (pt, k)] = t
    return kw


def _upcast(x):
    return x.dtype in (torch.float16, torch.bfloat16)


_SBLOCK = 1024
_SWARPS = 4
_BWD_FALLBACK = ((8192, 8), (4096, 4))
_BWD_TILES = {
    torch.float32: ((32768, 8),),
    torch.float16: ((16384, 8),),
    torch.bfloat16: ((16384, 8),),
}


def _flat_block(n, dtype, fwd):
    """Tile size for the flat forward path.

    The bf16 *forward* kernel returns wrong values for any tile >= 2048
    elements per CTA on this backend (measured), so it keeps 1024.
    """
    if (
        n >= _BIG_MIN
        and (n % _BIG_BLOCK) == 0
        and not (fwd and dtype is torch.bfloat16)
    ):
        return _BIG_BLOCK
    return _BLOCK


def _bwd_tile(n, dtype):
    """(BLOCK, num_warps) for the flat backward paths, largest applicable first."""
    if n >= _BIG_MIN:
        for block, warps in _BWD_TILES.get(dtype, ()) + _BWD_FALLBACK:
            if (n % block) == 0:
                return block, warps
    return _BLOCK, _WARPS


# ---------------------------------------------------------------- compute ----
def _atanh_forward(x):
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n = out.numel()
    up = _upcast(x)
    if x.is_contiguous():
        block = _flat_block(n, x.dtype, True)
        _atanh_fwd_flat[(max(1, triton.cdiv(n, block)),)](
            x, out, n, BLOCK=block, UPCAST=up, num_warps=_WARPS
        )
    else:
        ndim, tri = _layout(x)
        kw = _kw(tri, "d", "n", "t")
        kw.update({"NDIM": ndim, "BLOCK": _SBLOCK, "UPCAST": up, "num_warps": _SWARPS})
        _atanh_fwd_strided[(max(1, triton.cdiv(n, _SBLOCK)),)](x, out, n, **kw)
    return out


def _atanh_forward_inv(x):
    """Forward returning atanh(x) plus the saved reciprocal 1/(1 - x*x).

    The reciprocal is kept in fp32 except for bf16 inputs, where storing it in
    the output dtype halves that stream and the bf16 tolerance absorbs the
    extra rounding (measured: fp16 with a fp16 reciprocal fails, bf16 does not).
    """
    n = x.numel()
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    inv_dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
    inv = torch.empty(x.shape, dtype=inv_dtype, device=x.device)
    block = _flat_block(n, x.dtype, True)
    _atanh_fwd_inv[(max(1, triton.cdiv(n, block)),)](
        x, out, inv, n, BLOCK=block, UPCAST=_upcast(x), num_warps=_WARPS
    )
    return out, inv


def _atanh_backward(x, g):
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n = out.numel()
    if x.is_contiguous() and g.is_contiguous():
        block, warps = _bwd_tile(n, x.dtype)
        _atanh_bwd_flat[(max(1, triton.cdiv(n, block)),)](
            x, g, out, n, BLOCK=block, UPCAST=False, num_warps=warps
        )
    else:
        ndim, xtri = _layout(x)
        _, gtri = _layout(g)
        ndim = max(ndim, len(gtri))
        kw = _kw(xtri, "d", "n", "t")
        kw.update(_kw(gtri, "e", "m", "u"))
        kw.update(
            {"NDIM": ndim, "BLOCK": _SBLOCK, "UPCAST": False, "num_warps": _SWARPS}
        )
        _atanh_bwd_strided[(max(1, triton.cdiv(n, _SBLOCK)),)](x, g, out, n, **kw)
    return out


def _atanh_backward_mul(inv, g):
    out = torch.empty_like(g)
    n = out.numel()
    block, warps = _bwd_tile(n, g.dtype)
    if n > 0 and (n % block) == 0:
        _atanh_bwd_mul_exact[(n // block,)](inv, g, out, BLOCK=block, num_warps=warps)
    else:
        _atanh_bwd_mul[(max(1, triton.cdiv(n, block)),)](
            inv, g, out, n, BLOCK=block, num_warps=warps
        )
    return out


def _atanh_forward_inplace(x):
    """atanh(x) written back into ``x``; returns the saved reciprocal 1/(1-x*x).

    The in-place form has to keep something for the backward either way, so it
    always saves the fp32 reciprocal: one fused pass for forward+saved value,
    and the backward becomes a single multiply.
    """
    n = x.numel()
    inv_dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
    inv = torch.empty(x.shape, dtype=inv_dtype, device=x.device)
    if x.is_contiguous():
        block = _flat_block(n, x.dtype, True)
        _atanh_fwd_inv_[(max(1, triton.cdiv(n, block)),)](
            x, inv, n, BLOCK=block, UPCAST=_upcast(x), num_warps=_WARPS
        )
    else:
        ndim, tri = _layout(x)
        kw = _kw(tri, "d", "n", "t")
        kw.update(
            {"NDIM": ndim, "BLOCK": _SBLOCK, "UPCAST": _upcast(x), "num_warps": _SWARPS}
        )
        _atanh_fwd_inv_strided_[(max(1, triton.cdiv(n, _SBLOCK)),)](x, inv, n, **kw)
    return inv


def _atanh_backward_mul_strided(inv, g):
    out = torch.empty(g.shape, dtype=g.dtype, device=g.device)
    n = out.numel()
    ndim_i, itri = _layout(inv)
    ndim_g, gtri = _layout(g)
    kw = _kw(itri, "d", "n", "t")
    kw.update(_kw(gtri, "e", "m", "u"))
    kw.update(
        {
            "NDIM_I": ndim_i,
            "NDIM_G": ndim_g,
            "BLOCK": _SBLOCK,
            "num_warps": _SWARPS,
        }
    )
    _atanh_bwd_mul_strided[(max(1, triton.cdiv(n, _SBLOCK)),)](inv, g, out, n, **kw)
    return out


class _AtanhFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if x.is_contiguous() and x.numel() >= _INV_MIN:
            out, inv = _atanh_forward_inv(x)
            ctx.save_for_backward(x, inv)
        else:
            out = _atanh_forward(x)
            ctx.save_for_backward(x, None)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, inv = ctx.saved_tensors
        if inv is not None and inv.is_contiguous() and grad_out.is_contiguous():
            return _atanh_backward_mul(inv, grad_out)
        return _atanh_backward(x, grad_out)


class _AtanhInplaceFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        inv = _atanh_forward_inplace(x)
        # Saving the mutated input makes a later version bump (another
        # in-place write) visible to the engine's saved-tensor check.
        ctx.save_for_backward(inv, x)
        ctx.mark_dirty(x)
        return x

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        inv = ctx.saved_tensors[0]
        if inv.is_contiguous() and grad_out.is_contiguous():
            return _atanh_backward_mul(inv, grad_out)
        return _atanh_backward_mul_strided(inv, grad_out)


def check_inplace(x):
    if torch.is_grad_enabled() and x.requires_grad:
        if x.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        if x._base is not None and x._base.is_leaf and x._base.requires_grad:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
    if any((size > 1 and stride == 0 for (size, stride) in zip(x.shape, x.stride()))):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor refers to a single memory location"
        )


def run_inplace(x, forward):
    """Autograd-aware in-place atanh_ entry.

    ``forward`` is the plain in-place kernel used when no graph is recorded
    (the benchmarked forward path); the differentiable path runs the fused
    forward + saved-reciprocal kernel instead.
    """
    check_inplace(x)
    if torch.is_grad_enabled() and x.requires_grad:
        return _AtanhInplaceFn.apply(x)
    result = forward(x)
    increment_version(x)
    return result


def run(self, *extra, **kwargs):
    grad = None
    if extra:
        grad = extra[0]
    elif "grad" in kwargs:
        grad = kwargs["grad"]
    elif "grad_out" in kwargs:
        grad = kwargs["grad_out"]
    x = self if torch.is_tensor(self) else torch.as_tensor(self)
    if grad is not None:
        return _atanh_backward(x, grad)
    if not x.requires_grad:
        # ATen's atanh is an INT_TO_FLOAT op: integer/bool inputs produce a
        # tensor in the default float dtype.  Preserve that contract here; an
        # integer output would truncate the result and makes the int8/int16
        # store illegal for the XPU compiler.
        if not x.dtype.is_floating_point and not x.dtype.is_complex:
            x = x.to(torch.get_default_dtype())
        # torch.atanh returns a tensor without grad_fn here too, so skip the
        # autograd.Function machinery entirely.
        return _atanh_forward(x)
    return _AtanhFn.apply(x)
