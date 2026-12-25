"""Triton implementation of aten::special_i1e (exponentially scaled modified
Bessel function of the first kind, order 1):  out = I1(x) * exp(-|x|).

The scaled asymptotic form of the large-|x| branch is used directly so the
result never overflows (I1 itself overflows in fp32 near |x| ~ 91.4 while
exp(-|x|) underflows near |x| ~ 88); all arithmetic is done in fp32 and the
result is narrowed back to the input dtype.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# The reference operator wrapper emits this trace line (observable behaviour
# asserted by the shared suite).  The candidate replaces that wrapper, so the
# same line is emitted here.
_LOG = logging.getLogger("flag_gems.ops.special_i1e")

_BLOCK = 1024
_NUM_WARPS = 4
_MIN_BLOCKS = 128


@triton.jit
def _i1e_contig_kernel(
    x_ptr, o_ptr, n_elements, EVEN: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    # EVEN tiles need no tail predicate at all: dropping the mask and the `other`
    # operand removes the per-element compare/select bookkeeping from both the
    # load and the store.  The masked form is kept for ragged sizes.
    if EVEN:
        x = tl.load(x_ptr + offs)
    else:
        x = tl.load(x_ptr + offs, mask=offs < n_elements, other=0.0)
    xf = x.to(tl.float32)
    ax = tl.abs(xf)

    # |x| <= 3.75 : I1(x) = x * P((x/3.75)^2), then scaled by exp(-|x|).
    y = xf * 0.26666666666666666
    z = y * y
    p = 0.00032411
    p = 0.00301532 + z * p
    p = 0.02658733 + z * p
    p = 0.15084934 + z * p
    p = 0.51498869 + z * p
    p = 0.87890594 + z * p
    p = 0.5 + z * p

    # Block-uniform guard: with normal-ish inputs almost every tile is entirely
    # inside the small-|x| region, in which case the large-|x| branch (Horner in
    # 1/|x|, an IEEE division, a sqrt and a second division) is dead work that the
    # element-wise select below would throw away.  Tiles that contain any
    # |x| > 3.75 (and any tile containing inf, since abs(inf) = inf) take the
    # full two-branch path.  A NaN tile may take the small path, which is
    # NaN-propagating for the affected lanes, so results are unchanged.
    if tl.max(ax) > 3.75:
        small = xf * p * tl.exp(-ax)
        # |x| > 3.75 : asymptotic form with exp(-|x|) folded in (no overflow).
        t = 3.75 / ax
        q = -0.00420059
        q = 0.01787654 + t * q
        q = -0.02895312 + t * q
        q = 0.02282967 + t * q
        q = -0.01031555 + t * q
        q = 0.00163801 + t * q
        q = -0.00362018 + t * q
        q = -0.03988024 + t * q
        q = 0.39894228 + t * q
        large = q / tl.sqrt(ax)
        # I1e is odd.
        large = tl.where(xf < 0, -large, large)
        res = tl.where(ax <= 3.75, small, large)
    else:
        res = xf * p * tl.exp(-ax)

    if EVEN:
        tl.store(o_ptr + offs, res.to(o_ptr.dtype.element_ty))
    else:
        tl.store(o_ptr + offs, res.to(o_ptr.dtype.element_ty), mask=offs < n_elements)


@triton.jit
def _i1e_strided_kernel(
    x_ptr,
    o_ptr,
    n_elements,
    SHAPE: tl.constexpr,
    XSTR: tl.constexpr,
    OSTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    flat = pid * BLOCK + tl.arange(0, BLOCK)
    mask = flat < n_elements

    rem = flat
    x_off = tl.zeros([BLOCK], dtype=tl.int32)
    o_off = tl.zeros([BLOCK], dtype=tl.int32)
    for d in range(len(SHAPE) - 1, -1, -1):
        s = SHAPE[d]
        idx = rem % s
        rem = rem // s
        x_off += idx * XSTR[d]
        o_off += idx * OSTR[d]

    x = tl.load(x_ptr + x_off, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    ax = tl.abs(xf)

    y = xf * 0.26666666666666666
    z = y * y
    p = 0.00032411
    p = 0.00301532 + z * p
    p = 0.02658733 + z * p
    p = 0.15084934 + z * p
    p = 0.51498869 + z * p
    p = 0.87890594 + z * p
    p = 0.5 + z * p
    small = xf * p * tl.exp(-ax)

    t = 3.75 / ax
    q = -0.00420059
    q = 0.01787654 + t * q
    q = -0.02895312 + t * q
    q = 0.02282967 + t * q
    q = -0.01031555 + t * q
    q = 0.00163801 + t * q
    q = -0.00362018 + t * q
    q = -0.03988024 + t * q
    q = 0.39894228 + t * q
    large = q / tl.sqrt(ax)
    large = tl.where(xf < 0, -large, large)

    res = tl.where(ax <= 3.75, small, large)
    tl.store(o_ptr + o_off, res.to(o_ptr.dtype.element_ty), mask=mask)


def _launch(x: torch.Tensor, out: torch.Tensor) -> None:
    n = x.numel()
    if n == 0:
        return
    block = _BLOCK
    grid = (triton.cdiv(n, block),)
    if x.is_contiguous() and out.is_contiguous():
        _i1e_contig_kernel[grid](
            x, out, n, EVEN=(n % block == 0), BLOCK=block, num_warps=_NUM_WARPS
        )
        return
    shape = tuple(x.shape) or (1,)
    if len(shape) > 8:
        raise ValueError("special_i1e: rank > 8 non-contiguous input is unsupported")
    xstr = tuple(x.stride()) or (0,)
    ostr = tuple(out.stride()) or (0,)
    _i1e_strided_kernel[grid](
        x,
        out,
        n,
        SHAPE=shape,
        XSTR=xstr,
        OSTR=ostr,
        BLOCK=block,
        num_warps=_NUM_WARPS,
    )


def special_i1e(self, out=None):
    logger.debug("GEMS_ILUVATAR SPECIAL_I1E")
    """aten::special_i1e(self) and aten::special_i1e.out(self, out=...)."""
    if _LOG.isEnabledFor(logging.DEBUG):
        _LOG.debug("GEMS SPECIAL_I1E")
    x = self
    if out is None:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _launch(x, out)
    return out
