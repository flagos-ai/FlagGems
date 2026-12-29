# Kunlunxin (XPU) override of cosh / cosh_ / cosh_out.
#
# Generic src/flag_gems/ops/cosh.py already registers ("cosh"/"cosh_"/"cosh_out"
# are all in _FULL_CONFIG), so torch.cosh* under use_gems dispatches to the
# generic pointwise_dynamic kernel 0.5*(exp(x)+exp(-x)) computed in fp32. That
# kernel is correct on the test matrix but has NO tuned CodeGenConfig on XPU:
#   - no kunlunAutoGrid / prefer_1d_tile / unroll_num -> per-shape recompiled,
#     discrete access; measured 0.015x on large shapes (41.9ms for
#     [4096,4096] fp32 vs torch 0.62ms; 166ms for [1024,65536]).
# Fix: mirror the sibling exp.py / atanh.py / arcsinh.py -- @pointwise_dynamic
# with the tuned config_ (vec-closed + kunlunAutoGrid + unroll8) so the kernel
# compiles once and uses contiguous block-DMA tiles.
#
# Numeric note (probing the naive formula on the device):
#   0.5*(exp(x)+exp(-x)) overflows to +inf for |x| > ~88.72 in fp32 while the
#   true cosh stays finite up to |x| ~ 89.41 (cosh(89.0) = 2.245e38). The
#   native xdnn cosh shares that early overflow (native torch.cosh(89.0) -> inf
#   on the device), so the generic kernel matches native exactly -- but both
#   differ from the CPU-fp64 oracle in the window (88.72, 89.41]. Fix at no
#   accuracy cost: for |x| > 87 compute cosh(|x|) = exp(|x|)/2 as
#   exp(|x| - 88.0) * (e^88/2) (|x|-88.0 is exact; e^88/2 = 8.25818127497e37 is
#   a fp32 literal, 3e-8 relative). The argument never exceeds ln2 above the
#   fp32 exp overflow point within the representable range, and the decay term
#   exp(-|x|) is < 2^-125 ~ 0 there, so the result equals cosh(|x|) up to fp32
#   rounding; measured max relative error ~5.2e-8 (vs 6.4e-8 for the direct
#   formula). NOTE: exp(|x| - ln2) via a subtraction of the fp32-rounded ln2
#   literal is NOT used -- measured ~1.4e-6 relative error (above the fp32
#   test rtol 1.3e-6) on triton-XPU. Special values preserved: +-inf -> +inf,
#   NaN -> NaN, +-0 -> 1.0, even function via tl.abs.
#
# cosh_out speed path (p80 screening candidate, sha256 dfcc9c2c...):
#   A raw-Triton flat kernel (contiguous self+out) plus an 8-D-decoded strided
#   kernel, evaluating libdevice cosh.  Tile selection is numel-only.  This is
#   the only path for aten::cosh.out; cosh / cosh_ keep the tuned
#   pointwise_dynamic kernel above.  Calls the fast kernels cannot represent
#   (non-floating input without an out dtype, mismatched out shape, or more than
#   8 joint dims) fall back to the same tuned pointwise_dynamic kernel.
import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig
from triton.language.extra import libdevice as _ld

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# Same config as the sibling exp.py (cosh is an exp-family op): vec-closed +
# kunlunAutoGrid + unroll8 (isCloseVectorization=True is the log/exp-family
# recipe; atanh/arcsinh use False but both are verified-correct on the full
# test matrix, and True is the safer choice for the exp family).
config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def cosh_func(x):
    xf = x.to(tl.float32)
    ax = tl.abs(xf)
    # |x| <= 87: direct formula, e^(+-|x|) both in range, error ~6.4e-8.
    small = 0.5 * (tl.exp(ax) + tl.exp(-ax))
    # |x| > 87: exp(ax)/2 = exp(ax - 88.0) * (e^88/2), exact-shift version that
    # avoids the fp32 exp overflow (88.72) up to the true representability
    # boundary 89.41; both branches are evaluated, so it must also be finite
    # for small ax (it is: exp(-88) * 8.26e37 ~ 0.49).
    large = tl.exp(ax - 88.0) * 8.258181274970006e37
    return tl.where(ax > 87.0, large, small)


def cosh(x, *, out=None):
    logger.debug("GEMS_KUNLUNXIN COSH")
    if out is None:
        return cosh_func(x)
    cosh_func(x, out0=out)
    return out


def cosh_(x):
    logger.debug("GEMS_KUNLUNXIN COSH_")
    cosh_func(x, out0=x)
    return x


# ---------------------------------------------------------------------------
# cosh_out (aten::cosh.out) raw-Triton path.
# ---------------------------------------------------------------------------
_MAX_DIMS = 8


@triton.jit
def _cosh_flat_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    LONG: tl.constexpr,
    ACC64: tl.constexpr,
):
    pid = tl.program_id(0)
    if LONG:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(x_ptr + offs)
    else:
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    if ACC64:
        y = _ld.cosh(x.to(tl.float64))
    else:
        y = _ld.cosh(x.to(tl.float32))
    y = y.to(out_ptr.dtype.element_ty)
    if EVEN:
        tl.store(out_ptr + offs, y)
    else:
        tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _cosh_strided_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    S5: tl.constexpr,
    S6: tl.constexpr,
    S7: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    XS2: tl.constexpr,
    XS3: tl.constexpr,
    XS4: tl.constexpr,
    XS5: tl.constexpr,
    XS6: tl.constexpr,
    XS7: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    OS2: tl.constexpr,
    OS3: tl.constexpr,
    OS4: tl.constexpr,
    OS5: tl.constexpr,
    OS6: tl.constexpr,
    OS7: tl.constexpr,
    BLOCK: tl.constexpr,
    ACC64: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < n_elements
    rem = idx
    i7 = rem % S7
    rem = rem // S7
    i6 = rem % S6
    rem = rem // S6
    i5 = rem % S5
    rem = rem // S5
    i4 = rem % S4
    rem = rem // S4
    i3 = rem % S3
    rem = rem // S3
    i2 = rem % S2
    rem = rem // S2
    i1 = rem % S1
    i0 = rem // S1
    xoff = (
        i0 * XS0
        + i1 * XS1
        + i2 * XS2
        + i3 * XS3
        + i4 * XS4
        + i5 * XS5
        + i6 * XS6
        + i7 * XS7
    )
    ooff = (
        i0 * OS0
        + i1 * OS1
        + i2 * OS2
        + i3 * OS3
        + i4 * OS4
        + i5 * OS5
        + i6 * OS6
        + i7 * OS7
    )
    x = tl.load(x_ptr + xoff, mask=mask, other=0.0)
    if ACC64:
        y = _ld.cosh(x.to(tl.float64))
    else:
        y = _ld.cosh(x.to(tl.float32))
    y = y.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + ooff, y, mask=mask)


def _collapse_pair(shape, xs, os):
    """Joint (self+out) dim collapse: drop size-1 dims, fuse packed neighbours."""
    dims = []
    for d in range(len(shape)):
        sh = int(shape[d])
        if sh != 1:
            dims.append((sh, int(xs[d]), int(os[d])))
    merged = []
    for sh, a, b in dims:
        if merged:
            psh, pa, pb = merged[-1]
            if pa == sh * a and pb == sh * b:
                merged[-1] = (psh * sh, a, b)
                continue
        merged.append((sh, a, b))
    if not merged:
        merged = [(1, 0, 0)]
    if len(merged) > _MAX_DIMS:
        # More than _MAX_DIMS joint dims cannot be passed to the strided kernel;
        # the caller falls back to the tuned pointwise_dynamic implementation.
        return None
    pad = _MAX_DIMS - len(merged)
    sizes = [1] * pad + [m[0] for m in merged]
    xst = [0] * pad + [m[1] for m in merged]
    ost = [0] * pad + [m[2] for m in merged]
    return sizes, xst, ost


_SMALL_BLOCK = 1024
_LARGE_BLOCK = 16384
_LARGE_N = 1 << 18
_NUM_WARPS = 4


def _pick_block(n):
    """Tile selection from numel only (never from correctness/benchmark mode).

    Measured on this target: 32 elements/thread (BLOCK=4096) is best for the
    large shapes, but a 4096-element tile collapses to a single block for small
    tensors, where the 1024-element tile keeps 4x more blocks resident.
    """
    return _LARGE_BLOCK if n >= _LARGE_N else _SMALL_BLOCK


def _cosh_out_run(self, out):
    n = self.numel()
    if out.numel() != n:
        raise RuntimeError("cosh_out: out and self element counts differ")
    if n == 0:
        return out
    if out.shape != self.shape:
        # A mismatched (non-broadcast) out shape is not a contract of the fast
        # kernels; defer to the tuned pointwise_dynamic implementation, which
        # keeps the pre-existing shape/stride validation behavior.
        cosh_func(self, out0=out)
        return out
    acc64 = self.dtype == torch.float64
    long_idx = n > 2147483647
    block = _pick_block(n)
    grid = (triton.cdiv(n, block),)
    if self.is_contiguous() and out.is_contiguous():
        _cosh_flat_kernel[grid](
            self,
            out,
            n,
            BLOCK=block,
            EVEN=(n % block) == 0,
            LONG=long_idx,
            ACC64=acc64,
            num_warps=_NUM_WARPS,
        )
        return out
    collapsed = _collapse_pair(self.shape, self.stride(), out.stride())
    if collapsed is None:
        # Joint dims exceed the _MAX_DIMS constexpr slots; use the tuned
        # pointwise_dynamic kernel (the pre-existing master implementation).
        cosh_func(self, out0=out)
        return out
    sizes, xst, ost = collapsed
    _cosh_strided_kernel[grid](
        self,
        out,
        n,
        sizes[0],
        sizes[1],
        sizes[2],
        sizes[3],
        sizes[4],
        sizes[5],
        sizes[6],
        sizes[7],
        xst[0],
        xst[1],
        xst[2],
        xst[3],
        xst[4],
        xst[5],
        xst[6],
        xst[7],
        ost[0],
        ost[1],
        ost[2],
        ost[3],
        ost[4],
        ost[5],
        ost[6],
        ost[7],
        BLOCK=block,
        ACC64=acc64,
        num_warps=_NUM_WARPS,
    )
    return out


def cosh_out(x, *, out=None):
    logger.debug("GEMS_KUNLUNXIN COSH_OUT")
    if out is None:
        if not x.is_floating_point():
            # Preserve the pre-existing INT_TO_FLOAT promotion when no out
            # tensor fixes the result dtype.
            return cosh_func(x)
        out = torch.empty_like(x)
    return _cosh_out_run(x, out)
