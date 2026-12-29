import logging
import math
import struct

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.ops.fmod import fmod_scalar as _generic_fmod_scalar
from flag_gems.ops.fmod import fmod_scalar_ as _generic_fmod_scalar_
from flag_gems.ops.fmod import fmod_tensor as _generic_fmod_tensor
from flag_gems.ops.fmod import fmod_tensor_ as _generic_fmod_tensor_
from flag_gems.utils import tl_extra_shim

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=False,
    unroll_num=8,
)


@triton.jit
def _fmod(x, y):
    # Correctly-rounded trunc-based fmod via exact FMA residual + bitwise off-by-one fix.
    #
    # q = trunc(div_rn(x, y)): the correctly-rounded fp32 quotient is truncated toward
    # zero. It differs from trunc(x/y) by +/-1 only when x/y sits within half an ulp of
    # an integer (~1e-5 per-lane rate). In that off-by-one case the exact residual
    # r = fma(-q, y, x) (= x - q*y, single-rounded) is tiny with sign(r) != sign(x).
    # fire (int -1/0) detects it: sign bits differ AND r != 0.
    # o = r + copysign(|y|, x) on fire gives the true remainder exactly.
    # All in int/bitwise ops: cheaper than the float compare/select family on this backend.
    #
    # This is only exact while trunc(x/y) fits fp32 (|x/y| < 2**24); the scalar
    # entry points below guard the divisor/quotient ranges that need it.
    q = tl.div_rn(x, y).to(tl.int32).to(tl.float32)
    r = tl.fma(-q, y, x)
    oi = r.to(tl.int32, bitcast=True)
    xi = x.to(tl.int32, bitcast=True)
    fire = ((oi ^ xi) >> 31) & ((oi | -oi) >> 31)
    cs_i = tl.abs(y).to(tl.int32, bitcast=True) | ((xi >> 31) << 31)
    return r + (cs_i & fire).to(tl.float32, bitcast=True)


@triton.jit
def _fmod_pow2(x, y):
    # Exact fmod for a normal power-of-two divisor y = 2**e (e >= -126).
    #
    # div_rn(x, y) is exact for a power-of-two divisor, so q = trunc(x/y) and
    # the FMA residual is the exact remainder while |x/y| < 2**24. When
    # |x/y| >= 2**24, |x| >= 2**(e+24) implies ulp(x) is a multiple of 2**e,
    # so x is an exact multiple of y and the remainder is zero; no
    # quotient-boundary correction is needed. Subnormal x is below every
    # normal power of two and is returned unchanged (fp32 arithmetic can flush
    # it, so its bits are copied directly); inf/nan x maps to nan.
    xi = x.to(tl.int32, bitcast=True)
    q = tl.div_rn(x, y)
    qf = q.to(tl.int32).to(tl.float32)
    r = tl.fma(-qf, y, x)
    rb = r.to(tl.int32, bitcast=True)
    # |q| >= 2**24 via raw float exponent bits (keeps this an integer compare).
    qbig = (q.to(tl.int32, bitcast=True) & 0x7FFFFFFF) >= 0x4B800000
    # Integer bitwise blends instead of tl.where: selects are slow on this backend.
    m = -(qbig.to(tl.int32))
    rb = (rb & ~m) | ((xi & (-2147483648)) & m)  # big quotient -> signed zero
    e = xi & 0x7F800000
    m = -((e == 0).to(tl.int32))
    rb = (rb & ~m) | (xi & m)  # subnormal / zero x -> x
    m = -((e == 0x7F800000).to(tl.int32))
    rb = (rb & ~m) | ((0x7FC00000 | (xi & (-2147483648))) & m)  # inf / nan x -> nan
    return rb.to(tl.float32, bitcast=True)


@pointwise_dynamic(
    is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")], config=config_
)
@triton.jit
def fmod_func(x, y):
    # Tensor divisors have no quotient bound. The FMA shortcut also returns
    # infinity instead of NaN for an infinite dividend.
    return tl_extra_shim.fmod(x.to(tl.float32), y.to(tl.float32)).to(x.dtype)


@pointwise_dynamic(
    is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")], config=config_
)
@triton.jit
def fmod_func_tensor_scalar(x, y):
    dtype = x.dtype
    return _fmod(x.to(tl.float32), y.to(tl.float32)).to(dtype)


@pointwise_dynamic(
    is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")], config=config_
)
@triton.jit
def fmod_func_tensor_scalar_libdevice(x, y):
    # A Python scalar rounds to the floating tensor dtype before opmath.
    if x.dtype.is_fp16() or x.dtype.is_bf16():
        y = y.to(x.dtype)
    return tl_extra_shim.fmod(x.to(tl.float32), y.to(tl.float32)).to(x.dtype)


@pointwise_dynamic(
    is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")], config=config_
)
@triton.jit
def fmod_func_tensor_scalar_pow2(x, y):
    dtype = x.dtype
    return _fmod_pow2(x.to(tl.float32), y.to(tl.float32)).to(dtype)


_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _use_float_kernel(A, B):
    # The fast kernel widens both inputs directly to fp32. Mixed operands
    # must first round to their common dtype, and integers must stay exact.
    return A.dtype == B.dtype and A.dtype in _FLOAT_DTYPES


def fmod_tensor(A, B):
    logger.debug("GEMS_KUNLUNXIN FMOD_TENSOR")
    if not _use_float_kernel(A, B) or (
        torch.is_grad_enabled() and (A.requires_grad or B.requires_grad)
    ):
        return _generic_fmod_tensor(A, B)
    return fmod_func(A, B)


def _pow2_divisor(B):
    """Return |B| as an exact normal fp32 power of two, else None."""
    if not isinstance(B, (bool, int, float)):
        return None
    try:
        b = float(B)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(b) or b == 0.0:
        return None
    a = abs(b)
    m, e = math.frexp(a)
    if m != 0.5:  # not a power of two
        return None
    e -= 1
    # _fmod_pow2 requires a normal power-of-two divisor; anything outside the
    # fp32 normal range falls back to libdevice.
    if e < -126 or e > 127:
        return None
    return a


def _bf16_divisor(value):
    # XPU can elide a scalar fp32 -> bf16 -> fp32 round trip. Round once
    # before launch so both scalar paths get the same ATen divisor.
    value = float(value)
    if not math.isfinite(value):
        return value
    bits = struct.unpack("I", struct.pack("f", value))[0]
    # Round to nearest even, including ties at the low 16-bit boundary.
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("f", struct.pack("I", bits))[0]


def fmod_scalar(A, B):
    logger.debug("GEMS_KUNLUNXIN FMOD_SCALAR")
    # The specialized kernels compute in fp32, which loses wide operands.
    if A.dtype not in _FLOAT_DTYPES:
        return _generic_fmod_scalar(A, B)
    if A.dtype == torch.bfloat16 and isinstance(B, (int, float)):
        B = _bf16_divisor(B)
    pw = _pow2_divisor(B)
    if pw is not None:
        # Exact, branch-free fast path for power-of-two divisors (e.g. 0.5).
        return fmod_func_tensor_scalar_pow2(A, pw)
    # Exact over the full dtype range for every other divisor (including
    # non-power-of-two and non-finite scalars).
    return fmod_func_tensor_scalar_libdevice(A, B)


def fmod_tensor_(A, B):
    logger.debug("GEMS_KUNLUNXIN FMOD_TENSOR_")
    if not _use_float_kernel(A, B):
        return _generic_fmod_tensor_(A, B)
    return fmod_func(A, B, out0=A)


def fmod_scalar_(A, B):
    logger.debug("GEMS_KUNLUNXIN FMOD_SCALAR_")
    if A.dtype == torch.bfloat16 and isinstance(B, (int, float)):
        B = _bf16_divisor(B)
    if A.dtype == torch.float64 or (
        not A.is_floating_point() and not isinstance(B, int)
    ):
        return _generic_fmod_scalar_(A, B)
    if _p80_candidate_supported(A, B):
        return _p80_fmod_scalar_inplace_run(A, B)
    return fmod_func_tensor_scalar(A, B, out0=A)


# ---------------------------------------------------------------------------
# fmod_scalar_ (aten::fmod_.Scalar, in-place) fast path.
#
# Low-precision floating operands use the rounded divisor and libdevice.
# The fp32 path keeps the FMA-based quotient-boundary correction.
# ---------------------------------------------------------------------------

_P80_BLOCK = 16384
_P80_WARPS = 8
_P80_BLOCK_S = 1024
_P80_WARPS_S = 4
_P80_SMALL_N = 16384
_P80_DTYPES = (torch.float16, torch.float32, torch.bfloat16, torch.int8, torch.uint8)


@triton.jit
def _p80_rem(a, braw, IS_INT: tl.constexpr):
    if IS_INT:
        return a % braw.to(a.dtype)
    if a.dtype.is_fp16() or a.dtype.is_bf16():
        return tl_extra_shim.fmod(a.to(tl.float32), braw.to(a.dtype).to(tl.float32)).to(
            a.dtype
        )
    return _fmod(a.to(tl.float32), braw.to(tl.float32)).to(a.dtype)


@triton.jit
def _p80_fmod_scalar_flat(A, BS, N, IS_INT: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    if base + BLOCK <= N:
        a = tl.load(A + offs)
        tl.store(A + offs, _p80_rem(a, BS, IS_INT))
    else:
        mask = offs < N
        a = tl.load(A + offs, mask=mask)
        tl.store(A + offs, _p80_rem(a, BS, IS_INT), mask=mask)


@triton.jit
def _p80_fmod_scalar_strided(
    A,
    BS,
    N,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    NDIM: tl.constexpr,
    IS_INT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    idx = offs
    off = tl.zeros_like(offs).to(tl.int64)
    if NDIM > 5:
        i5 = idx % s5
        idx = idx // s5
        off += (i5 * t5).to(tl.int64)
    if NDIM > 4:
        i4 = idx % s4
        idx = idx // s4
        off += (i4 * t4).to(tl.int64)
    if NDIM > 3:
        i3 = idx % s3
        idx = idx // s3
        off += (i3 * t3).to(tl.int64)
    if NDIM > 2:
        i2 = idx % s2
        idx = idx // s2
        off += (i2 * t2).to(tl.int64)
    if NDIM > 1:
        i1 = idx % s1
        idx = idx // s1
        off += (i1 * t1).to(tl.int64)
    i0 = idx % s0
    off += (i0 * t0).to(tl.int64)
    a = tl.load(A + off, mask=mask)
    tl.store(A + off, _p80_rem(a, BS, IS_INT), mask=mask)


def _p80_collapse(shape, stride):
    sh, st = [], []
    for s, t in zip(shape, stride):
        if s == 1:
            continue
        if sh and st[-1] == t * s:
            sh[-1] *= s
        else:
            sh.append(s)
            st.append(t)
    return sh, st


def _p80_strided(A, B, is_int):
    sh, st = _p80_collapse(A.shape, A.stride())
    if len(sh) > 6:
        for i in range(sh[0]):
            _p80_strided(A[i], B, is_int)
        return
    n = 1
    for s in sh:
        n *= s
    grid = (max(1, (n + _P80_BLOCK - 1) // _P80_BLOCK),)
    nd = len(sh)
    s = sh + [1] * (6 - nd)
    t = st + [0] * (6 - nd)
    _p80_fmod_scalar_strided[grid](
        A,
        B,
        n,
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        s[5],
        t[0],
        t[1],
        t[2],
        t[3],
        t[4],
        t[5],
        nd,
        is_int,
        _P80_BLOCK,
        num_warps=_P80_WARPS,
    )


def _p80_fmod_scalar_inplace_run(A, B):
    """Candidate in-place scalar fmod: writes into A and returns A."""
    if A.is_contiguous():
        n = A.numel()
        if n <= _P80_SMALL_N:
            block, warps = _P80_BLOCK_S, _P80_WARPS_S
        else:
            block, warps = _P80_BLOCK, _P80_WARPS
        is_int = not A.is_floating_point()
        grid = (max(1, (n + block - 1) // block),)
        _p80_fmod_scalar_flat[grid](A, B, n, is_int, block, num_warps=warps)
        return A

    if A.numel() == 0:
        grid = (1,)
        _p80_fmod_scalar_flat[grid](
            A, B, 0, not A.is_floating_point(), _P80_BLOCK, num_warps=_P80_WARPS
        )
        return A
    _p80_strided(A, B, not A.is_floating_point())
    return A


def _p80_candidate_supported(A, B):
    """Accept only the dtype/scalar classes this fast path is verified for.

    Everything else (bool/complex/fp64 tensors, tensor or non-finite/zero
    divisors, out-of-range integer divisors) keeps the pre-existing FlagGems
    implementation, so the candidate adds no new contract surface.
    """
    dtype = A.dtype
    if dtype not in _P80_DTYPES:
        return False
    if isinstance(B, bool) or torch.is_tensor(B):
        return False
    try:
        b = float(B)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(b):
        return False
    if dtype == torch.int8:
        return -128.0 <= b <= 127.0
    if dtype == torch.uint8:
        return 0.0 < b <= 255.0
    return b != 0.0
