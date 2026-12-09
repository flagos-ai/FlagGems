import logging
import math

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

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
    dtype = x.dtype
    return _fmod(x.to(tl.float32), y.to(tl.float32)).to(dtype)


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
    # Exactly-rounded fp32 fmod over the whole dtype range (libdevice fmodf).
    dtype = x.dtype
    return tl_extra_shim.fmod(x.to(tl.float32), y.to(tl.float32)).to(dtype)


@pointwise_dynamic(
    is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")], config=config_
)
@triton.jit
def fmod_func_tensor_scalar_pow2(x, y):
    dtype = x.dtype
    return _fmod_pow2(x.to(tl.float32), y.to(tl.float32)).to(dtype)


def fmod_tensor(A, B):
    return fmod_func(A, B)


_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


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


def fmod_scalar(A, B):
    logger.debug("GEMS FMOD_SCALAR")
    if A.dtype in _FLOAT_DTYPES:
        pw = _pow2_divisor(B)
        if pw is not None:
            # Exact, branch-free fast path for power-of-two divisors (e.g. 0.5).
            return fmod_func_tensor_scalar_pow2(A, pw)
    # Exact over the full dtype range for every other divisor (including
    # non-power-of-two and non-finite scalars).
    return fmod_func_tensor_scalar_libdevice(A, B)


def fmod_tensor_(A, B):
    return fmod_func(A, B, out0=A)


def fmod_scalar_(A, B):
    return fmod_func_tensor_scalar(A, B, out0=A)
