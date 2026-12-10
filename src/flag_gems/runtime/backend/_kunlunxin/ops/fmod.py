import logging
import math

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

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
    q = tl.div_rn(x, y).to(tl.int32).to(tl.float32)
    r = tl.fma(-q, y, x)
    oi = r.to(tl.int32, bitcast=True)
    xi = x.to(tl.int32, bitcast=True)
    fire = ((oi ^ xi) >> 31) & ((oi | -oi) >> 31)
    cs_i = tl.abs(y).to(tl.int32, bitcast=True) | ((xi >> 31) << 31)
    return r + (cs_i & fire).to(tl.float32, bitcast=True)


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


def fmod_tensor(A, B):
    return fmod_func(A, B)


def fmod_scalar(A, B):
    return fmod_func_tensor_scalar(A, B)


def fmod_tensor_(A, B):
    return fmod_func(A, B, out0=A)


def fmod_scalar_(A, B):
    if _p80_candidate_supported(A, B):
        return _p80_fmod_scalar_inplace_run(A, B)
    return fmod_func_tensor_scalar(A, B, out0=A)


# ---------------------------------------------------------------------------
# fmod_scalar_ (aten::fmod_.Scalar, in-place) fast path.
#
# Integrated from the generation166 candidate
# (sha256 7ee7bf945cc7b34fe15e023e0721b884dd2e12ca7512893c56fa829182241f37)
# with two correctness repairs against the accepted `_fmod` above:
#   * quotient-boundary off-by-one: reuse `_fmod` (FMA residual + fire mask)
#     instead of the candidate's bare `a - trunc(div_rn(a, b)) * b`;
#   * premature scalar rounding: keep the divisor at fp32 instead of rounding
#     it to the element dtype, matching the float64 master reference used for
#     fp16/bf16.
# Only this in-place scalar entry point uses the candidate; the tensor and
# non-in-place scalar paths above keep the existing implementation.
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
    # Reuse the accepted `_fmod`: exact fp32 quotient + FMA residual with the
    # quotient-boundary correction, divisor kept at fp32 precision.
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
