# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Accurate float32 pow with std::pow (C99) semantics for Iluvatar.

The BI-V150 device has no usable fp64 datapath: fp64 arithmetic returns zeros
and the fp32 -> fp64 conversion is not IEEE for inf/NaN/-0.  float_power is
therefore evaluated on the fp32 datapath, but the device libdevice powf is only
accurate to ~3 ULP, which exceeds the float64 result tolerance (rtol 1e-7) after
the value is widened.  log2 and exp2 are evaluated in double-float (a hi + lo
pair of fp32 values, ~48 bits) here, so the final fp32 value is correctly
rounded (<= 0.5 ULP, i.e. <= 6e-8 relative), and special results (+-0, +-inf,
NaN) are written as exact fp64 bit patterns through an int64 view of the
output buffer.
"""

import torch
import triton
import triton.language as tl

LN2_HI = tl.constexpr(0.6931471824645996)
LN2_LO = tl.constexpr(-1.9046542121259336e-09)
LOG2E_HI = tl.constexpr(1.4426950216293335)
LOG2E_LO = tl.constexpr(1.925963033500011e-08)


@triton.jit
def _two_sum(a, b):
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


@triton.jit
def _quick_two_sum(a, b):
    s = a + b
    e = b - (s - a)
    return s, e


@triton.jit
def _two_prod(a, b):
    p = a * b
    e = tl.math.fma(a, b, -p)
    return p, e


@triton.jit
def _df_add(ah, al, bh, bl):
    sh, sl = _two_sum(ah, bh)
    sl = sl + (al + bl)
    return _quick_two_sum(sh, sl)


@triton.jit
def _df_mul(ah, al, bh, bl):
    ph, pl = _two_prod(ah, bh)
    pl = tl.math.fma(ah, bl, tl.math.fma(al, bh, pl))
    return _quick_two_sum(ph, pl)


@triton.jit
def _df_mul_f(ah, al, b):
    ph, pl = _two_prod(ah, b)
    pl = tl.math.fma(al, b, pl)
    return _quick_two_sum(ph, pl)


@triton.jit
def _neg_f32(x):
    """Flip the sign bit (keeps -0.0; ``-x`` loses it on this backend)."""
    sign = tl.full((), -2147483648, tl.int32)
    return (x.to(tl.int32, bitcast=True) ^ sign).to(tl.float32, bitcast=True)


@triton.jit
def _log_poly(u2h, u2l):
    """sum_{k=0}^{13} u^(2k)/(2k+1) in double-float (Horner)."""
    ah = 0.03703703731298447
    al = -2.759474315716659e-10
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.03999999910593033, 8.940696516468449e-10)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.043478261679410934, -8.098456905081264e-10)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.0476190485060215, -8.869738832295582e-10)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.05263157933950424, -3.9213582381236733e-10)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.05882352963089943, -2.1913472425527658e-10)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.06666667014360428, -3.47693762670076e-09)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.07692307978868484, -2.8656079731348427e-09)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.09090909361839294, -2.709302115988521e-09)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.1111111119389534, -8.278422947149977e-10)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.1428571492433548, -6.38621200366174e-09)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.20000000298023224, -2.9802322831784522e-09)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 0.3333333432674408, -9.934107758624577e-09)
    ah, al = _df_mul(ah, al, u2h, u2l)
    ah, al = _df_add(ah, al, 1.0, 0.0)
    return ah, al


@triton.jit
def _log2_df(x):
    """log2(x) as a double-float pair for positive finite fp32 x."""
    small = x < 1.1754943508222875e-38
    xs = tl.where(small, x * 16777216.0, x)
    bits = xs.to(tl.int32, bitcast=True)
    k = ((bits >> 23) & 0xFF).to(tl.float32) - 127.0
    k = tl.where(small, k - 24.0, k)
    m = ((bits & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
    # u = (m - 1) / (m + 1) in double-float, |u| <= 1/3
    d = m - 1.0
    s_hi, s_lo = _two_sum(m, 1.0)
    u_hi = d / s_hi
    p, pe = _two_prod(u_hi, s_hi)
    r = ((d - p) - pe) - u_hi * s_lo
    u_lo = r / s_hi
    u_hi, u_lo = _quick_two_sum(u_hi, u_lo)
    u2h, u2l = _df_mul(u_hi, u_lo, u_hi, u_lo)
    ah, al = _log_poly(u2h, u2l)
    lh, ll = _df_mul(ah, al, u_hi, u_lo)
    lh = lh * 2.0
    ll = ll * 2.0
    # log2(m) = ln(m) * log2(e)
    qh, ql = _df_mul(lh, ll, LOG2E_HI, LOG2E_LO)
    # log2(x) = k + log2(m)
    qh, ql = _df_add(qh, ql, k, 0.0)
    return qh, ql


@triton.jit
def _exp_poly(th, tl):
    """sum_{j=0}^{13} t^j/j! in double-float (Horner, |t| <= 0.35)."""
    ah = 1.6059044372074283e-10
    al = -5.352526511562726e-18
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 2.0876755879584152e-09, 1.1082839147459852e-16)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 2.5052107943679403e-08, 4.4176230446483665e-16)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 2.755731998149713e-07, -7.575112209051195e-15)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 2.7557318844628753e-06, 3.793571224297229e-14)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 2.4801587642286904e-05, -3.40699609366682e-13)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 0.00019841270113829523, -2.725596874933456e-12)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 0.0013888889225199819, -3.3631094437103215e-11)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 0.008333333767950535, -4.34617203337595e-10)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 0.0416666679084301, -1.2417634698280722e-09)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 0.1666666716337204, -4.967053879312289e-09)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 0.5, 0.0)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 1.0, 0.0)
    ah, al = _df_mul(ah, al, th, tl)
    ah, al = _df_add(ah, al, 1.0, 0.0)
    return ah, al


@triton.jit
def _exp2_df(zh, zl):
    """2^z for a double-float z with |z| <= 300 -> correctly rounded fp32."""
    n_f = tl.floor(zh + 0.5)
    fh, fl = _two_sum(zh, -n_f)
    fl = fl + zl
    fh, fl = _quick_two_sum(fh, fl)
    th, tlo = _df_mul(fh, fl, LN2_HI, LN2_LO)
    rh, rl = _exp_poly(th, tlo)
    r = rh + rl
    ni = n_f.to(tl.int32)
    # Scale by 2^n in two power-of-two factors so the exponent field stays in
    # range; the second factor is 1.0 for every in-range exponent.
    c = tl.minimum(tl.maximum(ni, -126), 127)
    scale = ((c + 127) << 23).to(tl.float32, bitcast=True)
    r = r * scale
    rem = tl.minimum(tl.maximum(ni - c, -126), 127)
    scale2 = ((rem + 127) << 23).to(tl.float32, bitcast=True)
    r = r * scale2
    return r


@triton.jit
def _pow_acc(ax, y):
    """|ax|^y for finite ax > 0 and finite y (relative error ~1e-12)."""
    lh, ll = _log2_df(ax)
    zh, zl = _df_mul_f(lh, ll, y)
    zh_c = tl.minimum(tl.maximum(zh, -300.0), 300.0)
    r = _exp2_df(zh_c, zl)
    r = tl.where(zh > 128.0, float("inf"), r)
    r = tl.where(zh < -150.0, 0.0, r)
    return r


@triton.jit
def _pow_ieee(x, y):
    """pow(x, y) on fp32 with C99 / std::pow special-value semantics."""
    nan = float("nan")
    inf = float("inf")
    ax = tl.abs(x)
    x_bits = x.to(tl.int32, bitcast=True)
    sign_x = x_bits < 0
    is_x_nan = x != x
    is_y_nan = y != y
    is_x_zero = x == 0.0
    is_x_inf = ax == inf
    neg_zero = is_x_zero & sign_x
    neg_x = sign_x & (~is_x_zero) & (~is_x_nan)
    neg0 = _neg_f32(tl.full((), 0.0, tl.float32))
    y_zero = y == 0.0
    y_pos = y > 0.0
    y_abs_inf = tl.abs(y) == inf
    ay = tl.abs(y)
    ay_floor = tl.floor(ay)
    y_odd = ((ay == ay_floor) | (ay >= 16777216.0)) & (
        (ay - 2.0 * tl.floor(ay * 0.5)) == 1.0
    )
    y_int = (ay == ay_floor) | (ay >= 16777216.0)

    ax_safe = tl.where((ax > 0.0) & (~is_x_inf), ax, 1.0)
    y_safe = tl.where(y_abs_inf | is_y_nan, 1.0, y)
    res = _pow_acc(ax_safe, y_safe)
    # negative finite base: NaN for non-integral exponent, sign for odd integers
    res = tl.where(neg_x & (~y_int), nan, res)
    res = tl.where(neg_x & y_int & y_odd, _neg_f32(res), res)

    # y == 1 -> x
    res = tl.where(y == 1.0, x, res)
    # y == +-inf (|x| == 1 gives 1; also covers x == -1)
    near_one = ax == 1.0
    res = tl.where(
        y_abs_inf,
        tl.where(near_one, 1.0, tl.where((ax > 1.0) == y_pos, inf, 0.0)),
        res,
    )
    # x == +-inf
    res = tl.where(
        is_x_inf,
        tl.where(
            y_pos,
            tl.where(sign_x, tl.where(y_odd, -inf, inf), inf),
            tl.where(sign_x, tl.where(y_odd, neg0, 0.0), 0.0),
        ),
        res,
    )
    # x == +-0
    res = tl.where(
        is_x_zero,
        tl.where(
            y_pos,
            tl.where(neg_zero & y_odd, neg0, 0.0),
            tl.where(neg_zero & y_odd, -inf, inf),
        ),
        res,
    )
    # NaN operand (pow(x, 0) and pow(1, y) keep their exact value below)
    res = tl.where(is_x_nan | is_y_nan, nan, res)
    res = tl.where(x == 1.0, 1.0, res)
    res = tl.where(y_zero, 1.0, res)
    return res


@triton.jit
def _store_f32_as_f64(out_ptr, out_bits_ptr, offs, mask, y):
    """Store fp32 ``y`` as fp64 into ``out_ptr`` with exact special bit patterns.

    The device fp32 -> fp64 cast is exact for finite normal values but maps
    inf/NaN/-0 to unrelated finite numbers, so special lanes are written as
    int64 fp64 bit patterns through a second pointer to the same buffer.
    """
    nan_bits = tl.full((), 9221120237041090560, tl.int64)
    inf_bits = tl.full((), 9218868437227405312, tl.int64)
    ninf_bits = tl.full((), -4503599627370496, tl.int64)
    nzero_bits = tl.full((), -9223372036854775808, tl.int64)
    zero_bits = tl.full((), 0, tl.int64)
    y_bits = y.to(tl.int32, bitcast=True)
    y_nan = y != y
    y_inf = tl.abs(y) == float("inf")
    y_zero = y == 0.0
    neg = y_bits < 0
    special = y_nan | y_inf | y_zero
    pattern = tl.where(
        y_nan,
        nan_bits,
        tl.where(
            y_inf,
            tl.where(neg, ninf_bits, inf_bits),
            tl.where(neg, nzero_bits, zero_bits),
        ),
    )
    tl.store(out_ptr + offs, y.to(tl.float64), mask=mask & (~special))
    tl.store(out_bits_ptr + offs, pattern, mask=mask & special)


@triton.jit
def _store_strided_f64_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy contiguous int64 lanes into ``dst`` at ``dst``'s own strides.

    Both pointers are int64 views of fp64 buffers: fp64 ``tl.load`` returns
    zeros on this backend, while an int64 lane carries the fp64 bit pattern
    verbatim.  The host copy kernels have no usable fp64 strided path either,
    so a non-contiguous out buffer is filled through this strided-store kernel.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    val = tl.load(src_ptr + offs, mask=mask)
    if RANK == 0:
        dst_off = tl.zeros_like(offs)
    else:
        dims = [d0, d1, d2, d3, d4, d5, d6, d7]
        strides = [s0, s1, s2, s3, s4, s5, s6, s7]
        rem = offs
        dst_off = tl.zeros_like(offs)
        for j in tl.static_range(RANK - 1, -1, -1):
            idx = rem % dims[j]
            rem = rem // dims[j]
            dst_off += idx * strides[j]
    tl.store(dst_ptr + dst_off, val, mask=mask)


def _prepare_out(out, shape, device):
    """Validate/shape caller ``out`` exactly like the generic float_power out ops."""
    if out.dtype != torch.float64:
        raise RuntimeError(
            f"the output given to float_power has dtype {out.dtype} "
            "but the operation's result requires dtype Double"
        )
    if out.device != device:
        raise RuntimeError(
            f"Expected out tensor to have device {device}, but got {out.device} instead"
        )
    if out.shape != shape:
        out.resize_(shape)
    return out


def _strided_copy_f64(src, dst):
    """Fill non-contiguous fp64 ``dst`` from contiguous ``src`` (same numel)."""
    n = dst.numel()
    if n == 0:
        return
    rank = dst.dim()
    if rank > 8:
        raise RuntimeError(
            f"float_power out supports at most 8 dimensions on Iluvatar, got {rank}"
        )
    dims = list(dst.shape) + [1] * (8 - rank)
    strides = list(dst.stride()) + [0] * (8 - rank)
    src_bits = src.view(torch.int64)
    dst_bits = torch.empty(0, dtype=torch.int64, device=dst.device).set_(
        dst.untyped_storage(), dst.storage_offset(), (n,), (1,)
    )
    block = 1024
    grid = (triton.cdiv(n, block),)
    _store_strided_f64_kernel[grid](
        src_bits,
        dst_bits,
        n,
        dims[0],
        dims[1],
        dims[2],
        dims[3],
        dims[4],
        dims[5],
        dims[6],
        dims[7],
        strides[0],
        strides[1],
        strides[2],
        strides[3],
        strides[4],
        strides[5],
        strides[6],
        strides[7],
        RANK=rank,
        BLOCK=block,
        num_warps=4,
    )
