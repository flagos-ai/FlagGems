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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import CodeGenConfig
from flag_gems.utils.pow_special import pow_special as _pow_special_f32
from flag_gems.utils.shape_utils import broadcast_shapes
from flag_gems.utils.type_utils import type_promotion

logger = logging.getLogger(__name__)

# The double-float pow keeps many fp32 vectors live at once: with the default
# 512-element Ascend tile the lowered kernel needs ~395 KiB of unified buffer
# against the 192 KiB limit.  A 128-element tile halves it twice and still fits
# after automatic multi-buffering.
_POW_CODEGEN_CONFIG = CodeGenConfig(
    max_tile_size=128,
    max_grid_size=(CORE_NUM, 1, 1),
    max_num_warps_per_cta=32,
    prefer_block_pointer=False,
    prefer_1d_tile=True,
)


# The CANN libdevice fp32 pow is off by up to ~8.5e-6 relative error, well past
# the fp32 test tolerance (1.3e-6).  Compute pow as 2**(y * log2(x)) where
# log2(x) and y*log2(x) are kept as fp32 double-floats, then evaluate the final
# exp2 on a reduced argument in [-0.5, 0.5].  This reproduces the accurate
# Radeon path but uses Dekker splitting instead of FMA: tl.math.fma is not
# fused on Ascend (fma(a, b, -a*b) evaluates to 0), so error-free products must
# be built from plain fp32 multiplies and adds.


@triton.jit
def _two_sum_f32(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


@triton.jit
def _two_prod_f32(a, b):
    # Dekker splitting (2**12 + 1) into 12-bit hi/lo halves.
    p = a * b
    c = 4097.0
    ta = a * c
    ah = ta - (ta - a)
    al = a - ah
    tb = b * c
    bh = tb - (tb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


@triton.jit
def _log2_f32(x):
    # log2(x) = hi + lo for finite x > 0, via ln(m) = 2 atanh((m - 1) / (m + 1))
    # with m in [sqrt(0.5), sqrt(2)] so |t| <= 0.1716.
    sub = x < 1.1754943508222875e-38
    xs = tl.where(sub, x * 16777216.0, x)
    bits = xs.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) - 127
    m = ((bits & 0x7FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
    big = m > 1.41421356
    m = tl.where(big, m * 0.5, m)
    e = e + big.to(tl.int32) - sub.to(tl.int32) * 24
    num = m - 1.0
    dh, dl = _two_sum_f32(m, 1.0)
    th = num / dh
    ph, pl = _two_prod_f32(th, dh)
    tlo = (num - ph - pl - th * dl) / dh
    t2h, t2l = _two_prod_f32(th, th)
    t3h, t3l = _two_prod_f32(t2h, th)
    t3l = t3l + t2l * th + 3.0 * t2h * tlo
    qh, ql = _two_prod_f32(t3h, 0.6666666865348816)
    ql = ql + t3h * -1.9868215517249155e-08 + t3l * 0.6666666865348816
    # 2t^5/5 + 2t^7/7 + ... (|t^5| <= 6e-5, so fp32 is enough for the tail).
    t2 = t2h
    poly = 0.1538461538 + t2 * 0.1333333333
    poly = 0.1818181818 + t2 * poly
    poly = 0.2222222222 + t2 * poly
    poly = 0.2857142857 + t2 * poly
    poly = 0.4 + t2 * poly
    rest = th * t2 * t2 * poly
    sh, sl = _two_sum_f32(2.0 * th, qh)
    sl = sl + 2.0 * tlo + ql + rest
    lnh = sh + sl
    lnl = sl - (lnh - sh)
    l2h, l2l = _two_prod_f32(lnh, 1.4426950216293335)
    l2l = l2l + lnh * 1.925963033500011e-08 + lnl * 1.4426950216293335
    rh, rl = _two_sum_f32(e.to(tl.float32), l2h)
    rl = rl + l2l
    hi = rh + rl
    return hi, rl - (hi - rh)


@triton.jit
def _pow2i_f32(k):
    # 2**k for an integer k in [-126, 127], exact.
    return ((k + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _accurate_powf(x, y):
    ax = tl.abs(x)
    y_int = y == tl.floor(y)
    yh2 = y * 0.5
    y_odd = y_int & (tl.floor(yh2) != yh2)
    normal = (
        (ax > 0.0)
        & (ax < float("inf"))
        & (tl.abs(y) < float("inf"))
        & (y != 0.0)
        & (x != 1.0)
        & ((x > 0.0) | y_int)
    )
    lh, ll = _log2_f32(tl.where(normal, ax, 1.0))
    ph, pl = _two_prod_f32(y, lh)
    pl = pl + y * ll
    over = ph > 129.0
    under = ph < -151.0
    ph = tl.minimum(tl.maximum(ph, -151.0), 129.0)
    pl = tl.where(over | under, 0.0, pl)
    n = tl.math.floor(ph + 0.5)
    r = tl.math.exp2((ph - n) + pl)
    ni = n.to(tl.int32)
    # Split the integer exponent so 2**n never overflows in one multiply.
    k1 = ni >> 1
    k2 = ni - k1
    r = r * _pow2i_f32(tl.minimum(tl.maximum(k1, -126), 127))
    r = r * _pow2i_f32(tl.minimum(tl.maximum(k2, -126), 127))
    r = tl.where(over, float("inf"), tl.where(under, 0.0, r))
    r = tl.where((x < 0.0) & y_odd, -r, r)
    return tl.where(normal, r, _pow_special_f32(x, y, ax, y_int, y_odd))


@pointwise_dynamic(
    promotion_methods=[(0, 1, "BOOL_TO_LONG")], config=_POW_CODEGEN_CONFIG
)
@triton.jit
def pow_func(x, exponent):
    # Both operands are promoted to fp32 before calling the accurate pow. CANN
    # only dispatches symmetric dtype pairs such as (fp32, fp32), so casting
    # only the base while leaving a fp16/bf16 exponent untouched makes
    # compilation fail with a KeyError. See issue #2842.
    return _accurate_powf(x.to(tl.float32), exponent.to(tl.float32))


def _pow_with_layout(kernel, base, exponent):
    # Pointwise outputs follow the first operand with the full broadcast shape.
    # NPU empty_like drops transposed strides, whereas the graph meta kernel
    # keeps them. Supply the intended output directly to the Triton kernel.
    tensors = [arg for arg in (base, exponent) if isinstance(arg, torch.Tensor)]
    if all(t.is_contiguous() for t in tensors):
        return kernel(base, exponent)
    shape = broadcast_shapes([t.shape for t in tensors])
    like = next((t for t in tensors if t.shape == shape), None)
    if like is None or like.is_contiguous():
        return kernel(base, exponent)
    _, dtype = type_promotion(
        base, exponent, type_promotion=kernel.fx.output_type(0)[-1]
    )
    # Build the prototype on meta from sizes and strides. Passing an NPU
    # input to empty_like would still dispatch the allocation through NPU.
    prototype = torch.empty_strided(
        like.shape, like.stride(), device="meta", dtype=like.dtype
    )
    layout = torch.empty_like(prototype, dtype=dtype)
    out = torch.empty_strided(shape, layout.stride(), device=like.device, dtype=dtype)
    return kernel(base, exponent, out0=out)


def pow_tensor_tensor(A, exponent):
    logger.debug("GEMS_ASCEND POW_TENSOR_TENSOR")
    return _pow_with_layout(pow_func, A, exponent)


def pow_tensor_tensor_(A, exponent):
    logger.debug("GEMS_ASCEND POW_TENSOR_TENSOR_")
    out = pow_func(A, exponent)
    A.copy_(out)
    return A


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "BOOL_TO_LONG")],
    config=_POW_CODEGEN_CONFIG,
)
@triton.jit
def pow_func_tensor_scalar(x, exponent):
    # See comment in pow_func(): the exponent must be promoted to fp32 too.
    return _accurate_powf(x.to(tl.float32), exponent.to(tl.float32))


def pow_tensor_scalar(A, exponent):
    logger.debug("GEMS_ASCEND POW_TENSOR_SCALAR")
    return _pow_with_layout(pow_func_tensor_scalar, A, exponent)


def pow_tensor_scalar_(A, exponent):
    logger.debug("GEMS_ASCEND POW_TENSOR_SCALAR_")
    out = pow_func_tensor_scalar(A, exponent)
    A.copy_(out)
    return A


@pointwise_dynamic(
    is_tensor=[False, True],
    promotion_methods=[(0, 1, "BOOL_TO_LONG")],
    config=_POW_CODEGEN_CONFIG,
)
@triton.jit
def pow_func_scalar_tensor(x, exponent):
    # See comment in pow_func(): the exponent must be promoted to fp32 too.
    return _accurate_powf(x.to(tl.float32), exponent.to(tl.float32))


def pow_scalar(A, exponent):
    logger.debug("GEMS_ASCEND POW_SCALAR")
    return _pow_with_layout(pow_func_scalar_tensor, A, exponent)
