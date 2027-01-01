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
import math
import operator

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _reduce(hi, lo, dh, dl):
    # A 53-bit significand split into 24 high and 29 low bits. One extra
    # bit in each limb lets us double the remainder without overflow.
    take = (hi > dh) | ((hi == dh) & (lo >= dl))
    borrow = (lo < dl).to(tl.int32)
    hi = tl.where(take, hi - dh - borrow, hi)
    lo = tl.where(take, (lo - dl) & 0x1FFFFFFF, lo)
    return hi, lo


@triton.jit
def _normalize(hi, lo, ey):
    # Scale towards the implicit leading bit. Split shifts at 16 to keep
    # each intermediate within a single vector lane.
    exp = tl.full(hi.shape, ey, tl.int32)
    for i in tl.static_range(7):
        step = tl.constexpr(16 if i < 3 else 1 << (6 - i))
        move = (hi < (1 << (24 - step))) & (exp > step)
        hi = tl.where(move, (hi << step) | (lo >> (29 - step)), hi)
        lo = tl.where(move, (lo << step) & 0x1FFFFFFF, lo)
        exp = tl.where(move, exp - step, exp)
    exp = tl.where(hi < 8388608, 1, exp)
    return hi, lo, exp


@triton.jit
def _pack_float(hi, lo, ey):
    # For a subnormal divisor, discard additional bits, retaining a sticky
    # bit for ties. Never do floating arithmetic on a subnormal.
    shift = tl.minimum(tl.maximum(1 - ey, 0), 25)
    sticky = ((lo & ((1 << shift) - 1)) != 0).to(tl.int32)
    lo = ((lo >> shift) | (hi << (29 - shift)) | sticky) & 0x1FFFFFFF
    hi, lo, exp = _normalize(hi >> shift, lo, ey)
    up = (lo > 0x10000000) | ((lo == 0x10000000) & ((hi & 1) != 0))
    return ((exp - 1) << 23) + hi + up.to(tl.int32)


@triton.jit
def _long_division(hi, lo, ex, dh, dl, ey, special: tl.constexpr):
    gap = tl.maximum(ex, 1) - ey
    top = tl.max(tl.where(ex == special, 0, gap), 0)
    for j in range(0, top):
        reduced_hi, reduced_lo = _reduce(hi, lo, dh, dl)
        hi = tl.where(gap > j, reduced_hi * 2 + (reduced_lo >> 28), hi)
        lo = tl.where(gap > j, (reduced_lo * 2) & 0x1FFFFFFF, lo)
    hi, lo = _reduce(hi, lo, dh, dl)
    return hi, lo, gap


@triton.jit
def _double_rem(high, low, dh, dl, ey):
    # Extract the two words directly to avoid vector int64 shifts.
    ex = (high >> 20) & 2047
    hi = ((high & 0xFFFFF) << 3) | ((low >> 29) & 7)
    hi |= tl.where(ex == 0, 0, 8388608)
    lo = low & 0x1FFFFFFF
    hi, lo, gap = _long_division(hi, lo, ex, dh, dl, ey, 2047)
    # Subnormal remainders are exact multiples of the least positive Double.
    shift = tl.maximum(1 - ey, 0)
    lo = tl.where(shift >= 29, hi, lo)
    hi = tl.where(shift >= 29, 0, hi)
    shift = tl.where(shift >= 29, shift - 29, shift)
    lo = ((lo >> shift) | (hi << (29 - shift))) & 0x1FFFFFFF
    hi, lo, exp = _normalize(hi >> shift, lo, tl.maximum(ey, 1))
    rh = ((exp - 1) << 20) + (hi >> 3)
    rh |= high & (-2147483648)
    rl = (hi << 29) | lo
    invalid = (ex == 2047) | (ey == 2049)
    rh = tl.where(invalid, 0x7FF80000, tl.where(gap < 0, high, rh))
    rl = tl.where(invalid, 0, tl.where(gap < 0, low, rl))
    return rh, rl


@triton.jit
def _float_rem(u, d, inv, dh, dl, ey, POW2: tl.constexpr):
    bits = u.to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    if POW2:
        # Scaling is exact. For a finite input whose quotient overflows,
        # the input spacing already exceeds the divisor, so the result is zero.
        a = tl.abs(u)
        rem = a - tl.minimum(a, tl.floor(a * inv) * d)
        value = tl.where(mag < 8388608, mag, rem.to(tl.int32, bitcast=True))
    else:
        # Ascend ATen promotes the Python scalar and dividend to Double.
        # Rounding the divisor to fp32 first can change the integer quotient.
        ex = mag >> 23
        hi = (mag & 0x7FFFFF) | tl.where(ex == 0, 0, 8388608)
        lo = tl.full(u.shape, 0, tl.int32)
        hi, lo, gap = _long_division(hi, lo, ex, dh, dl, ey, 255)
        value = _pack_float(hi, lo, ey)
        value = tl.where(gap < 0, mag, value)
        value = tl.where((ex == 255) | (ey == 257), 0x7FC00000, value)
    return (value | (bits & (-2147483648))).to(tl.float32, bitcast=True)


@triton.jit
def _remainder(x, d, inv, dh, dl, ey, POW2: tl.constexpr):
    if tl.constexpr(x.dtype.is_floating()):
        r = _float_rem(x.to(tl.float32), d, inv, dh, dl, ey, POW2)
    elif tl.constexpr(x.dtype == tl.int64 or x.dtype == tl.int32):
        r = x % d
    else:
        # The upward bias covers fp32 reciprocal/product rounding.
        # Even at |x|=32768 total quotient error stays below 1/d,
        # the smallest possible distance to the next integer.
        u = x.to(tl.float32)
        a = tl.abs(u)
        rem = a - tl.floor(a * inv) * d
        r = tl.where(u < 0, -rem, rem)
    return r.to(x.dtype)


@triton.jit(do_not_specialize=["n", "shape", "strides", "d", "inv", "dh", "dl", "ey"])
def _fmod_kernel(
    X,
    Y,
    n,
    shape,
    strides,
    d,
    inv,
    dh,
    dl,
    ey,
    POW2: tl.constexpr,
    DOUBLE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    tiles = (n - 1) // BLOCK + 1
    nit = (tiles - pid - 1) // step + 1
    if tl.constexpr(len(shape) == 0):
        et = X.dtype.element_ty
        if DOUBLE:
            ub = tle.dsa.alloc([BLOCK, 2], dtype=et, mem_addr_space=tle.dsa.ascend.UB)
        else:
            ub = tle.dsa.alloc([BLOCK], dtype=et, mem_addr_space=tle.dsa.ascend.UB)
        for j in tle.dsa.pipeline(0, nit, 1, num_stages=2):
            tile = pid + j * step
            if tl.constexpr(n.dtype == tl.int64):
                tile = tile.to(tl.int64)
            start = tile * BLOCK
            count = tl.minimum(n - start, BLOCK).to(tl.int32)
            if DOUBLE:
                rows = start.to(tl.int64) + tl.arange(0, BLOCK)
                off = 2 * rows[:, None] + tl.arange(0, 2)[None, :]
                tle.dsa.copy(X + off, ub, [count, 2])
                low, high = tl.split(tle.dsa.to_tensor(ub, writable=True))
                rh, rl = _double_rem(high, low, dh, dl, ey)
                result = tle.dsa.to_buffer(tl.join(rl, rh), bind_buffer=ub)
                tle.dsa.copy(result, Y + off, [count, 2])
            else:
                off = start + tl.arange(0, BLOCK)
                tle.dsa.copy(X + off, ub, [count])
                x = tle.dsa.to_tensor(ub, writable=True)
                r = _remainder(x, d, inv, dh, dl, ey, POW2)
                result = tle.dsa.to_buffer(r, bind_buffer=ub)
                tle.dsa.copy(result, Y + off, [count])
    else:
        # Arbitrary strided views require indexed gather/scatter instead of DMA.
        for j in tle.dsa.pipeline(0, nit, 1, num_stages=2):
            tile = pid + j * step
            if tl.constexpr(n.dtype == tl.int32):
                index = tile * BLOCK + tl.arange(0, BLOCK)
            else:
                index = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            mask = index < n
            off = tl.full((BLOCK,), 0, tl.int64)
            for axis in tl.static_range(len(shape) - 1, -1, -1):
                size = (shape[axis] - 3) >> 1
                stride = (strides[axis] - 3) >> 1
                off += (index % size).to(tl.int64) * stride
                index = index // size
            if DOUBLE:
                word = off.to(tl.int64) * 2
                low = tl.load(X + word, mask, other=0)
                high = tl.load(X + word + 1, mask, other=0)
                rh, rl = _double_rem(high, low, dh, dl, ey)
                tl.store(Y + word, rl, mask)
                tl.store(Y + word + 1, rh, mask)
            else:
                x = tl.load(X + off, mask, other=0)
                r = _remainder(x, d, inv, dh, dl, ey, POW2)
                tl.store(Y + off, r, mask)


def fmod_scalar_(A, B):
    """Store the truncating remainder by scalar B in A and return A."""
    logger.debug("GEMS_ASCEND FMOD_SCALAR_")
    # ATen bumps the version through ADInplaceOrView on dispatcher calls.
    direct = not torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.ADInplaceOrView
    )
    if direct and torch.is_grad_enabled() and A.requires_grad:
        if A.is_leaf or (
            A._base is not None and A._base.is_leaf and A._base.requires_grad
        ):
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
    n = A.numel()
    if n and any(s == 0 and k > 1 for s, k in zip(A.stride(), A.shape)):
        raise RuntimeError(
            "more than one element of the written-to tensor refers to a single memory location"
        )
    # ey is the biased exponent. Two out-of-range exponents encode
    # divisors above the input range and invalid divisors respectively.
    dh = dl = ey = 0
    inv = 0.0
    pow2 = False
    double = A.dtype == torch.float64
    if A.is_floating_point():
        # In-place scalar overloads retain the input storage dtype when
        # wrapping a Python divisor. Round narrow floating scalars before
        # widening into the binary decomposition below.
        if A.dtype in (torch.float16, torch.bfloat16):
            B = torch.tensor(B, dtype=A.dtype).item()
        d = abs(float(B))
        if not d or math.isnan(d):
            ey = 2049 if double else 257
            d = 1.0
        elif math.isinf(d) or (not double and d > torch.finfo(torch.float32).max):
            ey = 2048 if double else 256
            d = 1.0
        else:
            fraction, exponent = math.frexp(d)
            ey = exponent + (1022 if double else 126)
            # The smallest nonzero residual at |x| >= d is one ulp
            # of d. Keep both that spacing and the reciprocal normal.
            pow2 = not double and fraction == 0.5 and 24 <= ey <= 253
            if pow2:
                inv = 1.0 / d
            else:
                dh, dl = divmod(int(fraction * (1 << 53)), 1 << 29)
                d = 1.0
    else:
        if A.dtype == torch.bool or A.is_complex() or isinstance(B, (float, complex)):
            raise RuntimeError("invalid type for integral in-place fmod")
        width = A.element_size() * 8
        d = operator.index(B) % (1 << width)
        if A.dtype != torch.uint8 and d >= 1 << (width - 1):
            d -= 1 << width
        if not d and n:
            raise RuntimeError("ZeroDivisionError")
        if width <= 16 and d:
            d = float(abs(d))
            inv = (1.0 + 2.0**-22) / d
        elif d == -1:
            d = 1
    if n:
        shape, strides = (), ()
        if not A.is_contiguous():
            # Triton 3.5 specializes tuple elements on 1 and divisibility
            # by 16 despite do_not_specialize. Use odd values above 1.
            shape = tuple(2 * size + 3 for size in A.shape)
            strides = tuple(2 * stride + 3 for stride in A.stride())
        with torch_device_fn.device(A.device):
            cores = triton.runtime.driver.active.utils.get_device_properties(
                A.device.index
            )["num_vectorcore"]
            block = 4096 if pow2 or not A.is_floating_point() else 1024
            if shape or n <= 256 * cores:
                block = 256
            elif n <= 1024 * cores:
                block = 1024
            grid = (min(cores, triton.cdiv(n, block)),)
            storage = A
            if double:
                span = 1 + sum((k - 1) * s for k, s in zip(A.shape, A.stride()))
                storage = A.as_strided((span,), (1,)).view(torch.int32)
            _fmod_kernel[grid](
                storage,
                storage,
                n,
                shape,
                strides,
                d,
                inv,
                dh,
                dl,
                ey,
                pow2,
                double,
                block,
            )
    if direct:
        torch.autograd.graph.increment_version(A)
    return A
