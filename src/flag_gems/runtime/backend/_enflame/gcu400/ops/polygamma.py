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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic, tl_extra_shim

_pow = tl_extra_shim.pow
logger = logging.getLogger(__name__)

if hasattr(tl_extra_shim, "fast_dividef"):
    _fast_dividef = tl_extra_shim.fast_dividef
else:

    @triton.jit
    def _fast_dividef(a, b):
        return a / b


# Small-N fast path: below this, use a fixed config to avoid autotune cost.
_SMALL_N_THRESHOLD = 65536
_SMALL_BLOCK = 512
# GCU launcher rejects grid.x above the hardware limit; larger tensors are
# handled by a fixed grid with an in-kernel grid-stride loop.
_MAX_GRID_X = 65535


# ---------------------------------------------------------------------------
# Shared math (jit helpers). PI is defined inside each helper: Triton forbids
# reading module-level globals from @jit'ed code.
# ---------------------------------------------------------------------------


@triton.jit
def _digamma_body(x_f32):
    pi = 3.1415926535897932384626433832795028841971
    reflect_mask = x_f32 < 0.5
    xr = tl.where(reflect_mask, 1.0 - x_f32, x_f32)
    s = tl.zeros_like(x_f32)
    y = xr
    for _ in range(8):
        m = y < 8.0
        s = s - tl.where(m, 1.0 / y, 0.0)
        y = tl.where(m, y + 1.0, y)
    r = 1.0 / y
    t2 = r * r
    t4 = t2 * t2
    t6 = t4 * t2
    t8 = t4 * t4
    series = (
        (-0.5 * r)
        + (-1.0 / 12.0) * t2
        + (1.0 / 120.0) * t4
        + (-1.0 / 252.0) * t6
        + (1.0 / 240.0) * t8
    )
    psi_y = tl.log(y) + s + series
    cot_term = tl.cos(pi * x_f32) / tl.sin(pi * x_f32)
    return tl.where(reflect_mask, psi_y - pi * cot_term, psi_y)


@triton.jit
def _trigamma_body(x_f32):
    pi = 3.1415926535897932384626433832795028841971
    reflect_mask = x_f32 < 0.5
    # F.pad convention: pad is given in (left, right) pairs starting from the innermost dimension
    # Keep eager sin for the reflection term: the tile-level tl.max branch skipping sin measured
    # a net regression for all dtypes on GCU400 (randn domain fp16/bf16 @1024 +23%/@2048 +27.6%, fp32 @1024
    # +10.8%; in x>=1 domain the else arm truly skips sin and still +5~15% - the tl.max reduction + branch
    # costs more than the saved sin, which is only 16-25%). Polynomial / sinpi replacements are also impossible:
    # the wide-domain near-integer-lane 1/sin^2 amplification requires bit-for-bit agreement with reference torch.sin
    # (2026-11-11 probe; a branch at fp32@2048 occasionally got -10.8% from scheduling luck, mechanism unknown, not
    # kept).
    sin_pi_x = tl.sin(pi * x_f32)
    result = tl.where(reflect_mask, -_fast_dividef(pi * pi, sin_pi_x * sin_pi_x), 0.0)
    y = tl.where(reflect_mask, 1.0 - x_f32, x_f32)
    for _ in range(6):
        result += _fast_dividef(1.0, y * y)
        y += 1.0
    iyy = _fast_dividef(1.0, y * y)
    result += _fast_dividef(
        1.0
        + _fast_dividef(1.0, 2.0 * y)
        + iyy * (1.0 / 6.0 - iyy * (1.0 / 30.0 - iyy * (1.0 / 42.0))),
        y,
    )
    sign = tl.where(reflect_mask, -1.0, 1.0)
    return sign * result


# ---------------------------------------------------------------------------
# Raw kernels: autotuned main path + fixed small-N path.
# configs are inlined in the decorator (not a module-level name): a bare name
# there NameErrors inside pointwise_dynamic's generated modules, which copy
# local @triton.jit sources without module-level assignments.
# ---------------------------------------------------------------------------


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK": 512}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK": 1024}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK": 1024}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK": 2048}, num_warps=8, num_stages=2),
    ],
    key=["n_elements"],
)
@triton.jit
def digamma_kernel(x_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for block in tl.range(pid, tl.cdiv(n_elements, BLOCK), num_programs):
        offs = block * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
        tl.store(o_ptr + offs, _digamma_body(x), mask=mask)


@triton.jit
def digamma_kernel_small(x_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for block in tl.range(pid, tl.cdiv(n_elements, BLOCK), num_programs):
        offs = block * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
        tl.store(o_ptr + offs, _digamma_body(x), mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK": 512}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK": 1024}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK": 1024}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK": 2048}, num_warps=8, num_stages=2),
    ],
    key=["n_elements"],
)
@triton.jit
def trigamma_kernel(x_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for block in tl.range(pid, tl.cdiv(n_elements, BLOCK), num_programs):
        offs = block * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
        tl.store(o_ptr + offs, _trigamma_body(x), mask=mask)


@triton.jit
def trigamma_kernel_small(x_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for block in tl.range(pid, tl.cdiv(n_elements, BLOCK), num_programs):
        offs = block * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
        tl.store(o_ptr + offs, _trigamma_body(x), mask=mask)


def _launch_raw(k_fixed, k_auto, A, out):
    ne = A.numel()
    if ne == 0:
        return out
    # In-place (out aliases A) MUST NOT use the autotuned kernel: autotune
    # benchmarks each config by re-running the kernel many times on the same
    # buffer, so an in-place kernel would apply the transform repeatedly and
    # corrupt the data. Route aliased writes (and small N) through the
    # fixed-config kernel, which runs exactly once.
    inplace = out.data_ptr() == A.data_ptr()
    with torch_device_fn.device(A.device):
        if inplace or ne <= _SMALL_N_THRESHOLD:
            # In-place can't autotune (autotune re-runs on the aliased buffer
            # and corrupts it), so pin the big-N block to the measured
            # cross-dtype winner: 2048 beats 1024 by 30-41% on both trigamma
            # and digamma at >=1M elements, matching the autotuned pick.
            # Grid stays legal up to 65535 * 2048 elements.
            block = _SMALL_BLOCK if ne <= _SMALL_N_THRESHOLD else 2048
            grid = (triton.cdiv(ne, block),)
            k_fixed[grid](A, out, ne, BLOCK=block, num_warps=8)
        else:
            grid = lambda meta: (triton.cdiv(ne, meta["BLOCK"]),)
            k_auto[grid](A, out, ne)
    return out


def _raw_ok(A, out):
    # flat-index raw kernels require contiguous float tensors; integer inputs,
    # non-contiguous views, and mismatched-dtype out= fall back to the
    # pointwise_dynamic path (which handles promotion/strides generically).
    if not A.is_contiguous() or not A.is_floating_point():
        return False
    if out is not None and (not out.is_contiguous() or out.dtype != A.dtype):
        return False
    return True


# ---------------------------------------------------------------------------
# pointwise_dynamic fallbacks (unchanged) + zeta path (n >= 2, unchanged).
# ---------------------------------------------------------------------------


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def digamma_func(x):
    return _digamma_body(x.to(tl.float32))


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def trigamma_func(x):
    return _trigamma_body(x.to(tl.float32))


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, "INT_TO_FLOAT")]
)
@triton.jit
def polygamma_zeta_func(x, s, scale):
    # polygamma(n, x) = (-1)^(n+1) * n! * zeta(n + 1, x) for n >= 2, with
    # s = n + 1 and scale = (-1)^(n+1) * n!. Cephes Euler-Maclaurin Hurwitz
    # zeta in float32, the same algorithm PyTorch's CPU/CUDA kernels use.
    # The n! factor is precomputed on the host and passed as a scalar: the GCU400 backend marks lgamma's
    # tt.extern_elementwise as illegal, so it cannot be called inside the kernel.
    q = x.to(tl.float32)
    s = s.to(tl.float32)
    total = _pow(q, -s)
    a = q
    for _ in range(9):
        a += 1.0
        total += _pow(a, -s)
    for _ in range(7):
        cont = a <= 9.0
        a = tl.where(cont, a + 1.0, a)
        total = tl.where(cont, total + _pow(a, -s), total)
    w = a
    w2 = w * w
    b = _pow(w, -s)
    total += b * w / (s - 1.0) - 0.5 * b
    ap = s
    b = b / w
    total += tl.where(b > 0.0, ap * b / 12.0, 0.0)
    ap = ap * (s + 1.0) * (s + 2.0)
    b = b / w2
    total += tl.where(b > 0.0, ap * b / -720.0, 0.0)
    ap = ap * (s + 3.0) * (s + 4.0)
    b = b / w2
    total += tl.where(b > 0.0, ap * b / 30240.0, 0.0)
    ap = ap * (s + 5.0) * (s + 6.0)
    b = b / w2
    total += tl.where(b > 0.0, ap * b / -1209600.0, 0.0)
    ap = ap * (s + 7.0) * (s + 8.0)
    b = b / w2
    total += tl.where(b > 0.0, ap * b / 47900160.0, 0.0)
    ap = ap * (s + 9.0) * (s + 10.0)
    b = b / w2
    total += tl.where(b > 0.0, ap * b / -1.8924375803183791606e9, 0.0)
    ap = ap * (s + 11.0) * (s + 12.0)
    b = b / w2
    total += tl.where(b > 0.0, ap * b / 7.47242496e10, 0.0)
    ap = ap * (s + 13.0) * (s + 14.0)
    b = b / w2
    total += tl.where(b > 0.0, ap * b / -2.950130727918164224e12, 0.0)
    ap = ap * (s + 15.0) * (s + 16.0)
    b = b / w2
    total += tl.where(b > 0.0, ap * b / 1.1646782814350067249e14, 0.0)
    ap = ap * (s + 17.0) * (s + 18.0)
    b = b / w2
    total += tl.where(b > 0.0, ap * b / -4.5979787224074726105e15, 0.0)
    ap = ap * (s + 19.0) * (s + 20.0)
    b = b / w2
    total += tl.where(b > 0.0, ap * b / 1.8152105401943546773e17, 0.0)
    ap = ap * (s + 21.0) * (s + 22.0)
    b = b / w2
    total += tl.where(b > 0.0, ap * b / -7.1661652561756670113e18, 0.0)
    return scale * total


def _polygamma_zeta_args(n):
    # s = n + 1; scale = (-1)^(n+1) * n! = +/-exp(lgamma(n+1)).
    # Precompute constants in double precision on the host, avoiding GCU400's illegal
    # lgamma extern_elementwise and keeping only Triton main compute inside the kernel.
    order = float(n + 1)
    magnitude = math.exp(math.lgamma(order))
    return order, (magnitude if n % 2 == 1 else -magnitude)


# ---------------------------------------------------------------------------
# Autograd backward: polygamma(n, x) differentiates to polygamma(n + 1, x).
# ---------------------------------------------------------------------------

_CODE = {}


@triton.jit
def linear_offset(index, shape: tl.constexpr, strides: tl.constexpr):
    remaining = index.to(tl.int64)
    result = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coordinate = remaining % shape[axis]
        result = result + coordinate * strides[axis]
        remaining = remaining // shape[axis]
    return result


@triton.jit
def _polygamma_value(g, x, order: tl.constexpr, scale: tl.constexpr):
    # Repeated reciprocal powers accumulate order-dependent float32 error; use
    # float64 for double inputs and large orders, then round to the input dtype.
    dtype: tl.constexpr = (
        tl.float64 if x.dtype == tl.float64 or order > 16 else tl.float32
    )
    q = x.to(dtype)
    s = order
    total = tl.full(x.shape, 0, dtype)
    for i in range(16):
        inverse = 1.0 / (q + i)
        power = inverse
        for j in range(order - 1):
            power *= inverse
        total += power
    w = q + 16.0
    inverse = 1.0 / w
    b = inverse
    for j in range(order - 1):
        b *= inverse
    total += b * w / (s - 1.0) + 0.5 * b
    a = s
    b = b / w
    total += a * b / 12.0
    a = a * (s + 1.0) * (s + 2.0)
    b = b / (w * w)
    total -= a * b / 720.0
    a = a * (s + 3.0) * (s + 4.0)
    b = b / (w * w)
    total += a * b / 30240.0
    a = a * (s + 5.0) * (s + 6.0)
    b = b / (w * w)
    total -= a * b / 1209600.0
    derivative = (scale * total).to(x.dtype)
    return (g.to(dtype) * derivative.to(dtype)).to(x.dtype)


@triton.jit
def _polygamma_kernel(
    G,
    X,
    O,
    N: tl.constexpr,
    SH: tl.constexpr,
    XS: tl.constexpr,
    GS: tl.constexpr,
    XC: tl.constexpr,
    GC: tl.constexpr,
    ORDER: tl.constexpr,
    SCALE: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for block in tl.range(pid, (N + B - 1) // B, num_programs):
        i = block * B + tl.arange(0, B)
        xo = i if XC else linear_offset(i, SH, XS)
        go = i if GC else linear_offset(i, SH, GS)
        x = tl.load(X + xo, i < N, other=1)
        g = tl.load(G + go, i < N, other=0)
        value = _polygamma_value(g, x, ORDER, SCALE)
        tl.store(O + i, value, i < N)


def _make_strided_polygamma_plan(x, n):
    shape, dtype, device, count = (tuple(x.shape), x.dtype, x.device, x.numel())
    scale = (-1.0 if n % 2 else 1.0) * math.factorial(n + 1)
    grid = min((count + 255) // 256, _MAX_GRID_X)

    def backward(grad, saved):
        out = torch.empty(shape, dtype=dtype, device=device)
        if count:
            xc, gc = (saved.is_contiguous(), grad.is_contiguous())
            xs = () if xc else tuple(saved.stride())
            gs = () if gc else tuple(grad.stride())
            constants = (count, shape, xs, gs, xc, gc, n + 2, scale, 256)
            key = (
                device,
                dtype,
                grad.dtype,
                constants,
                saved.data_ptr() & 15,
                grad.data_ptr() & 15,
            )
            with torch_device_fn.device(device):
                launch = _CODE.get(key)
                if launch is None:
                    compiled = _polygamma_kernel[grid,](
                        grad, saved, out, *constants, enable_fp_fusion=False
                    )
                    _CODE[key] = compiled[grid, 1, 1]
                else:
                    launch(grad, saved, out, *constants)
        return out

    return backward


def make_polygamma_plan(x, n):
    shape, dtype, device, count = tuple(x.shape), x.dtype, x.device, x.numel()
    scale = (-1.0 if n % 2 else 1.0) * math.factorial(n + 1)
    grid = (min((count + 255) // 256, _MAX_GRID_X), 1, 1)
    constants = (count, shape, (), (), True, True, n + 2, scale, 256)
    common_key = (device, dtype, dtype, constants, 0, 0)
    common = _CODE.get(common_key)
    strided = _make_strided_polygamma_plan(x, n)

    def backward(grad, saved):
        nonlocal common
        if not saved.is_contiguous() or not grad.is_contiguous() or grad.dtype != dtype:
            return strided(grad, saved)
        if count and torch_device_fn.current_device() != device.index:
            with torch_device_fn.device(device):
                return backward(grad, saved)
        out = torch.empty_like(saved, memory_format=torch.contiguous_format)
        if count:
            sa, ga = saved.data_ptr() & 15, grad.data_ptr() & 15
            aligned = sa == 0 and ga == 0
            launch = (
                common
                if aligned
                else _CODE.get((device, dtype, dtype, constants, sa, ga))
            )
            args = (grad, saved, out, *constants)
            if launch is None:
                compiled = _polygamma_kernel[grid](*args, enable_fp_fusion=False)
                launch = compiled[grid]
                _CODE[(device, dtype, dtype, constants, sa, ga)] = launch
            else:
                launch(*args)
            if aligned:
                common = launch
        return out

    # Plans retain metadata and executables only; each call consumes the current
    # saved tensors and gradient, allocates a fresh result and uses the current
    # stream.
    return backward


class _PolygammaFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, n, value, inplace):
        if n < 0:
            raise RuntimeError("polygamma(n, x) does not support negative n.")
        ctx.poly_plan = make_polygamma_plan(value, n)
        ctx.save_for_backward(value)
        return _polygamma_raw(n, value)

    @staticmethod
    def backward(ctx, grad):
        (value,) = ctx.saved_tensors
        return (None, ctx.poly_plan(grad, value), None)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def polygamma(n, A):
    logger.debug("GEMS_ENFLAME_GCU400 POLYGAMMA")
    if torch.is_grad_enabled() and A.requires_grad:
        return _PolygammaFunction.apply(n, A, False)
    return _polygamma_raw(n, A)


def _polygamma_raw(n, A):
    logger.debug("GEMS_ENFLAME_GCU400 POLYGAMMA")
    if n < 0:
        raise RuntimeError("polygamma(n, x) does not support negative n.")
    if n == 0:
        if _raw_ok(A, None):
            return _launch_raw(
                digamma_kernel_small, digamma_kernel, A, torch.empty_like(A)
            )
        return digamma_func(A)
    if n == 1:
        if _raw_ok(A, None):
            return _launch_raw(
                trigamma_kernel_small, trigamma_kernel, A, torch.empty_like(A)
            )
        return trigamma_func(A)
    s, sign = _polygamma_zeta_args(n)
    return polygamma_zeta_func(A, s, sign)


def polygamma_(A, n):
    logger.debug("GEMS_ENFLAME_GCU400 POLYGAMMA_")
    if n < 0:
        raise RuntimeError("polygamma(n, x) does not support negative n.")
    if n == 0:
        if _raw_ok(A, A):
            return _launch_raw(digamma_kernel_small, digamma_kernel, A, A)
        digamma_func(A, out0=A)
    elif n == 1:
        if _raw_ok(A, A):
            return _launch_raw(trigamma_kernel_small, trigamma_kernel, A, A)
        trigamma_func(A, out0=A)
    else:
        s, sign = _polygamma_zeta_args(n)
        polygamma_zeta_func(A, s, sign, out0=A)
    return A


def polygamma_out(n, A, out):
    logger.debug("GEMS_ENFLAME_GCU400 POLYGAMMA_OUT")
    if n < 0:
        raise RuntimeError("polygamma(n, x) does not support negative n.")
    if n == 0:
        if _raw_ok(A, out):
            return _launch_raw(digamma_kernel_small, digamma_kernel, A, out)
        digamma_func(A, out0=out)
    elif n == 1:
        if _raw_ok(A, out):
            return _launch_raw(trigamma_kernel_small, trigamma_kernel, A, out)
        trigamma_func(A, out0=out)
    else:
        s, sign = _polygamma_zeta_args(n)
        polygamma_zeta_func(A, s, sign, out0=out)
    return out
