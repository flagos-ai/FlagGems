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

"""Kunlunxin backward for ``logaddexp2``.

ATen derives the two input gradients of ``logaddexp2`` as

    d/dx log2(2**x + 2**y) = 1 / (1 + 2**(y - x))
    d/dy log2(2**x + 2**y) = 1 / (1 + 2**(x - y))

i.e. ``grad / (1 + pow(2, other - self))`` for each side. Both are produced by
one fused kernel here, so a backward call is a single launch instead of one
elementwise kernel per aten op of the generated rule.

XPU notes (P800 / flagtree 3.6, same findings as the forward module):

* ``tl.exp2`` lowers to the natural exponential on this backend, so base-2 is
  composed as ``2**d = exp(d * ln2)`` with ``tl.exp``.
* The generic ``logaddexp2_backward`` reduces a broadcasted gradient with
  ``sum_to_size`` -> ``sum_dim``; the non-inner reduction kernel lowers
  ``tl.sum(2D, axis=0)``, which this compiler rejects ("axis must not be 0 for
  2D+ shapes") and which also produced wrong values.  The broadcast path below
  never uses ``tl.sum``: it materialises the output-shaped gradient with the
  same strided index mapping as the forward, then reduces one dimension at a
  time with a flat (outer, m, inner) loop that accumulates in fp32.
* NaN needs no explicit guard here: delta is NaN for NaN inputs and for equal
  infinities, and the exp/quotient chain propagates it (verified on device). A
  bitcast integer compare would cost ~1 ms per 16M elements.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_MAXD = 8
_SUPPORTED = (torch.float16, torch.bfloat16, torch.float32)

_BWD_SMALL = 1024
_BWD_SMALL_WARPS = 4
_BWD_BIG_16 = 16384
_BWD_BIG_32 = 32768
_BWD_WARPS = 8
_BWD_BIG_MIN = 65536

_SUM_BLOCK = 1024
_INT32_MAX = 2**31 - 1


@triton.jit
def _rne_bf16(f):
    """Round an fp32 vector to bfloat16 precision, round-to-nearest-even.

    The backend's bfloat16 cast is folded away inside fused kernels here
    (measured: the cast/round-trip left the values bit-identical to unrounded
    fp32), so do the 16-bit RNE step with integer arithmetic instead.
    """
    i = f.to(tl.int32, bitcast=True)
    i = i + 32767 + ((i >> 16) & 1)
    return (i & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _lad2_bwd_pair(g, x, y, BF: tl.constexpr, H: tl.constexpr, EXACT: tl.constexpr):
    """Both gradients of ``logaddexp2``.

    ``g / (1 + 2**(y - x))`` and ``g / (1 + 2**(x - y))``. The native autograd
    rule is a chain of elementwise aten ops, so ``other - self``, ``pow(2, .)``,
    ``1 + .`` and the quotient are each rounded to the element dtype. Repeating
    that order is what keeps fp16/bf16 within tolerance of the CPU reference
    (fp32-only math is up to a few ULP off and exceeds the fp16 tolerance on
    ~200 elements per 1M, and even skimping on the denominator rounding breaks
    the broadcast reduction tolerance).

    ``EXACT`` selects the full per-op emulation (needed by the broadcasting
    path, where several rounded gradients are summed and the error adds up).
    The flat path skips the denominator/quotient rounding: fp16 keeps delta and
    the exponential rounded, bf16 only delta (both verified within tolerance on
    equal-shape data). bf16 rounding uses integer RNE because the backend folds
    a bfloat16 cast away inside fused kernels.

    fp32 has no element-dtype rounding to reproduce, and the two weights sum to
    ``g``; one exponential plus the complement is both cheaper and more stable
    than two exponentials (the complement can only cancel when the result is
    tiny, where the absolute error is far below the fp32 tolerance).
    """
    delta = x.to(tl.float32) - y.to(tl.float32)
    if BF:
        delta = _rne_bf16(delta)
    elif H:
        delta = delta.to(tl.float16).to(tl.float32)
    if BF or H:
        ex = tl.exp(delta * -0.6931471805599453)
        ey = tl.exp(delta * 0.6931471805599453)
        if BF:
            if EXACT:
                ex = _rne_bf16(ex)
                ey = _rne_bf16(ey)
                rx = g / _rne_bf16(1.0 + ex)
                ry = g / _rne_bf16(1.0 + ey)
                rx = _rne_bf16(rx)
                ry = _rne_bf16(ry)
            else:
                rx = g / (1.0 + ex)
                ry = g / (1.0 + ey)
        else:
            ex = ex.to(tl.float16).to(tl.float32)
            ey = ey.to(tl.float16).to(tl.float32)
            if EXACT:
                rx = g / (1.0 + ex).to(tl.float16).to(tl.float32)
                ry = g / (1.0 + ey).to(tl.float16).to(tl.float32)
            else:
                rx = g / (1.0 + ex)
                ry = g / (1.0 + ey)
    else:
        p = tl.exp(delta * 0.6931471805599453)
        ry = g / (1.0 + p)
        rx = g - ry
    # No explicit NaN guard: delta is NaN for NaN inputs and for equal
    # infinities (inf - inf), and the exponential/quotient chain propagates it
    # to both weights exactly like the native formula (verified on device:
    # exp(NaN) is NaN). An integer bitcast compare here costs ~1 ms per 16M
    # elements on this backend.
    return rx, ry


@libentry()
@triton.jit
def _lad2_bwd_flat(
    g_ptr,
    x_ptr,
    y_ptr,
    gx_ptr,
    gy_ptr,
    n_elements,
    NEED_X: tl.constexpr,
    NEED_Y: tl.constexpr,
    EVEN: tl.constexpr,
    I64: tl.constexpr,
    XBLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if I64:
        offs = pid.to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK).to(tl.int64)
    else:
        offs = pid * XBLOCK + tl.arange(0, XBLOCK)

    if EVEN:
        x = tl.load(x_ptr + offs)
        y = tl.load(y_ptr + offs)
        g = tl.load(g_ptr + offs)
    else:
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)

    BF = g_ptr.dtype.element_ty == tl.bfloat16
    H = g_ptr.dtype.element_ty == tl.float16

    gx, gy = _lad2_bwd_pair(g.to(tl.float32), x, y, BF, H, False)

    if NEED_X:
        if EVEN:
            tl.store(gx_ptr + offs, gx.to(gx_ptr.dtype.element_ty))
        else:
            tl.store(gx_ptr + offs, gx.to(gx_ptr.dtype.element_ty), mask=mask)

    if NEED_Y:
        if EVEN:
            tl.store(gy_ptr + offs, gy.to(gy_ptr.dtype.element_ty))
        else:
            tl.store(gy_ptr + offs, gy.to(gy_ptr.dtype.element_ty), mask=mask)


@libentry()
@triton.jit
def _lad2_bwd_nd(
    g_ptr,
    x_ptr,
    y_ptr,
    gx_ptr,
    gy_ptr,
    n_elements,
    NEED_X: tl.constexpr,
    NEED_Y: tl.constexpr,
    s0,
    e0,
    u0,
    v0,
    s1,
    e1,
    u1,
    v1,
    s2,
    e2,
    u2,
    v2,
    s3,
    e3,
    u3,
    v3,
    s4,
    e4,
    u4,
    v4,
    s5,
    e5,
    u5,
    v5,
    s6,
    e6,
    u6,
    v6,
    s7,
    e7,
    u7,
    v7,
    XBLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * XBLOCK + tl.arange(0, XBLOCK).to(tl.int64)
    mask = offs < n_elements

    ox = tl.zeros([XBLOCK], dtype=tl.int64)
    oy = tl.zeros([XBLOCK], dtype=tl.int64)
    c = (offs // s0) % e0
    ox += c * u0
    oy += c * v0
    c = (offs // s1) % e1
    ox += c * u1
    oy += c * v1
    c = (offs // s2) % e2
    ox += c * u2
    oy += c * v2
    c = (offs // s3) % e3
    ox += c * u3
    oy += c * v3
    c = (offs // s4) % e4
    ox += c * u4
    oy += c * v4
    c = (offs // s5) % e5
    ox += c * u5
    oy += c * v5
    c = (offs // s6) % e6
    ox += c * u6
    oy += c * v6
    c = (offs // s7) % e7
    ox += c * u7
    oy += c * v7

    x = tl.load(x_ptr + ox, mask=mask, other=0.0)
    y = tl.load(y_ptr + oy, mask=mask, other=0.0)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0)

    BF = g_ptr.dtype.element_ty == tl.bfloat16
    H = g_ptr.dtype.element_ty == tl.float16

    gx, gy = _lad2_bwd_pair(g.to(tl.float32), x, y, BF, H, True)

    if NEED_X:
        tl.store(gx_ptr + offs, gx.to(gx_ptr.dtype.element_ty), mask=mask)
    if NEED_Y:
        tl.store(gy_ptr + offs, gy.to(gy_ptr.dtype.element_ty), mask=mask)


@libentry()
@triton.jit
def _lad2_sum_dim(inp_ptr, out_ptr, total, inner, M, BLOCK: tl.constexpr):
    """out[o, i] = sum_k inp[o, k, i] for contiguous (outer, m, inner) input.

    ``M`` is a runtime extent walked by a single ``tl.range`` loop instead of a
    constexpr ``tl.static_range``: unrolling the reduction extent turns a large
    broadcast axis (e.g. x of shape ``(1,)`` against ``(1 << 20,)``) into a
    million-iteration compile-time unroll.  The launch passes
    ``isCloseUnrollControl=True`` because the XPU unroll-control pass reports a
    spurious uni_sram OutOfResources on this fp16 runtime loop, and the
    compensated (Kahan) accumulator keeps a long sequential reduction within
    the fp32 tolerance of the CPU reference.
    """
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < total
    o = offs // inner
    i = offs - o * inner
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    comp = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.range(0, M):
        kk = tl.cast(k, tl.int64)
        v = tl.load(inp_ptr + (o * M + kk) * inner + i, mask=mask, other=0.0)
        y = v.to(tl.float32) - comp
        t = acc + y
        comp = (t - acc) - y
        acc = t
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _launch_flat(g, x, y, need_x, need_y):
    n = x.numel()
    gx = torch.empty_like(x) if need_x else None
    gy = torch.empty_like(y) if need_y else None
    if n == 0:
        return gx, gy
    if n < _BWD_BIG_MIN or x.dtype is torch.bfloat16:
        # bf16 returns wrong values for any tile >= 2048 elements per CTA on
        # this backend (same finding as the atanh/atanh_backward kernels), so
        # it stays on the small tile even for large tensors.
        block = _BWD_SMALL
        warps = _BWD_SMALL_WARPS
    else:
        block = _BWD_BIG_32 if x.dtype is torch.float32 else _BWD_BIG_16
        warps = _BWD_WARPS
    grid = ((n + block - 1) // block,)
    with torch_device_fn.device(x.device):
        _lad2_bwd_flat[grid](
            g,
            x,
            y,
            gx if need_x else g,
            gy if need_y else g,
            n,
            NEED_X=need_x,
            NEED_Y=need_y,
            EVEN=(n % block) == 0,
            I64=n > _INT32_MAX,
            XBLOCK=block,
            num_warps=warps,
        )
    return gx, gy


def _launch_nd(g, x, y, out_shape, need_x, need_y):
    n = 1
    for s in out_shape:
        n *= int(s)
    gx = torch.empty(out_shape, dtype=x.dtype, device=x.device) if need_x else None
    gy = torch.empty(out_shape, dtype=y.dtype, device=y.device) if need_y else None
    if n == 0:
        return gx, gy
    rank = len(out_shape)
    if rank > _MAXD:
        raise RuntimeError("logaddexp2 backward: broadcast rank exceeds the limit")
    xv = x.expand(out_shape)
    yv = y.expand(out_shape)
    suffix = [1] * rank
    acc = 1
    for j in range(rank - 1, -1, -1):
        suffix[j] = acc
        acc *= out_shape[j]
    meta = [1, 1, 0, 0] * (_MAXD - rank)
    for j in range(rank):
        meta += [suffix[j], out_shape[j], xv.stride(j), yv.stride(j)]
    xb = _BWD_SMALL
    grid = ((n + xb - 1) // xb,)
    with torch_device_fn.device(x.device):
        _lad2_bwd_nd[grid](
            g,
            x,
            y,
            gx if need_x else g,
            gy if need_y else g,
            n,
            need_x,
            need_y,
            *meta,
            XBLOCK=xb,
            num_warps=_BWD_SMALL_WARPS,
        )
    return gx, gy


def _unbroadcast(grad, shape):
    """Sum a broadcasted gradient back to ``shape`` without ``tl.sum``.

    Reduces one dimension at a time with the flat (outer, m, inner) kernel;
    the intermediate stays contiguous, so the next dimension is the same form.
    """
    target = tuple(int(s) for s in shape)
    if tuple(grad.shape) == target:
        return grad
    rank = grad.dim()
    aligned = (1,) * (rank - len(target)) + target
    out_dtype = grad.dtype
    cur = grad
    cur_shape = list(grad.shape)
    for d in range(rank):
        if aligned[d] == cur_shape[d]:
            continue
        if aligned[d] != 1:
            raise RuntimeError(
                "logaddexp2 backward: gradient is not broadcastable to the input"
            )
        m = cur_shape[d]
        outer = 1
        for v in cur_shape[:d]:
            outer *= v
        inner = 1
        for v in cur_shape[d + 1 :]:
            inner *= v
        new_shape = cur_shape[:d] + [1] + cur_shape[d + 1 :]
        # Keep the running sum in fp32 across dimensions: a multi-dim
        # broadcast is reduced by native autograd in one pass, so rounding a
        # half-precision intermediate after each dimension adds ~1 ULP of
        # error per step and can cross the fp16 tolerance.
        out = torch.empty(new_shape, dtype=torch.float32, device=cur.device)
        total = outer * inner
        if total:
            grid = ((total + _SUM_BLOCK - 1) // _SUM_BLOCK,)
            with torch_device_fn.device(cur.device):
                _lad2_sum_dim[grid](
                    cur,
                    out,
                    total,
                    inner,
                    m,
                    BLOCK=_SUM_BLOCK,
                    num_warps=_BWD_SMALL_WARPS,
                    isCloseUnrollControl=True,
                )
        cur = out
        cur_shape = new_shape
    return cur.reshape(target).to(out_dtype)


def _logaddexp2_backward_impl(grad_output, self, other, needs):
    need_x, need_y = bool(needs[0]), bool(needs[1])
    if not (need_x or need_y):
        return None, None

    if grad_output.device != self.device or self.device != other.device:
        raise RuntimeError("logaddexp2 backward: tensors must be on the same device")
    if not (
        grad_output.dtype in _SUPPORTED
        and self.dtype in _SUPPORTED
        and other.dtype in _SUPPORTED
    ):
        raise RuntimeError("logaddexp2 backward: unsupported dtype on Kunlunxin")

    same = (
        self.shape == other.shape
        and self.shape == grad_output.shape
        and self.dtype == other.dtype
        and self.dtype == grad_output.dtype
    )
    if (
        same
        and self.is_contiguous()
        and other.is_contiguous()
        and grad_output.is_contiguous()
    ):
        return _launch_flat(grad_output, self, other, need_x, need_y)

    out_shape = torch.broadcast_shapes(self.shape, other.shape)
    g = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    gx, gy = _launch_nd(g, self, other, out_shape, need_x, need_y)
    res_x = _unbroadcast(gx, self.shape) if need_x else None
    res_y = _unbroadcast(gy, other.shape) if need_y else None
    return res_x, res_y


def logaddexp2_backward(grad_output, self, other):
    """First-order gradients of ``logaddexp2(self, other)`` for both inputs."""
    logger.debug("GEMS_KUNLUNXIN LOGADDEXP2_BACKWARD")
    if grad_output.is_complex() or self.is_complex() or other.is_complex():
        raise NotImplementedError(
            "FlagGems logaddexp2 backward does not support complex tensors"
        )
    return _logaddexp2_backward_impl(grad_output, self, other, (True, True))
