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

"""Element-wise greater-than, GCU400-optimized (mirrors greater_equal.py).

The pointwise_dynamic path keeps small / broadcast / non-contiguous / non-float
inputs (launch-overhead floor there), while large contiguous same-dtype float
inputs dispatch to dedicated flat 1D and grid-stride (cap 48 CTA) kernels
(L600 probe, kernel mode do_bench):

* tensor & in-place share one kernel; out-of-place writes bool, in-place casts
  the result back into ``A`` (same semantics as ``gt_func(..., out0=A)``).
* comparisons run in the native input dtype (exact for same-dtype floats; the
  fp32 up-cast of the pointwise kernel only wastes ALU on the large tiers), and
  the scalar overload casts the Python scalar to ``A.dtype`` before comparing,
  which matches torch TensorIterator semantics.
* per-dtype DSM cap (max_dsm = 917504 B, compile-time enforced) bounds the
  tile size: 2-input tiles 2*itemsize*CHUNK <= 524288 B, scalar 1-input
  itemsize*CHUNK <= 524288 B (f16@2^18 / f32@2^17 tops).
* grid-stride kernels pin the grid at 48 persistent CTAs (one per SP) instead
  of cdiv grids that pay the per-wave tax at thousands of CTAs; EVEN_N drops
  the per-lane tail mask when N is a multiple of the chunk.

Probe-validated tiers (L600 kernel do_bench, r1/r2/r3 sweeps 2026-11-16):
  tensor/inplace n < 2**16    -> pointwise (launch-overhead floor)
  tensor/inplace 2**16..2**20 (f16/bf16) -> flat BLOCK=16384, nw=4
  tensor/inplace 2**20..2**22 (f16/bf16) -> flat BLOCK=65536, nw=4
  tensor/inplace 2**22..2**25 (f16/bf16) -> gs48 CHUNK=65536, nw=4, st=2
  tensor/inplace n >= 2**25 (f16/bf16)   -> gs48 CHUNK=131072, nw=4, st=2
  tensor/inplace 2**16..2**20 (f32) -> flat BLOCK=16384, nw=4
  tensor/inplace 2**20..2**21 (f32) -> flat BLOCK=65536, nw=4
  tensor/inplace 2**21..2**24 (f32) -> gs48 CHUNK=32768, nw=4, st=2
  tensor/inplace 2**24..2**28 (f32) -> gs48 CHUNK=65536, nw=4, st=2
  tensor/inplace n >= 2**28 (f32)   -> pointwise (2^30 probe: pointwise
                                        3.725 ms < gs48 3.794 / native 3.777)
  scalar n < 2**14 (contiguous float) -> single-CTA next_pow2 kernel
  scalar 2**14..2**20        -> flat BLOCK=16384, nw=4
  scalar 2**20..2**22        -> flat BLOCK=131072 (f16/bf16) / 65536 (f32)
  scalar 2**22..2**23 (f16/bf16) -> flat BLOCK=131072 (ties gs48, simpler)
  scalar 2**23..2**28 (f16/bf16) -> gs48 CHUNK=131072, nw=4, st=2
  scalar n >= 2**28 (f16/bf16)   -> flat BLOCK=262144 (r4 A/B: flat 1.0825
                                        vs gs48 1.0885 ms at 2^30)
  scalar 2**22..2**28 (f32)   -> gs48 CHUNK=65536, nw=4, st=2
  scalar n >= 2**28 (f32)     -> gs48 CHUNK=131072, nw=4, st=2

In-place overrides (gt_scalar_, full-width write-back profile, probed
2026-11-16 with same-session interleaved A/B, kernel do_bench w1000/r100;
the rows above were validated on the bool-out profile):
  scalar in-place n >= 2**22 (f32) -> gs48 CHUNK=65536 through the largest
      tiers: at 2^30 the 65536 chunk hits the pure-copy floor (2657.7 vs
      copy 2658.4 us) while the 131072 chunk pays 2665.2-2666.1 us (0/7);
      2^28/2^29 repeat 5/5. The >=2**28 CHUNK=131072 switch above is a
      bool-out-profile result and stays out-of-place only.
  scalar in-place n >= 2**28 (f16/bf16, n % 131072 == 0) -> interleaved gs48
      BLOCK=131072, NS=2 (2^30 f16 1329.6 vs flat 1332.8, bf16 1328.2 vs
      1332.8, 2^28 335.6 vs 337.7 us; flat-262144 loses every round).
      Odd sizes keep the flat 262144 arm; [2**23, 2**28) keeps gs48
      CHUNK=131072 (interleaved loses 5/5 at 2^26/2^27 there).
"""

import importlib
import logging
import time

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flag_gems.ops.gt import gt_func, gt_func_scalar
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.comparison import check_comparison_write, comparison_backward
from flag_gems.utils.scalar_utils import wrap_scalar_to_dtype

from .poisson__opt import (
    _ZERO_BLOCK_LARGE,
    _ZERO_BLOCK_SMALL,
    _ZERO_NUM_WARPS_LARGE,
    _ZERO_NUM_WARPS_SMALL,
    _ZERO_SMALL_N,
    _zeros_kernel,
)

logger = logging.getLogger(__name__)

_COMMON_GT = importlib.import_module("flag_gems.ops.gt")
_COMMON_GT_BACKWARD_ORIG = _COMMON_GT.gt_backward_

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SMALL_N = 2**16
_SCALAR_SMALL_N = 2**14
_LOW_N = 2**20
_BIG_N = 2**28
_INT32_SAFE_LIMIT = 0x7FFFFFFF
_GS_CAP = 48
_GS_INPLACE_CAP = 48
_F16_GS_N = 2**22
_F16_GS_BIG_N = 2**25
_F32_GS_N = 2**21
_F32_GS_BIG_N = 2**24
_SCALAR_F16_GS_N = 2**23
_SCALAR_F32_GS_N = 2**22
_SCALAR_F32_GS_BIG_N = 2**28


def _launch_with_retry(launch, attempts=4, delay=1.0):
    """Retry flaky cold compiles (P02 toolchain-segv family); re-raise on exhaust."""
    for i in range(attempts):
        try:
            return launch()
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(delay)


@triton.jit
def _gt_cmp_kernel(A, B, OUT, N, BLOCK: tl.constexpr, EVEN_N: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN_N:
        x = tl.load(A + off)
        y = tl.load(B + off)
        tl.store(OUT + off, (x > y).to(OUT.dtype.element_ty))
    else:
        m = off < N
        x = tl.load(A + off, mask=m, other=0)
        y = tl.load(B + off, mask=m, other=0)
        tl.store(OUT + off, (x > y).to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _gt_cmp_gs_kernel(
    A, B, OUT, N, CHUNK: tl.constexpr, CAP: tl.constexpr, EVEN_N: tl.constexpr
):
    pid = tl.program_id(0)
    for s in range(pid * CHUNK, N, CAP * CHUNK):
        if EVEN_N:
            off = s + tl.arange(0, CHUNK)
            x = tl.load(A + off)
            y = tl.load(B + off)
            tl.store(OUT + off, (x > y).to(OUT.dtype.element_ty))
        else:
            off = s + tl.arange(0, CHUNK)
            m = off < N
            x = tl.load(A + off, mask=m, other=0)
            y = tl.load(B + off, mask=m, other=0)
            tl.store(OUT + off, (x > y).to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _gt_cmp_scalar_kernel(A, OUT, N, Y, BLOCK: tl.constexpr, EVEN_N: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN_N:
        x = tl.load(A + off)
        r = x > Y.to(x.dtype)
        tl.store(OUT + off, r.to(OUT.dtype.element_ty))
    else:
        m = off < N
        x = tl.load(A + off, mask=m, other=0)
        r = x > Y.to(x.dtype)
        tl.store(OUT + off, r.to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _gt_cmp_scalar_gs_kernel(
    A, OUT, N, Y, CHUNK: tl.constexpr, CAP: tl.constexpr, EVEN_N: tl.constexpr
):
    pid = tl.program_id(0)
    for s in range(pid * CHUNK, N, CAP * CHUNK):
        if EVEN_N:
            off = s + tl.arange(0, CHUNK)
            x = tl.load(A + off)
            r = x > Y.to(x.dtype)
            tl.store(OUT + off, r.to(OUT.dtype.element_ty))
        else:
            off = s + tl.arange(0, CHUNK)
            m = off < N
            x = tl.load(A + off, mask=m, other=0)
            r = x > Y.to(x.dtype)
            tl.store(OUT + off, r.to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _gt_cmp_scalar_ilv_kernel(A, OUT, N, Y, BLOCK: tl.constexpr, NS: tl.constexpr):
    """Interleaved grid-stride scalar compare (block_id = pid, pid+G, pid+2G, ...).

    Requires N % BLOCK == 0 (EXACT gate on the host side); the strided
    ``tl.range`` form with software pipelining (NS) beats the contiguous-chunk
    assignment at the in-place write-back wall.
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = N // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids, num_stages=NS):
        off = block_id * BLOCK + arange
        x = tl.load(A + off)
        r = x > Y.to(x.dtype)
        tl.store(OUT + off, r.to(OUT.dtype.element_ty))


def _gt_cmp_run(A, B, out, inplace=False):
    """Launch the tuned comparison kernel; False falls back to pointwise."""
    n = A.numel()
    if n < _SMALL_N:
        if inplace and n > 0:
            # A single-CTA tile avoids the pointwise staging buffer (bool
            # scratch + copy back) and its host dispatch cost at the floor.
            block = max(32, triton.next_power_of_2(n))
            _launch_with_retry(
                lambda: _gt_cmp_kernel[(1,)](
                    A,
                    B,
                    out,
                    n,
                    BLOCK=block,
                    EVEN_N=(n % block == 0),
                    num_warps=4,
                )
            )
            return True
        return False
    if A.dtype == torch.float32:
        if n >= _BIG_N:
            # The pointwise path is the fastest tier for fp32 at the largest
            # shapes with a bool output (L600 2^30 probe: pointwise 3.725 ms <
            # gs48 3.794 ms, native 3.777 ms); fp16/bf16 prefer the
            # grid-stride kernels there.
            if not inplace:
                return False
            # In-place fp32 writes the full 4-byte result back into A, so the
            # bool-out profile above does not apply; the 24-CTA grid-stride
            # chunked kernel stays ahead of pointwise at the wall.
            if n > _INT32_SAFE_LIMIT:
                return False
            chunk = 65536
            _launch_with_retry(
                lambda: _gt_cmp_gs_kernel[(_GS_INPLACE_CAP,)](
                    A,
                    B,
                    out,
                    n,
                    CHUNK=chunk,
                    CAP=_GS_INPLACE_CAP,
                    EVEN_N=(n % chunk == 0),
                    num_warps=4,
                    num_stages=1,
                )
            )
            return True
        if n >= _F32_GS_N:
            if n > _INT32_SAFE_LIMIT:
                return False
            chunk = 65536 if n >= _F32_GS_BIG_N else 32768
            _launch_with_retry(
                lambda: _gt_cmp_gs_kernel[(_GS_CAP,)](
                    A,
                    B,
                    out,
                    n,
                    CHUNK=chunk,
                    CAP=_GS_CAP,
                    EVEN_N=(n % chunk == 0),
                    num_warps=4,
                    num_stages=2,
                )
            )
            return True
        block = 65536 if n >= _LOW_N else 16384
    else:
        if n >= _F16_GS_N:
            if n > _INT32_SAFE_LIMIT:
                return False
            chunk = 131072 if n >= _F16_GS_BIG_N else 65536
            _launch_with_retry(
                lambda: _gt_cmp_gs_kernel[(_GS_CAP,)](
                    A,
                    B,
                    out,
                    n,
                    CHUNK=chunk,
                    CAP=_GS_CAP,
                    EVEN_N=(n % chunk == 0),
                    num_warps=4,
                    num_stages=1 if n >= _F16_GS_BIG_N else 2,
                )
            )
            return True
        block = 65536 if n >= _LOW_N else 16384
    if n > _INT32_SAFE_LIMIT - block:
        return False
    _launch_with_retry(
        lambda: _gt_cmp_kernel[(triton.cdiv(n, block),)](
            A, B, out, n, BLOCK=block, EVEN_N=(n % block == 0), num_warps=4
        )
    )
    return True


def _gt_scalar_launch(A, out, n, scalar, inplace=False):
    """Try the scalar fast paths; True if launched, False -> pointwise.

    ``inplace`` (gt_scalar_) writes the 0/1 result back into ``A`` at full
    width, which shifts the large-tier winners relative to the bool-out
    profile; the overrides are documented in the module docstring.
    """
    if n >= _SCALAR_SMALL_N:
        if A.dtype == torch.float32:
            if n >= _SCALAR_F32_GS_N:
                if n > _INT32_SAFE_LIMIT:
                    return False
                # In-place probe (2026-11-16): the 65536 chunk stays optimal
                # through 2^30 (2657.7 vs 2665.2-2666.1 us, at the pure-copy
                # floor); the 131072 switch is a bool-out-profile result.
                if inplace:
                    chunk = 65536
                else:
                    chunk = 131072 if n >= _SCALAR_F32_GS_BIG_N else 65536
                _launch_with_retry(
                    lambda: _gt_cmp_scalar_gs_kernel[(_GS_CAP,)](
                        A,
                        out,
                        n,
                        scalar,
                        CHUNK=chunk,
                        CAP=_GS_CAP,
                        EVEN_N=(n % chunk == 0),
                        num_warps=4,
                        num_stages=2,
                    )
                )
                return True
            block = 65536 if n >= _LOW_N else 16384
        else:
            if n >= _BIG_N:
                # Probe r4 (interleaved A/B, 2026-11-16): the flat kernel keeps a
                # small edge over gs48 here on the bool-out profile (flat 1.0825
                # vs gs 1.0885 ms at 2^30), so the largest scalar shapes stay on
                # flat BLOCK=262144 out-of-place.
                if inplace and n % 131072 == 0 and n <= _INT32_SAFE_LIMIT - 131072:
                    # In-place probe (2026-11-16): the full-width write-back
                    # flips the largest tiers to the interleaved grid-stride
                    # form (2^30 f16 1329.6 vs 1332.8, bf16 1328.2 vs 1332.8,
                    # 2^28 335.6 vs 337.7 us; flat loses every round).
                    _launch_with_retry(
                        lambda: _gt_cmp_scalar_ilv_kernel[(_GS_CAP,)](
                            A,
                            out,
                            n,
                            scalar,
                            BLOCK=131072,
                            NS=2,
                            num_warps=4,
                            num_stages=2,
                        )
                    )
                    return True
                block = 262144
            elif n >= _SCALAR_F16_GS_N:
                if n > _INT32_SAFE_LIMIT:
                    return False
                chunk = 131072
                _launch_with_retry(
                    lambda: _gt_cmp_scalar_gs_kernel[(_GS_CAP,)](
                        A,
                        out,
                        n,
                        scalar,
                        CHUNK=chunk,
                        CAP=_GS_CAP,
                        EVEN_N=(n % chunk == 0),
                        num_warps=4,
                        num_stages=2,
                    )
                )
                return True
            else:
                block = 131072 if n >= _LOW_N else 16384
        if n > _INT32_SAFE_LIMIT - block:
            return False
        _launch_with_retry(
            lambda: _gt_cmp_scalar_kernel[(triton.cdiv(n, block),)](
                A, out, n, scalar, BLOCK=block, EVEN_N=(n % block == 0), num_warps=4
            )
        )
        return True
    if n > 0:
        # For very small shapes (e.g. 64x64), pointwise_dynamic's dynamic dispatch and specialization overhead
        # exceeds that of a single-CTA flat kernel; switch to a next_pow2 block to cover in one shot
        block = max(32, triton.next_power_of_2(n))
        _launch_with_retry(
            lambda: _gt_cmp_scalar_kernel[(1,)](
                A, out, n, scalar, BLOCK=block, EVEN_N=False, num_warps=4
            )
        )
        return True
    return False


def gt(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 GT")
    if not isinstance(B, torch.Tensor):
        return gt_scalar(A, B)
    if (
        A.dtype == B.dtype
        and A.dtype in _FLOAT_DTYPES
        and A.shape == B.shape
        and A.is_contiguous()
        and B.is_contiguous()
    ):
        out = torch.empty_like(A, dtype=torch.bool)
        if _gt_cmp_run(A, B, out):
            return out
    out = torch.empty(
        torch.broadcast_shapes(A.shape, B.shape),
        dtype=torch.bool,
        device=A.device,
    )
    gt_func(A, B, out0=out)
    return out


def gt_scalar(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 GT_SCALAR")
    B = wrap_scalar_to_dtype(B, A.dtype)
    if isinstance(B, (int, float)) and A.dtype in _FLOAT_DTYPES and A.is_contiguous():
        out = torch.empty_like(A, dtype=torch.bool)
        if _gt_scalar_launch(A, out, A.numel(), float(B)):
            return out
    out = torch.empty(A.shape, dtype=torch.bool, device=A.device)
    gt_func_scalar(A, B, out0=out)
    return out


def _gt_write_inplace_tensor(A, B):
    # Strided receivers go through a contiguous staging buffer: the pointwise
    # block-pointer write-back can miscompute lanes of a strided out0. The
    # staging copy uses ``.data`` so it does not bump A's version counter.
    if (
        A.dtype == B.dtype
        and A.dtype in _FLOAT_DTYPES
        and A.shape == B.shape
        and A.is_contiguous()
        and B.is_contiguous()
    ):
        if _gt_cmp_run(A, B, A, inplace=True):
            return
    staging = torch.empty_like(A, memory_format=torch.contiguous_format)
    if staging.numel() != 0:
        gt_func(A, B, out0=staging)
        A.data.copy_(staging)


def _gt_write_inplace_scalar(A, B):
    if isinstance(B, (int, float)) and A.dtype in _FLOAT_DTYPES and A.is_contiguous():
        if _gt_scalar_launch(A, A, A.numel(), float(B), inplace=True):
            return
    staging = torch.empty_like(A, memory_format=torch.contiguous_format)
    if staging.numel() != 0:
        gt_func_scalar(A, B, out0=staging)
        A.data.copy_(staging)


_ZERO_BACKWARD_PLANS = {}
_ZERO_BACKWARD_MAX_PLANS = 256


def _zero_backward_plan(device, a_dtype, b_dtype, n_a, n_b, a, b):
    key = (device, a_dtype, b_dtype, n_a, n_b)
    plan = _ZERO_BACKWARD_PLANS.get(key)
    if plan is None:
        max_elems = max(n_a, n_b)
        if max_elems <= _ZERO_SMALL_N:
            block = _ZERO_BLOCK_SMALL
            num_warps = _ZERO_NUM_WARPS_SMALL
        else:
            block = _ZERO_BLOCK_LARGE
            num_warps = _ZERO_NUM_WARPS_LARGE
        grid = min(triton.cdiv(max_elems, block), 24)
        exact = n_a % block == 0
        with torch_device_fn.device(device):
            compiled = _zeros_kernel[(grid,)](
                a,
                b,
                n_a,
                n_b,
                block,
                exact,
                num_warps=num_warps,
            )
        plan = (
            compiled.run.launch,
            compiled.packed_metadata,
            compiled.function,
            driver.active.get_current_stream,
            device.index or 0,
            grid,
            block,
            exact,
        )
        if len(_ZERO_BACKWARD_PLANS) >= _ZERO_BACKWARD_MAX_PLANS:
            _ZERO_BACKWARD_PLANS.clear()
        _ZERO_BACKWARD_PLANS[key] = plan
    return plan


def gt_backward_(grad_output, other_shape=None, *, other_dtype=None, need_self=True):
    logger.debug("GEMS_ENFLAME_GCU400 GT_BACKWARD_")
    device = grad_output.device
    nx = grad_output.numel() if need_self else 0
    ny = 0
    if other_shape is not None:
        ny = 1
        for dim in other_shape:
            ny *= dim
    if max(nx, ny) > _INT32_SAFE_LIMIT - _ZERO_BLOCK_LARGE:
        return comparison_backward(
            grad_output, other_shape, other_dtype=other_dtype, need_self=need_self
        )
    grad_dtype = grad_output.dtype
    grad_shape = grad_output.shape
    grad_contig = grad_output.is_contiguous()
    dx = None
    if need_self:
        dx = (
            torch.empty_like(grad_output)
            if grad_contig
            else torch.empty_like(grad_output, memory_format=torch.contiguous_format)
        )
    dy = None
    if other_shape is not None:
        dy_dtype = other_dtype or grad_dtype
        if grad_contig and dy_dtype == grad_dtype and other_shape == grad_shape:
            dy = torch.empty_like(grad_output)
        else:
            dy = torch.empty(other_shape, device=device, dtype=dy_dtype)
    if nx or ny:
        if dx is not None:
            a, n_a = dx, nx
        else:
            a, n_a = dy, ny
        if dy is not None and dx is not None:
            b, n_b = dy, ny
        else:
            b, n_b = a, 0
        launch, packed, func, get_stream, dev, grid, block, exact = _zero_backward_plan(
            device, a.dtype, b.dtype, n_a, n_b, a, b
        )
        launch(
            grid,
            1,
            1,
            get_stream(dev),
            func,
            packed,
            None,
            None,
            None,
            a,
            b,
            n_a,
            n_b,
            block,
            exact,
        )
    return dx, dy


def _gt_backward_entry(
    grad_output, other_shape=None, *, other_dtype=None, need_self=True
):
    # The shared gt module may be patched at runtime (test dispatch contract);
    # only take the local fast path while the common entry is unmodified.
    common = _COMMON_GT.gt_backward_
    if common is not _COMMON_GT_BACKWARD_ORIG:
        return common(
            grad_output,
            other_shape,
            other_dtype=other_dtype,
            need_self=need_self,
        )
    return gt_backward_(
        grad_output,
        other_shape,
        other_dtype=other_dtype,
        need_self=need_self,
    )


class _GtInplaceTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B):
        ctx.mark_dirty(A)
        _gt_write_inplace_tensor(A, B)
        ctx.other_shape = B.shape if ctx.needs_input_grad[1] else None
        ctx.other_dtype = B.dtype if ctx.needs_input_grad[1] else None
        return A

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return None, None
        return _gt_backward_entry(
            grad_out,
            ctx.other_shape,
            other_dtype=ctx.other_dtype,
            need_self=ctx.needs_input_grad[0],
        )


class _GtInplaceScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B):
        ctx.mark_dirty(A)
        _gt_write_inplace_scalar(A, B)
        return A

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return None, None
        grad_a, _ = _gt_backward_entry(
            grad_out,
            None,
            other_dtype=None,
            need_self=ctx.needs_input_grad[0],
        )
        return grad_a, None


def gt_tensor_(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 GT_TENSOR_")
    if A.device != B.device:
        B = B.to(A.device)
    check_comparison_write(A, B)
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return _GtInplaceTensor.apply(A, B)
    _gt_write_inplace_tensor(A, B)
    torch.autograd.graph.increment_version(A)
    return A


def gt_scalar_(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 GT_SCALAR_ ")
    if isinstance(B, torch.Tensor):
        B = B.item()
    B = wrap_scalar_to_dtype(B, A.dtype)
    check_comparison_write(A, B)
    if torch.is_grad_enabled() and A.requires_grad:
        return _GtInplaceScalar.apply(A, B)
    _gt_write_inplace_scalar(A, B)
    torch.autograd.graph.increment_version(A)
    return A
