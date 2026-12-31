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

"""Kunlunxin tensordot: collapse the contraction into one 2D GEMM and run it
on the backend's tile-aligned matrix-engine kernel.

The generic implementation (``flag_gems/ops/tensordot.py``) launches
``tensordot_mm_kernel``: a masked, int64-indexed tiled matmul tuned through
LibTuner.  On this backend that kernel is 1.3-2.3x slower than the XPU
matrix engine can go for the exact same GEMM, because the masked loads defeat
the block-load hints and the 64-bit index math costs address ALU on every
``tl.load``.

``mm_kernel_aligned`` (``backend/_kunlunxin/ops/mm.py``) already carries the
fast path: unmasked loads, truthful ``max_contiguous``/``multiple_of`` hints,
int32 index math, and the ``rm % M`` wrap plus masked store that keeps partial
tiles in bounds.  tensordot is *exactly* a single GEMM after the contracted
axes are collapsed, so this override reuses that kernel:

* pick tiles per shape (see ``_select_tiles``) and only take the aligned path
  when the tiles divide M and N and ``K % BLOCK_K == 0`` -- the kernel's
  unmasked loads and contiguity hints are only sound for complete tiles (the
  same guard mm.py applies in ``_padded_or_direct``);
* otherwise fall back to the generic masked ``tensordot_mm_kernel`` so ragged
  shapes (odd M/N, ``K == 1`` outer products) stay correct;
* ``tensordot_out`` writes straight into a compatible ``out`` instead of
  materialising a temporary and copying it (the generic path pays one extra
  kernel launch + round trip, which dominates at the small shapes), and keeps
  the aten resize/copy contract for everything else.

Measured on P800 OAM (XPU 3), benchmark shapes 64..1024, FP32/FP16/BF16:
dtype-equal mean speedup vs ``torch.tensordot`` 1.0 -> 1.07 (aligned tiles),
and tensordot_out 0.41 -> the same as tensordot.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.tensordot import (
    _copy_tensordot_out,
    _invert_permutation,
    _resolve_contraction,
    get_higher_dtype,
    tensordot_mm_kernel,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._kunlunxin.ops.mm import (
    _restore_matmul_fast_mode,
    _set_matmul_fast_mode,
    mm_kernel_aligned,
)

logger = logging.getLogger(__name__)

# Tile shapes measured against torch.tensordot on the benchmark shapes
# (M in 64..1024, K in 256..1024, all three float dtypes).  BLOCK_M/BLOCK_N
# must divide M/N: mm_kernel_aligned loads whole tiles with unmasked
# ``tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)`` hints, which
# only hold when the tile is complete -- that is exactly the guard mm.py puts
# around this kernel (see _padded_or_direct).
_TILE_M_CAP = 512
_TILE_N_CAP = 256
_BLOCK_K_CANDIDATES = (128, 64, 32, 16)
_MIN_TILE = 16


def _pow2_divisor(x, cap):
    """Largest power of two that divides x, capped at cap."""
    p = 1
    while x % (p * 2) == 0 and p * 2 <= cap:
        p *= 2
    return p


def _select_tiles(M, N, K):
    """Return (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) or None.

    None means the aligned kernel cannot be used (M/N tile not complete, or no
    BLOCK_K divides K) -> caller uses the masked kernel.
    """
    bm = _pow2_divisor(M, _TILE_M_CAP)
    bn = _pow2_divisor(N, _TILE_N_CAP)
    if bm < _MIN_TILE or bn < _MIN_TILE:
        return None
    for bk in _BLOCK_K_CANDIDATES:
        if bk <= K and K % bk == 0:
            break
    else:
        return None
    small = bm * bn <= 64 * 64
    warps = 4 if small else 8
    stages = 3 if small else 2
    return bm, bn, bk, warps, stages


def _launch_aligned(a, b, c, M, N, K, tiles):
    bm, bn, bk, warps, stages = tiles
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn), 1)
    saved = _set_matmul_fast_mode(a.dtype, M, N, K)
    try:
        with torch_device_fn.device(a.device):
            mm_kernel_aligned[grid](
                a,
                b,
                c,
                M,
                N,
                K,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                c.stride(0),
                c.stride(1),
                dot_out_dtype=tl.float32,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                GROUP_M=8,
                SPLIT_K=1,
                EVEN_K=True,
                num_warps=warps,
                num_stages=stages,
            )
    finally:
        _restore_matmul_fast_mode(saved)


def _launch_masked(a, b, c, M, N, K):
    # Same launch the generic tensordot uses: BLOCK_* are supplied by
    # tensordot_mm_kernel's LibTuner, so only the grid depends on META.
    # Masks make it safe for any M/N/K, including K == 1 (outer product) and
    # ragged contractions.
    grid = lambda META: (  # noqa: E731
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    with torch_device_fn.device(a.device):
        tensordot_mm_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            GROUP_M=8,
            IS_FP64=a.dtype == torch.float64,
        )


def _matmul_2d(a, b, out=None):
    """(M, K) x (K, N) -> (M, N) on the matrix engine, optionally into ``out``."""
    a = a.contiguous()
    b = b.contiguous()
    M, K = a.shape
    N = b.shape[1]
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    if out is None:
        out = torch.empty((M, N), device=a.device, dtype=c_dtype)
    if M == 0 or N == 0:
        return out

    row_major_out = out.stride(1) == 1
    tiles = _select_tiles(M, N, K)
    if tiles is not None and row_major_out:
        _launch_aligned(a, b, out, M, N, K, tiles)
        return out

    if row_major_out:
        _launch_masked(a, b, out, M, N, K)
        return out
    # Non row-major out (e.g. a transposed view): compute into a dense buffer
    # and copy, since neither kernel can store that layout efficiently.
    tmp = torch.empty((M, N), device=a.device, dtype=c_dtype)
    _launch_masked(a, b, tmp, M, N, K)
    out.copy_(tmp)
    return out


def _tensordot_impl(self, other, dims_self, dims_other, out=None):
    supported_dtypes = {torch.float16, torch.float32, torch.bfloat16}
    if runtime.device.support_fp64:
        supported_dtypes.add(torch.float64)

    if self.dtype not in supported_dtypes:
        raise RuntimeError(
            f"tensordot: unsupported dtype {self.dtype}. "
            f"Only floating point dtypes are supported."
        )
    if other.dtype not in supported_dtypes:
        raise RuntimeError(
            f"tensordot: unsupported dtype {other.dtype}. "
            f"Only floating point dtypes are supported."
        )
    if self.dtype != other.dtype:
        raise RuntimeError(
            f"tensordot: expected self and other to have the same dtype, "
            f"but got {self.dtype} and {other.dtype}"
        )
    if self.device != other.device:
        raise RuntimeError(
            f"tensordot: expected self and other to be on the same device, "
            f"but got {self.device} and {other.device}"
        )

    dims_self, dims_other, self, other = _resolve_contraction(
        self, other, dims_self, dims_other
    )

    free_self = [d for d in range(self.ndim) if d not in dims_self]
    free_other = [d for d in range(other.ndim) if d not in dims_other]

    free_self_sizes = [self.shape[d] for d in free_self]
    free_other_sizes = [other.shape[d] for d in free_other]

    M = math.prod(free_self_sizes) if free_self_sizes else 1
    N = math.prod(free_other_sizes) if free_other_sizes else 1
    K = math.prod([self.shape[d] for d in dims_self]) if dims_self else 1

    a2d = self.permute(free_self + dims_self).contiguous().reshape(M, K)
    b2d = other.permute(dims_other + free_other).contiguous().reshape(K, N)

    result_shape = free_self_sizes + free_other_sizes

    if K == 0:
        res = torch.zeros(result_shape, dtype=self.dtype, device=self.device)
        if out is not None:
            return _copy_tensordot_out(res, out)
        return res

    if out is not None:
        # Write straight into a compatible out tensor when possible: the
        # generic path always builds a temporary and copies it, which costs an
        # extra launch + round trip on every tensordot_out call.
        if (
            out.dtype == self.dtype
            and out.device == a2d.device
            and tuple(out.shape) == tuple(result_shape)
        ):
            o2d = out
            if o2d.dim() != 2:
                o2d = out.view(M, N) if out.is_contiguous() else None
            if o2d is not None and o2d.stride(1) == 1:
                _matmul_2d(a2d, b2d, out=o2d)
                return out
        res = _matmul_2d(a2d, b2d).reshape(result_shape)
        return _copy_tensordot_out(res, out)

    res = _matmul_2d(a2d, b2d)
    return res.reshape(result_shape)


class TensordotFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self, other, dims_self, dims_other):
        logger.debug("GEMS_KUNLUNXIN TENSORDOT_FORWARD")

        dims_self_n, dims_other_n, _, _ = _resolve_contraction(
            self, other, dims_self, dims_other
        )
        ctx.dims_self = dims_self_n
        ctx.dims_other = dims_other_n
        ctx.save_for_backward(self, other)

        return _tensordot_impl(self, other, dims_self, dims_other)

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_KUNLUNXIN TENSORDOT_BACKWARD")

        self, other = ctx.saved_tensors
        dims_self = ctx.dims_self
        dims_other = ctx.dims_other

        self_orig_sizes = {d: self.shape[d] for d in dims_self}
        other_orig_sizes = {d: other.shape[d] for d in dims_other}

        _, _, self_e, other_e = _resolve_contraction(self, other, dims_self, dims_other)

        grad_self = None
        grad_other = None

        free_self = [d for d in range(self_e.ndim) if d not in dims_self]
        free_other = [d for d in range(other_e.ndim) if d not in dims_other]

        free_self_sizes = [self_e.shape[d] for d in free_self]
        free_other_sizes = [other_e.shape[d] for d in free_other]
        M = math.prod(free_self_sizes) if free_self_sizes else 1
        N = math.prod(free_other_sizes) if free_other_sizes else 1
        K = math.prod([self_e.shape[d] for d in dims_self]) if dims_self else 1

        grad_2d = grad_output.reshape(M, N)

        if ctx.needs_input_grad[0]:
            b2d = other_e.permute(dims_other + free_other).contiguous().reshape(K, N)
            grad_a2d = _matmul_2d(grad_2d, b2d.transpose(0, 1))
            grad_self = grad_a2d.reshape(self_e.permute(free_self + dims_self).shape)
            grad_self = grad_self.permute(
                _invert_permutation(free_self + dims_self)
            ).contiguous()
            for d in dims_self:
                if self_orig_sizes[d] == 1 and self_e.shape[d] != 1:
                    grad_self = grad_self.sum(d, keepdim=True)

        if ctx.needs_input_grad[1]:
            a2d = self_e.permute(free_self + dims_self).contiguous().reshape(M, K)
            grad_b2d = _matmul_2d(a2d.transpose(0, 1), grad_2d)
            grad_other = grad_b2d.reshape(
                other_e.permute(dims_other + free_other).shape
            )
            grad_other = grad_other.permute(
                _invert_permutation(dims_other + free_other)
            ).contiguous()
            for d in dims_other:
                if other_orig_sizes[d] == 1 and other_e.shape[d] != 1:
                    grad_other = grad_other.sum(d, keepdim=True)

        return grad_self, grad_other, None, None


def tensordot(self, other, dims_self, dims_other):
    logger.debug("GEMS_KUNLUNXIN TENSORDOT")
    return TensordotFunction.apply(self, other, dims_self, dims_other)


def tensordot_out(self, other, dims_self, dims_other, *, out):
    logger.debug("GEMS_KUNLUNXIN TENSORDOT_OUT")
    _tensordot_impl(self, other, dims_self, dims_other, out=out)
    return out
