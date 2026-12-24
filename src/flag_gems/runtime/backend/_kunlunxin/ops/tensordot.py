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

"""Kunlunxin tensordot via the backend GEMM and device reductions."""

import logging
import math

import torch
import triton

import flag_gems
from flag_gems import runtime
from flag_gems.ops.tensordot import _invert_permutation, _resolve_contraction
from flag_gems.runtime import torch_device_fn

from .linear import _linear_fused_kernel_nomask
from .mm import mm_out as _mm_out

logger = logging.getLogger(__name__)

# dtypes the KLX matrix kernels and this operator's contract support.
_SUPPORTED_DTYPES = {torch.float16, torch.float32, torch.bfloat16}


def _fused_gemm_config(M, N, K, dtype):
    """Tile config for the KLX fused Triton GEMM on tile-aligned shapes.

    The small/balanced regime (up to 1024x1024x4096) uses the existing KLX
    mask-free fused GEMM kernel from ``linear.py``: one launch, static
    full-tile DMA loads, fp32 accumulation.  Tiles are chosen per dtype and
    size tier for the P800 matrix engine; ``use_trans`` selects the transposed
    B-operand load form (measured fastest for bf16).  Returns None for shapes
    outside this regime or not divisible by the selected tiles, so the caller
    falls back to the backend ``mm_out``.
    """
    if dtype not in _SUPPORTED_DTYPES or M > 1024 or N > 1024 or K > 4096:
        return None
    if dtype == torch.bfloat16:
        if M <= 128 and N <= 128:
            cfg = (64, 64, 64 if K <= 256 else 256, True, 4, 2)
        elif M <= 256 and N <= 256:
            cfg = (64, 128, 64 if K <= 256 else 256, True, 4, 2)
        elif M <= 512 and N <= 512:
            cfg = (128, 256, 64 if K <= 512 else 128, True, 8, 2)
        elif M > 512 and N > 512:
            cfg = (256, 128, 128, True, 8, 7 if K >= 1024 else 2)
        else:
            cfg = (256, 256, 128 if K <= 512 else 256, True, 8, 2)
    elif dtype == torch.float32:
        if M <= 256 and N <= 256:
            cfg = (64, 64, 64 if K <= 256 else 128, False, 4, 2)
        elif M <= 512 and N <= 512:
            cfg = (128, 256, 128 if K <= 512 else 256, False, 4, 2)
        elif M > 512 and N > 512:
            cfg = (256, 512, 128, False, 8, 2)
        else:
            cfg = (256, 256, 128, False, 8, 2)
    else:  # float16
        if M <= 128 and N <= 128:
            cfg = (64, 64, 128 if K <= 256 else 256, False, 4, 2)
        elif M <= 256 and N <= 256:
            cfg = (128, 128, 128 if K <= 256 else 256, True, 4, 2)
        elif M <= 1024 and N <= 1024 and not (M > 512 and N > 512):
            cfg = (128, 128, 128, False, 4, 2)
        elif M > 512 and N > 512:
            cfg = (256, 256, 512 if K >= 512 else 128, False, 8, 1)
        else:
            return None
    bm, bn, bk, use_trans, num_warps, num_stages = cfg
    if M % bm or N % bn:
        return None
    if K % bk:
        for alt in (256, 128, 64):
            if alt < bk and K % alt == 0:
                bk = alt
                break
        else:
            return None
    return (bm, bn, bk, use_trans, num_warps, num_stages)


def _fused_gemm(a, b, out, M, N, K, cfg):
    bm, bn, bk, use_trans, num_warps, num_stages = cfg
    w = b.t()
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    with torch_device_fn.device(a.device):
        _linear_fused_kernel_nomask[grid](
            a,
            w,
            a,
            out,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            w.stride(0),
            w.stride(1),
            out.stride(0),
            out.stride(1),
            bm,
            bn,
            bk,
            False,
            use_trans,
            num_warps=num_warps,
            num_stages=num_stages,
        )


def _matmul_2d(a, b, out=None):
    """(M, K) x (K, N) -> (M, N) through the KLX Gems GEMM kernels."""
    M, K = a.shape
    N = b.shape[1]
    if M == 0 or N == 0:
        if out is not None:
            return out
        return torch.empty((M, N), device=a.device, dtype=a.dtype)
    if K == 0:
        # An empty contraction sums over no terms: the result is all zeros.
        # The dot kernel's zero-trip K loop leaves its accumulator
        # uninitialized on XPU, so never launch it for K == 0.
        if out is not None:
            out.zero_()
            return out
        return torch.zeros((M, N), device=a.device, dtype=a.dtype)
    if out is None:
        out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    cfg = _fused_gemm_config(M, N, K, a.dtype)
    if cfg is not None:
        _fused_gemm(a, b, out, M, N, K, cfg)
        return out
    _mm_out(a, b, out=out)
    return out


def _collapse_to_2d(t, perm, rows, cols):
    if perm == list(range(t.ndim)):
        if not t.is_contiguous():
            t = t.contiguous()
        return t.reshape(rows, cols)
    return t.permute(perm).contiguous().reshape(rows, cols)


def _tensordot_impl(self, other, dims_self, dims_other):
    supported_dtypes = set(_SUPPORTED_DTYPES)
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

    # Free (non-contracted) dims, preserving their original order.
    free_self = [d for d in range(self.ndim) if d not in dims_self]
    free_other = [d for d in range(other.ndim) if d not in dims_other]

    free_self_sizes = [self.shape[d] for d in free_self]
    free_other_sizes = [other.shape[d] for d in free_other]

    M = math.prod(free_self_sizes) if free_self_sizes else 1
    N = math.prod(free_other_sizes) if free_other_sizes else 1
    K = math.prod([self.shape[d] for d in dims_self]) if dims_self else 1

    # Reorder so contracted dims are collapsed into a single axis:
    #   self  -> (free_self..., contracted...)  reshaped to (M, K)
    #   other -> (contracted..., free_other...) reshaped to (K, N)
    a2d = _collapse_to_2d(self, free_self + dims_self, M, K)
    b2d = _collapse_to_2d(other, dims_other + free_other, K, N)

    result_shape = tuple(free_self_sizes + free_other_sizes)
    result = _matmul_2d(a2d, b2d)
    if tuple(result.shape) != result_shape:
        result = result.reshape(result_shape)
    return result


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
                    grad_self = flag_gems.sum_dim(grad_self, [d], keepdim=True)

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
                    grad_other = flag_gems.sum_dim(grad_other, [d], keepdim=True)

        return grad_self, grad_other, None, None


def tensordot(self, other, dims_self, dims_other):
    logger.debug("GEMS_KUNLUNXIN TENSORDOT")
    return TensordotFunction.apply(self, other, dims_self, dims_other)
