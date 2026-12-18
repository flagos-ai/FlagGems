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

"""Kunlunxin tensordot: collapse the contraction to a single 2D GEMM.

The generic implementation runs its own Triton GEMM, which is slower than the
native vendor GEMM on this backend for every core shape/dtype, and its K loop
leaves the accumulator uninitialized when the contracted extent is zero.
Here the collapsed 2D contraction is sent to the native ``aten::mm.out`` kernel
captured before FlagGems registers its overrides (same pattern as the other
kunlunxin native-delegation ops).  Layouts the captured kernel cannot take
(non-contiguous or unaligned operands) fall back to the tuned KLX mm kernel;
a zero-length contraction is produced directly as zeros.
"""

import logging
import math

import torch

from flag_gems import runtime
from flag_gems.ops.tensordot import _invert_permutation, _resolve_contraction
from flag_gems.runtime.backend._kunlunxin.ops.mm import mm_out as _mm_out

logger = logging.getLogger(__name__)

# dtypes the KLX matrix kernels and this operator's contract support.
_SUPPORTED_DTYPES = {torch.float16, torch.float32, torch.bfloat16}

_CAN_CAPTURE_NATIVE_KERNEL = hasattr(torch.library, "get_kernel")
_NATIVE_MM_OUT = None
_NATIVE_KEY_SET = None
if _CAN_CAPTURE_NATIVE_KERNEL:
    try:
        _NATIVE_MM_OUT = torch.library.get_kernel(
            torch.ops.aten.mm.out, runtime.device.dispatch_key
        )
        _NATIVE_KEY_SET = torch._C.DispatchKeySet(
            getattr(torch._C.DispatchKey, runtime.device.dispatch_key)
        )
    except Exception:  # noqa: B902 - capture is an optimization, not a contract
        _NATIVE_MM_OUT = None
        _NATIVE_KEY_SET = None


def _can_use_native(a, b, out):
    # call_boxed bypasses the dispatcher's layout/alignment checks, so only
    # hand it plain contiguous row-major operands with 16-byte aligned storage.
    return (
        _NATIVE_MM_OUT is not None
        and a.is_cuda
        and a.dtype in _SUPPORTED_DTYPES
        and b.dtype == a.dtype
        and out.dtype == a.dtype
        and a.device == b.device == out.device
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
        and ((a.data_ptr() | b.data_ptr() | out.data_ptr()) & 15) == 0
    )


def _matmul_2d(a, b, out=None):
    """(M, K) x (K, N) -> (M, N) through the vendor GEMM (KLX mm fallback)."""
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
    if _can_use_native(a, b, out):
        _NATIVE_MM_OUT.call_boxed(_NATIVE_KEY_SET, a, b, out=out)
        return out
    _mm_out(a, b, out=out)
    return out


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
    a2d = self.permute(free_self + dims_self).contiguous().reshape(M, K)
    b2d = other.permute(dims_other + free_other).contiguous().reshape(K, N)

    result_shape = tuple(free_self_sizes + free_other_sizes)
    return _matmul_2d(a2d, b2d).reshape(result_shape)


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
