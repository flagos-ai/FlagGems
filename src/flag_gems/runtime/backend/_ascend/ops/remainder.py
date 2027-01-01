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

"""Ascend integer ``remainder`` / ``remainder_``.

The shared kernels lower ``a % b`` through the vector remainder, which on
Ascend is both slow (0.05-0.07x of ATen for int32 on the core shapes) and,
for 32-bit dividends, rounds the quotient near integer boundaries, so the
result is off by one divisor.  This override computes the floored remainder
on contiguous same-shape integer tensors with a persistent grid-stride
kernel (grid capped at the vector-core count, 4096-element tile) and repairs
the quotient with one residual step, matching ATen exactly.  Scalar operands
are wrapped to the tensor dtype on the host, as ATen does, and broadcast /
non-contiguous / floating-point / gradient calls fall back to the shared
implementation.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.remainder import RemainderFunction as _GenericRemainderFunction
from flag_gems.ops.remainder import remainder as _generic_remainder
from flag_gems.ops.remainder import remainder_ as _generic_remainder_
from flag_gems.ops.remainder import remainder_backward as _generic_remainder_backward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.scalar_utils import wrap_scalar_to_dtype

logger = logging.getLogger(__name__)

_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32)
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_GRID = 65535
_TILE = 4096


def _vector_cores(device):
    try:
        properties = triton.runtime.driver.active.utils.get_device_properties(
            device.index
        )
        cores = int(properties.get("num_vectorcore") or 0)
        if cores > 0:
            return cores
    except Exception:
        pass
    return 32


@triton.jit
def _remainder_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    scalar_a,
    scalar_b,
    BLOCK: tl.constexpr,
    SCALAR_A: tl.constexpr,
    SCALAR_B: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start.to(tl.int64) + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        if SCALAR_A:
            a = tl.full([BLOCK], scalar_a, tl.int32)
        else:
            a = tl.load(a_ptr + offsets, mask=mask, other=1).to(tl.int32)
        if SCALAR_B:
            b = tl.full([BLOCK], scalar_b, tl.int32)
        else:
            b = tl.load(b_ptr + offsets, mask=mask, other=1).to(tl.int32)
        # Vector integer division can round the quotient near an integer
        # boundary; one residual correction restores floor semantics.
        q = a // b
        q += (a - q * b) // b
        r = a - q * b
        r = tl.where((r != 0) & ((r < 0) ^ (b < 0)), r + b, r)
        tl.store(out_ptr + offsets, r.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _remainder_backward_kernel(
    grad_ptr, x_ptr, y_ptr, dy_ptr, n_elements, BLOCK: tl.constexpr
):
    # d(other) = -grad_output * floor(x / y), where the quotient is rounded
    # to the input dtype at the quotient boundary (ATen's per-op rounding).
    # grad_self is the grad_output tensor itself, so only one output is
    # written.
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start.to(tl.int64) + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0)
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        y = tl.load(y_ptr + offsets, mask=mask, other=1.0)
        ratio = x / y
        q = tl.floor(ratio).to(x.dtype)
        # remainder(inf, y) is NaN, so its gradient quotient is NaN too.
        q = tl.where(tl.abs(x) == float("inf"), float("nan"), q)
        tl.store(dy_ptr + offsets, -(grad * q).to(dy_ptr.dtype.element_ty), mask=mask)


def _wrap_scalar(scalar, dtype):
    """Return the wrapped integer scalar as int32, or None if not eligible."""
    if isinstance(scalar, bool) or not isinstance(scalar, int):
        return None
    wrapped = wrap_scalar_to_dtype(scalar, dtype)
    if wrapped < -(2**31) or wrapped >= 2**31:
        return None
    return wrapped


def _base_eligible(t):
    return (
        isinstance(t, torch.Tensor)
        and t.device.type == "npu"
        and t.dtype in _INT_DTYPES
        and t.is_contiguous()
        and t.numel() < 2**31 - _TILE
        and not (torch.is_grad_enabled() and t.requires_grad)
    )


def _tensor_tensor_ok(a, b):
    return (
        _base_eligible(a)
        and isinstance(b, torch.Tensor)
        and b.device == a.device
        and b.dtype == a.dtype
        and b.shape == a.shape
        and b.is_contiguous()
        and not (torch.is_grad_enabled() and b.requires_grad)
    )


def _launch(a, b, out, scalar_a=None, scalar_b=None):
    n = a.numel()
    if n == 0:
        return
    cores = _vector_cores(a.device)
    block = min(_TILE, max(256, 1 << max(0, (n - 1).bit_length())))
    grid = min(triton.cdiv(n, block), cores, _MAX_GRID)
    with torch_device_fn.device(a.device):
        _remainder_kernel[(grid,)](
            a,
            a if scalar_b is not None else b,
            out,
            n,
            0 if scalar_a is None else scalar_a,
            0 if scalar_b is None else scalar_b,
            BLOCK=block,
            SCALAR_A=scalar_a is not None,
            SCALAR_B=scalar_b is not None,
        )


def _prepare(A, B):
    """Return (a, b, scalar_a, scalar_b) for the fast path, else None."""
    if torch.is_tensor(A):
        if not _base_eligible(A):
            return None
        if torch.is_tensor(B):
            if not _tensor_tensor_ok(A, B):
                return None
            return A, B, None, None
        scalar_b = _wrap_scalar(B, A.dtype)
        if scalar_b is None:
            return None
        return A, A, None, scalar_b
    if torch.is_tensor(B) and _base_eligible(B):
        scalar_a = _wrap_scalar(A, B.dtype)
        if scalar_a is None:
            return None
        return B, B, scalar_a, None
    return None


class _AscendRemainderFunction(_GenericRemainderFunction):
    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.other_is_tensor:
            return grad_output if ctx.needs_input_grad[0] else None, None
        self, other = ctx.saved_tensors
        if not ctx.needs_input_grad[1]:
            return grad_output if ctx.needs_input_grad[0] else None, None
        grad_self, grad_other = remainder_backward(grad_output, self, other)
        return (
            grad_self if ctx.needs_input_grad[0] else None,
            grad_other,
        )


def remainder(A, B):
    logger.debug("GEMS_ASCEND REMAINDER")
    if (
        torch.is_grad_enabled()
        and isinstance(A, torch.Tensor)
        and (A.requires_grad or (isinstance(B, torch.Tensor) and B.requires_grad))
    ):
        return _AscendRemainderFunction.apply(A, B)
    prepared = _prepare(A, B)
    if prepared is not None:
        a, b, scalar_a, scalar_b = prepared
        out = torch.empty_like(a)
        _launch(a, b, out, scalar_a=scalar_a, scalar_b=scalar_b)
        return out
    return _generic_remainder(A, B)


def remainder_backward(grad_output, self, other):
    logger.debug("GEMS_ASCEND REMAINDER_BACKWARD")
    if (
        torch.is_tensor(grad_output)
        and torch.is_tensor(self)
        and torch.is_tensor(other)
        and grad_output.device.type == "npu"
        and grad_output.dtype in _FLOAT_DTYPES
        and grad_output.dtype == self.dtype == other.dtype
        and grad_output.shape == self.shape == other.shape
        and grad_output.is_contiguous()
        and self.is_contiguous()
        and other.is_contiguous()
        and self.numel() < 2**31 - _TILE
    ):
        n = self.numel()
        grad_self = grad_output
        grad_other = torch.empty_like(other)
        if n:
            cores = _vector_cores(self.device)
            block = min(_TILE, max(256, 1 << max(0, (n - 1).bit_length())))
            grid = min(triton.cdiv(n, block), cores, _MAX_GRID)
            with torch_device_fn.device(self.device):
                _remainder_backward_kernel[(grid,)](
                    grad_output, self, other, grad_other, n, BLOCK=block
                )
        return grad_self, grad_other
    return _generic_remainder_backward(grad_output, self, other)


def remainder_(A, B):
    logger.debug("GEMS_ASCEND REMAINDER_")
    if torch.is_tensor(A) and _base_eligible(A):
        if torch.is_tensor(B):
            if _tensor_tensor_ok(A, B):
                _launch(A, B, A)
                return A
        else:
            scalar_b = _wrap_scalar(B, A.dtype)
            if scalar_b is not None:
                _launch(A, A, A, scalar_b=scalar_b)
                return A
    return _generic_remainder_(A, B)
