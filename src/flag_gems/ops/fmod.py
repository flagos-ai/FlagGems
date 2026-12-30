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
import re
from importlib.metadata import PackageNotFoundError, version

import torch
import triton
import triton.language as tl

from flag_gems.ops.sum import sum as gems_sum
from flag_gems.ops.sum import sum_dim
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.scalar_promotion import (
    FP8_STORAGE_DTYPES,
    cast_operand,
    kernel_dtype,
    narrow_ascend_weak_fp64_tensors,
    pointwise_output,
    promoted_dtypes,
    scalar_payload,
)
from flag_gems.utils.triton_lang_extension import fmod as _fmod
from flag_gems.utils.triton_lang_extension import trunc as _trunc

logger = logging.getLogger(__name__)


def _musa_fmod_uses_wide_scalar():
    # torch_musa 2.9.1 stopped rounding vector scalars to the storage dtype.
    try:
        release = re.match(r"(\d+)\.(\d+)\.(\d+)", version("torch-musa"))
    except PackageNotFoundError:
        return False
    return release is not None and tuple(map(int, release.groups())) >= (2, 9, 1)


_MUSA_FMOD_WIDE_SCALAR = _musa_fmod_uses_wide_scalar()


@pointwise_dynamic(
    is_tensor=[True, True, False],
    dtypes=[None, None, tl.constexpr],
    promotion_methods=[(0, 1, "DEFAULT")],
)
@triton.jit
def fmod_func(x, y, DTYPE: tl.constexpr):
    # fmod converts operands to the common dtype before evaluating opmath.
    x = x.to(DTYPE)
    y = y.to(DTYPE)
    if DTYPE.is_int():
        return x % y
    elif DTYPE == tl.float64:
        return _fmod(x, y)
    else:
        return _fmod(x.to(tl.float32), y.to(tl.float32))


@pointwise_dynamic(
    is_tensor=[True, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "DEFAULT")],
)
@triton.jit
def fmod_func_tensor_scalar(x, y, DTYPE: tl.constexpr, Y_BITS: tl.constexpr):
    x = x.to(DTYPE)
    y = cast_operand(y, DTYPE, Y_BITS)
    if DTYPE.is_int():
        return x % y
    elif DTYPE == tl.float64:
        return _fmod(x, y)
    else:
        return _fmod(x.to(tl.float32), y.to(tl.float32))


def _fmod_impl(A, B, out=None):
    tensor_rhs = isinstance(B, torch.Tensor)
    _, result = promoted_dtypes(A, B, allow_fp8_storage=tensor_rhs)
    # A mixed bool/numeric call can promote to a supported numeric dtype.
    if result == torch.bool:
        raise NotImplementedError("fmod is not implemented for Bool")
    output = pointwise_output((A, B), result, out)
    if tensor_rhs:
        if A.device.type == "npu" and (
            A.dtype == torch.float64 or B.dtype == torch.float64
        ):
            A, B = narrow_ascend_weak_fp64_tensors(A, B, result)
        # FP8 is a storage dtype. Evaluate in FP32 and use the FP8 output.
        compute = tl.float32 if result in FP8_STORAGE_DTYPES else kernel_dtype(result)
        if (
            A.device.type == "npu"
            and result == output.dtype == torch.float16
            and A.dtype != B.dtype
            and A.dtype != torch.float64
            and B.dtype != torch.float64
        ):
            from flag_gems.runtime.backend._ascend.fmod_fp32 import fmod_low_tensor

            return fmod_low_tensor(A, B, compute, out0=output)
        if result == output.dtype == torch.float64 and A.device.type == "npu":
            from flag_gems.runtime.backend._ascend.fmod_fp64 import (
                SIGNED_FP64_SOURCE_DTYPES,
                tensor_forward,
            )

            if (A.dtype == torch.float64 or A.dtype in SIGNED_FP64_SOURCE_DTYPES) and (
                B.dtype == torch.float64 or B.dtype in SIGNED_FP64_SOURCE_DTYPES
            ):
                return tensor_forward(A, B, output)
        return fmod_func(A, B, compute, out0=output)
    if result == output.dtype == torch.float64 and A.device.type == "npu":
        from flag_gems.runtime.backend._ascend.fmod_fp64 import (
            SIGNED_FP64_SOURCE_DTYPES,
            scalar_forward,
        )

        if A.dtype == torch.float64 or A.dtype in SIGNED_FP64_SOURCE_DTYPES:
            return scalar_forward(A, B, output)
    scalar_dtype = result
    # Older MUSA uses a wide scalar for the singleton kernel only.
    if (
        A.device.type == "musa"
        and result in (torch.float16, torch.bfloat16)
        and (_MUSA_FMOD_WIDE_SCALAR or A.numel() == 1)
    ):
        scalar_dtype = torch.float32
    # Scalar overloads use wrapped-number semantics.  Narrow floating
    # divisors are rounded to the promoted storage dtype before the kernel
    # widens them for arithmetic (for example BF16 -0.999 becomes -1.0).
    scalar_round_dtype = output.dtype if out is not None else result
    if scalar_round_dtype in (torch.float16, torch.bfloat16):
        B = torch.tensor(B, dtype=scalar_round_dtype).item()
    scalar, is_bits = scalar_payload(B, scalar_dtype)
    return fmod_func_tensor_scalar(
        A, scalar, kernel_dtype(scalar_dtype), is_bits, out0=output
    )


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def fmod_other_grad(grad, x, y):
    # ATen rounds division to the forward result dtype before truncating.
    quotient = _trunc(
        (x.to(tl.float32) / y.to(tl.float32)).to(grad.dtype).to(tl.float32)
    )
    return -grad.to(tl.float32) * quotient


def _sum_to_shape(value, shape):
    # An empty broadcast can originate from a size-one input; reducing its
    # empty gradient must produce initialized zeros for that input.
    if tuple(value.shape) == tuple(shape):
        return value
    if value.numel() == 0:
        return torch.zeros(shape, dtype=value.dtype, device=value.device)
    # Match native half/bfloat16 reductions by accumulating in float32 and
    # rounding only after the complete broadcast reduction.
    original_dtype = value.dtype
    if value.dtype in (torch.float16, torch.bfloat16):
        value = value.to(torch.float32)
    # Reduce leading broadcast dimensions first, then retained singleton axes.
    while value.ndim > len(shape):
        if value.ndim == 1:
            value = gems_sum(value)
        else:
            value = sum_dim(value, dim=[0], keepdim=False)
    for axis, size in enumerate(shape):
        if size == 1 and value.shape[axis] != 1:
            value = sum_dim(value, dim=[axis], keepdim=True)
    return value.to(original_dtype)


class _FmodTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return _fmod_impl(x, y)

    @staticmethod
    def backward(ctx, grad):
        x, y = ctx.saved_tensors
        grad_x = _sum_to_shape(grad, x.shape) if ctx.needs_input_grad[0] else None
        grad_y = None
        if ctx.needs_input_grad[1]:
            if grad.numel() == 0:
                grad_y = torch.zeros_like(y)
            else:
                grad_y = _sum_to_shape(fmod_other_grad(grad, x, y), y.shape)
                if grad_y.dtype != y.dtype:
                    grad_y = grad_y.to(y.dtype)
        return grad_x, grad_y


class _FmodScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        return _fmod_impl(x, y)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def fmod_tensor(A, B):
    logger.debug("GEMS FMOD_TENSOR")
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return _FmodTensor.apply(A, B)
    return _fmod_impl(A, B)


def fmod_scalar(A, B):
    logger.debug("GEMS FMOD_SCALAR")
    if torch.is_grad_enabled() and A.requires_grad:
        return _FmodScalar.apply(A, B)
    return _fmod_impl(A, B)


def fmod_tensor_(A, B):
    logger.debug("GEMS FMOD_TENSOR_")
    return _fmod_impl(A, B, A)


def fmod_scalar_(A, B):
    logger.debug("GEMS FMOD_SCALAR_")
    return _fmod_impl(A, B, A)
