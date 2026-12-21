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
import numbers

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.float64_scalar import double_from_bits, kernel_numbers
from flag_gems.utils.pointwise_dynamic import ComplexMode
from flag_gems.utils.triton_lang_extension import div_rn, fmod, trunc

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, True, True],
    num_outputs=2,
    promotion_methods=[
        (0, 1, 2, 3, "INT_TO_FLOAT"),
        (0, 1, 2, 3, "INT_TO_FLOAT"),
    ],
)
@triton.jit
def div_complex_kernel(ar, ai, br, bi):
    # Smith's method: avoid overflow by dividing by the larger component
    abs_br = tl.abs(br)
    abs_bi = tl.abs(bi)
    use_br = abs_br >= abs_bi

    # When |br| >= |bi|: ratio = bi/br, denom = br + bi*ratio
    ratio1 = tl.where(br == 0, 0.0, bi / br)
    denom1 = br + bi * ratio1
    real1 = (ar + ai * ratio1) / denom1
    imag1 = (ai - ar * ratio1) / denom1

    # When |bi| > |br|: ratio = br/bi, denom = bi + br*ratio
    ratio2 = tl.where(bi == 0, 0.0, br / bi)
    denom2 = bi + br * ratio2
    real2 = (ar * ratio2 + ai) / denom2
    imag2 = (ai * ratio2 - ar) / denom2

    real = tl.where(use_br, real1, real2)
    imag = tl.where(use_br, imag1, imag2)
    return real, imag


@pointwise_dynamic(promotion_methods=[(0, 1, "INT_TO_FLOAT")])
@triton.jit
def true_div_func(x, y):
    return x / y


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "INT_TO_FLOAT")])
@triton.jit
def true_div_func_tensor_scalar(x, y):
    if x.dtype == tl.float64:
        y = double_from_bits(y)
    return x / y


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "INT_TO_FLOAT")])
@triton.jit
def true_div_func_scalar_tensor(x, y):
    if y.dtype == tl.float64:
        x = double_from_bits(x)
    return x / y


# Register complex support
true_div_func.register_complex(mode=ComplexMode.CROSS, cross_kernel=div_complex_kernel)
true_div_func_tensor_scalar.register_complex(
    mode=ComplexMode.CROSS, tensorize_scalars=True, fallback_target=true_div_func
)
true_div_func_scalar_tensor.register_complex(
    mode=ComplexMode.CROSS, tensorize_scalars=True, fallback_target=true_div_func
)


def true_divide(A, B):
    logger.debug("GEMS TRUE_DIVIDE")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        return true_div_func(A, B)
    elif isinstance(A, torch.Tensor):
        return true_div_func_tensor_scalar(A, *kernel_numbers(A.dtype, B))
    elif isinstance(B, torch.Tensor):
        return true_div_func_scalar_tensor(*kernel_numbers(B.dtype, A), B)
    else:
        # Both scalar
        return torch.tensor(A / B)


def true_divide_out(A, B, out):
    logger.debug("GEMS TRUE_DIVIDE_OUT")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        return true_div_func(A, B, out0=out)
    elif isinstance(A, torch.Tensor):
        return true_div_func_tensor_scalar(A, *kernel_numbers(A.dtype, B), out0=out)
    elif isinstance(B, torch.Tensor):
        return true_div_func_scalar_tensor(*kernel_numbers(B.dtype, A), B, out0=out)
    else:
        # Both scalar
        return torch.tensor(A / B) if out is None else out.fill_(A / B)


def true_divide_(A, B):
    logger.debug("GEMS TRUE_DIVIDE_")
    if isinstance(B, torch.Tensor):
        return true_div_func(A, B, out0=A)
    else:
        return true_div_func_tensor_scalar(A, *kernel_numbers(A.dtype, B), out0=A)


@triton.jit
def _trunc_div(x, y, NARROW: tl.constexpr):
    # IEEE 754 division (div_rn) then trunc, matching PyTorch's trunc_divide
    # semantics.  div_rz (RTZ) and Triton's default f32 `/` (fdiv.approx) both
    # give wrong results when the exact quotient falls just below an integer
    # boundary.  div_rn exists for float32 and float64 only: the smaller types
    # are computed in float32, float64 keeps its digits.
    compute: tl.constexpr = (
        tl.float64 if (x.dtype == tl.float64) | (y.dtype == tl.float64) else tl.float32
    )
    quotient = div_rn(x.to(compute), y.to(compute))
    if NARROW and x.dtype != compute:
        # The quotient of two tensors of a smaller type is rounded to the type
        # before it is truncated, as the CPU and CUDA kernels of ATen do.
        quotient = quotient.to(x.dtype).to(compute)
    return trunc(quotient)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_func(x, y):
    return _trunc_div(x, y, True)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_func_tensor_scalar(x, y):
    if x.dtype == tl.float64:
        y = double_from_bits(y)
    # A number next to the tensor is not rounded to the type of the tensor
    # before the division, as in ATen.
    return _trunc_div(x, y, False)


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_func_scalar_tensor(x, y):
    if y.dtype == tl.float64:
        x = double_from_bits(x)
    return _trunc_div(x, y, False)


# Integer truncation division: Triton's // on integers is C-style (truncates toward zero)
@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_int_func(x, y):
    return x // y


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_int_func_tensor_scalar(x, y):
    return x // y


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_int_func_scalar_tensor(x, y):
    return x // y


def trunc_divide(A, B):
    logger.debug("GEMS TRUNC_DIVIDE")
    # Integer types: use dedicated int kernels (Triton // is C-style truncation)
    if isinstance(A, torch.Tensor) and not A.is_floating_point():
        if isinstance(B, torch.Tensor):
            return trunc_div_int_func(A, B)
        else:
            return trunc_div_int_func_tensor_scalar(A, B)
    if isinstance(B, torch.Tensor) and not B.is_floating_point():
        return trunc_div_int_func_scalar_tensor(A, B)
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        return trunc_div_func(A, B)
    elif isinstance(A, torch.Tensor):
        return trunc_div_func_tensor_scalar(A, *kernel_numbers(A.dtype, B))
    elif isinstance(B, torch.Tensor):
        return trunc_div_func_scalar_tensor(*kernel_numbers(B.dtype, A), B)
    else:
        return _trunc_divide_scalars(A, B)


def _trunc_divide_scalars(A, B):
    """Both operands are Python/NumPy scalars: mirror aten's wrapped-number
    semantics for ``div(..., rounding_mode="trunc")``.

    A plain ``A / B`` is wrong twice over: it does not truncate, and it turns
    int inputs into a float result. aten promotes two int scalars to int64 and
    truncates toward zero; any float operand promotes to the default float
    dtype. Bool operands are rejected, and int division by zero raises, as they
    do in aten.
    """
    if isinstance(A, bool) or isinstance(B, bool):
        raise NotImplementedError("\"div_trunc_cpu\" not implemented for 'Bool'")
    if isinstance(A, numbers.Integral) and isinstance(B, numbers.Integral):
        if B == 0:
            raise RuntimeError("ZeroDivisionError")
        # int() before abs() so huge NumPy ints cannot overflow the negation
        quot = abs(int(A)) // abs(int(B))
        return torch.tensor(-quot if (A < 0) != (B < 0) else quot)
    # At least one float operand: compute in the default float dtype so inf/nan
    # and the sign of zero come out exactly as torch produces them.
    a = torch.tensor(float(A), dtype=torch.get_default_dtype())
    b = torch.tensor(float(B), dtype=torch.get_default_dtype())
    return torch.trunc(a / b)


def trunc_divide_(A, B):
    logger.debug("GEMS TRUNC_DIVIDE_")
    # Integer types: use dedicated int kernels (Triton // is C-style truncation)
    if not A.is_floating_point():
        if isinstance(B, torch.Tensor):
            return trunc_div_int_func(A, B, out0=A)
        else:
            return trunc_div_int_func_tensor_scalar(A, B, out0=A)
    if isinstance(B, torch.Tensor):
        return trunc_div_func(A, B, out0=A)
    else:
        return trunc_div_func_tensor_scalar(A, *kernel_numbers(A.dtype, B), out0=A)


@triton.jit
def _int_floordiv(x, y):
    # TODO: request Triton to add an integer remainder builtin
    # The semantic of Triton floordiv differs from Pytorch/Numpy
    # Triton floordiv equates to
    #     (x - np.fmod(x, y)) / y
    # whereas Pytorch floordiv is
    #     (x - np.remainder(x, y)) y
    # The results show a one off difference when
    #     C1) x and y have opposite signs
    # and C2) x is not multiples of y.
    # Apart from the above, there's an erroneous case x // 0 returns -1
    # whereas in Pytorch x // 0 returns -1 if x >=0 and -2 if x < 0
    # but this special case is coalesced into the c1 and c2 check so
    # there's extra handling.
    bits: tl.constexpr = x.dtype.primitive_bitwidth
    if bits == 64:
        # 64-bit division by zero already matches ATen's CUDA reference on
        # this hardware; keep the original formula.
        r = x % y
        c1 = r != 0
        c2 = (x < 0) ^ (y < 0)
        return tl.where(c1 & c2, x // y - 1, x // y)
    # Guard the divisor before the modulo/division. Dividing by zero is
    # undefined in Triton and on Iluvatar int16 it produces wrong results
    # (and poisons the subsequent tl.where), so zero-divisor lanes divide by
    # 1 and are replaced with Pytorch's result afterwards.
    is_zero = y == 0
    y_safe = tl.where(is_zero, 1, y)
    r = x % y_safe
    c1 = r != 0
    c2 = (x < 0) ^ (y_safe < 0)
    q = tl.where(c1 & c2, x // y_safe - 1, x // y_safe)
    # Match ATen CUDA floor_divide for a zero divisor. int16/int32 return -1
    # if x >= 0 else -2; int8/uint8 return 0 when x == 0 and -1 otherwise.
    if bits == 8:
        zero_div = tl.where(x == 0, 0, -1)
    else:
        zero_div = tl.where(x < 0, -2, -1)
    return tl.where(is_zero, zero_div.to(q.dtype), q)


# TO be consistent with python, numpy and torch, we have to implement it in the
# following way.
# CPython
# https://github.com/python/cpython/blob/ace008c531dd685a30c1dd68f9b5ba35f20171cf/Objects/floatobject.c#L636
# numpy
# https://github.com/numpy/numpy/blob/a4ad142aa1282a77bbb05acd706cb57c9cc29846/numpy/_core/src/npymath/npy_math_internal.h.src#L532
# torch
# https://github.com/pytorch/pytorch/blob/d6d9183456cd07ca0b361a194b98c2fb196e7c36/c10/util/generic_math.h#L23
@triton.jit
def _float_floordiv(x, y):
    # fmod and div_rn exist for float32 and float64 only: the smaller types are
    # computed in float32, float64 keeps its digits.
    orig_dtype = x.dtype
    compute_dtype: tl.constexpr = (
        tl.float64 if (x.dtype == tl.float64) | (y.dtype == tl.float64) else tl.float32
    )
    x_c = x.to(compute_dtype)
    y_c = y.to(compute_dtype)

    # NOTE: fmod's sign is the same as the dividend
    remainder = fmod(x_c, y_c)
    imperfect = remainder != 0.0
    different_sign = (x_c < 0) ^ (y_c < 0)

    # NOTE: we have to use div_rn explicitly here
    q = div_rn(x_c - remainder, y_c)
    q = tl.where(imperfect & different_sign, q - 1, q)

    floor_q = tl.math.floor(q)
    c = q - floor_q > 0.5
    floor_q = tl.where(c, floor_q + 1.0, floor_q)

    q_is_zeros = q == 0.0
    floor_q = tl.where(q_is_zeros, tl.where(different_sign, -0.0, 0.0), floor_q)

    is_div_by_zero = y_c == 0.0
    float_division = x_c / y_c
    out = tl.where(is_div_by_zero, float_division, floor_q)
    return out.to(orig_dtype)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def floor_div_func(x, y):
    if x.type.scalar.is_int() & y.type.scalar.is_int():
        return _int_floordiv(x, y)
    else:
        return _float_floordiv(x, y)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def floor_div_func_tensor_scalar(x, y):
    if x.dtype == tl.float64:
        y = double_from_bits(y)
    if x.type.scalar.is_int() & y.type.scalar.is_int():
        return _int_floordiv(x, y)
    else:
        return _float_floordiv(x, y)


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def floor_div_func_scalar_tensor(x, y):
    if y.dtype == tl.float64:
        x = double_from_bits(x)
    if x.type.scalar.is_int() & y.type.scalar.is_int():
        return _int_floordiv(x, y)
    else:
        return _float_floordiv(x, y)


def floor_divide(A, B):
    logger.debug("GEMS FLOOR_DIVIDE")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        return floor_div_func(A, B)
    elif isinstance(A, torch.Tensor):
        return floor_div_func_tensor_scalar(A, *kernel_numbers(A.dtype, B))
    elif isinstance(B, torch.Tensor):
        return floor_div_func_scalar_tensor(*kernel_numbers(B.dtype, A), B)
    else:
        # Both scalar
        return torch.tensor(A // B)


def floor_divide_(A, B):
    logger.debug("GEMS FLOOR_DIVIDE_")
    if isinstance(B, torch.Tensor):
        return floor_div_func(A, B, out0=A)
    else:
        return floor_div_func_tensor_scalar(A, *kernel_numbers(A.dtype, B), out0=A)


def div_mode(A, B, rounding_mode=None):
    logger.debug("GEMS DIV_MODE")
    if rounding_mode is None:
        return true_divide(A, B)
    elif rounding_mode == "trunc":
        return trunc_divide(A, B)
    elif rounding_mode == "floor":
        return floor_divide(A, B)
    else:
        msg = f"div expected rounding_mode to be one of None, 'trunc', or 'floor' but found {rounding_mode}."
        raise ValueError(msg)


def div_mode_(A, B, rounding_mode=None):
    logger.debug("GEMS DIV_MODE_")
    if rounding_mode is None:
        return true_divide_(A, B)
    elif rounding_mode == "trunc":
        return trunc_divide_(A, B)
    elif rounding_mode == "floor":
        return floor_divide_(A, B)
    else:
        msg = f"div expected rounding_mode to be one of None, 'trunc', or 'floor' but found {rounding_mode}."
        raise ValueError(msg)
