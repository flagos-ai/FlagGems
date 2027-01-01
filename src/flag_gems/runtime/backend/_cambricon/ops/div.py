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

import torch
import triton
import triton.language as tl

from flag_gems.utils import tl_extra_shim

from ..utils.pointwise_dynamic import ComplexMode, pointwise_dynamic

logger = logging.getLogger(__name__)
div_rn = tl_extra_shim.div_rn
div_rz = tl_extra_shim.div_rz
fmod = tl_extra_shim.fmod
trunc = tl_extra_shim.trunc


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
    # Promote to fp32 for intermediate calculations to avoid fp16 precision loss
    ar_f = ar.to(tl.float32)
    ai_f = ai.to(tl.float32)
    br_f = br.to(tl.float32)
    bi_f = bi.to(tl.float32)

    abs_br = tl.abs(br_f)
    abs_bi = tl.abs(bi_f)
    use_br = abs_br >= abs_bi

    # When |br| >= |bi|: ratio = bi/br, denom = br + bi*ratio
    ratio1 = tl.where(br_f == 0, 0.0, bi_f / br_f)
    denom1 = br_f + bi_f * ratio1
    real1 = (ar_f + ai_f * ratio1) / denom1
    imag1 = (ai_f - ar_f * ratio1) / denom1

    # When |bi| > |br|: ratio = br/bi, denom = bi + br*ratio
    ratio2 = tl.where(bi_f == 0, 0.0, br_f / bi_f)
    denom2 = bi_f + br_f * ratio2
    real2 = (ar_f * ratio2 + ai_f) / denom2
    imag2 = (ai_f * ratio2 - ar_f) / denom2

    real = tl.where(use_br, real1, real2)
    imag = tl.where(use_br, imag1, imag2)

    # Cast back to original dtype
    return real.to(ar.dtype), imag.to(ar.dtype)


@pointwise_dynamic(
    is_tensor=[True, True, False], promotion_methods=[(0, 1, "INT_TO_FLOAT")]
)
@triton.jit
def true_div_func(x, y, inplace):
    return x / y


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, 1, "INT_TO_FLOAT")]
)
@triton.jit
def true_div_func_tensor_scalar(x, y, inplace):
    if x.dtype.is_floating():
        return x / y.to(x.dtype)
    else:
        return x.to(tl.float32) / y.to(tl.float32)


@pointwise_dynamic(
    is_tensor=[False, True, False], promotion_methods=[(0, 1, "INT_TO_FLOAT")]
)
@triton.jit
def true_div_func_scalar_tensor(x, y, inplace):
    if y.dtype.is_floating():
        return x.to(y.dtype) / y
    else:
        return x.to(tl.float32) / y.to(tl.float32)


# Register complex support
true_div_func.register_complex(mode=ComplexMode.CROSS, cross_kernel=div_complex_kernel)
true_div_func_tensor_scalar.register_complex(
    mode=ComplexMode.CROSS, tensorize_scalars=True, fallback_target=true_div_func
)
true_div_func_scalar_tensor.register_complex(
    mode=ComplexMode.CROSS, tensorize_scalars=True, fallback_target=true_div_func
)


def true_divide(A, B):
    logger.debug("GEMS_CAMBRICON TRUE_DIVIDE")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if A.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            A = A.float()
        if B.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            B = B.float()
        return true_div_func(A, B, False)
    elif isinstance(A, torch.Tensor):
        if A.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            A = A.float()
        return true_div_func_tensor_scalar(A, B, False)
    elif isinstance(B, torch.Tensor):
        return true_div_func_scalar_tensor(A, B, False)
    else:
        # Both scalar
        return torch.tensor(A / B)


def true_divide_out(A, B, out):
    logger.debug("GEMS_CAMBRICON TRUE_DIVIDE_OUT")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        return true_div_func(A, B, False, out0=out)
    elif isinstance(A, torch.Tensor):
        return true_div_func_tensor_scalar(A, B, False, out0=out)
    elif isinstance(B, torch.Tensor):
        return true_div_func_scalar_tensor(A, B, False, out0=out)
    else:
        # Both scalar
        return torch.tensor(A / B) if out is None else out.fill_(A / B)


def true_divide_(A, B):
    logger.debug("GEMS_CAMBRICON TRUE_DIVIDE_")
    if not isinstance(B, torch.Tensor) and A.dtype in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ):
        return A.copy_(true_divide(A.float(), B))
    if isinstance(B, torch.Tensor):
        return true_div_func(A, B, True, out0=A)
    else:
        return true_div_func_tensor_scalar(A, B, True, out0=A)


@pointwise_dynamic(is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_func(x, y, inplace):
    if x.dtype.is_int() or y.dtype.is_int() or x.dtype != y.dtype:
        return trunc(div_rn(x.to(tl.float32), y.to(tl.float32)))
    else:
        return trunc(div_rn(x, y))


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def trunc_div_func_tensor_scalar(x, y, inplace):
    if x.dtype.is_int():
        return trunc(div_rn(x.to(tl.float32), y.to(tl.float32)))
    else:
        return trunc(div_rn(x, tl.cast(y, x.dtype)))


@pointwise_dynamic(
    is_tensor=[False, True, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def trunc_div_func_scalar_tensor(x, y, inplace):
    if y.dtype.is_int():
        return trunc(div_rn(x.to(tl.float32), y.to(tl.float32)))
    else:
        return trunc(div_rn(tl.cast(x, y.dtype), y))


# Integer truncation division: Triton's // on integers is C-style (truncates toward zero)
@pointwise_dynamic(is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_int_func(x, y, inplace):
    return x // y


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def trunc_div_int_func_tensor_scalar(x, y, inplace):
    return x // y


@pointwise_dynamic(
    is_tensor=[False, True, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def trunc_div_int_func_scalar_tensor(x, y, inplace):
    return x // y


def trunc_divide(A, B):
    logger.debug("GEMS_CAMBRICON TRUNC_DIVIDE")
    floating = torch.result_type(A, B).is_floating_point
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if floating:
            return trunc_div_func(A, B, False)
        return trunc_div_int_func(A, B, False)
    if isinstance(A, torch.Tensor):
        if floating:
            return trunc_div_func_tensor_scalar(A, B, False)
        return trunc_div_int_func_tensor_scalar(A, B, False)
    if isinstance(B, torch.Tensor):
        if floating:
            return trunc_div_func_scalar_tensor(A, B, False)
        return trunc_div_int_func_scalar_tensor(A, B, False)
    return torch.tensor(A // B)


def trunc_divide_(A, B):
    logger.debug("GEMS_CAMBRICON TRUNC_DIVIDE_")
    # Integer types: use dedicated int kernels (Triton // is C-style truncation)
    if not A.is_floating_point():
        if isinstance(B, torch.Tensor):
            return trunc_div_int_func(A, B, True, out0=A)
        else:
            return trunc_div_int_func_tensor_scalar(A, B, True, out0=A)
    if isinstance(B, torch.Tensor):
        return trunc_div_func(A, B, True, out0=A)
    else:
        return trunc_div_func_tensor_scalar(A, B, True, out0=A)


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
    r = x % y
    c1 = r != 0
    c2 = (x < 0) ^ (y < 0)
    c3 = (x < 0) & (y == 0)
    c = c1 & c2
    if x.dtype == tl.int16 and y.dtype == tl.int16:
        return (x.to(tl.int32) // y.to(tl.int32)).cast(tl.int16) - c - c3
    return x // y - c - c3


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
    # Cast to float32 for fmod/div_rn which only support fp32/fp64 on CUDA
    orig_dtype = x.dtype
    x_fp32 = x.to(tl.float32)
    y_fp32 = y.to(tl.float32)

    # NOTE: fmod's sign is the same as the dividend
    remainder = fmod(x_fp32, y_fp32)
    imperfect = remainder != 0.0
    different_sign = (x_fp32 < 0) ^ (y_fp32 < 0)

    # NOTE: we have to use div_rn explicitly here
    q = div_rn(x_fp32 - remainder, y_fp32)
    q = tl.where(imperfect & different_sign, q - 1, q)

    floor_q = tl.math.floor(q)
    c = q - floor_q > 0.5
    floor_q = tl.where(c, floor_q + 1.0, floor_q)

    q_is_zeros = q == 0.0
    floor_q = tl.where(q_is_zeros, tl.where(different_sign, -0.0, 0.0), floor_q)

    is_div_by_zero = y_fp32 == 0.0
    float_division = x_fp32 / y_fp32
    out = tl.where(is_div_by_zero, float_division, floor_q)
    return out.to(orig_dtype)


@pointwise_dynamic(is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def floor_div_func(x, y, inplace):
    if x.type.scalar.is_int() & y.type.scalar.is_int():
        return _int_floordiv(x, y)
    else:
        return _float_floordiv(x, y)


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def floor_div_func_tensor_scalar(x, y, inplace):
    if x.type.scalar.is_int() & y.type.scalar.is_int():
        return _int_floordiv(x, y)
    else:
        return _float_floordiv(x, y)


@pointwise_dynamic(
    is_tensor=[False, True, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def floor_div_func_scalar_tensor(x, y, inplace):
    if x.type.scalar.is_int() & y.type.scalar.is_int():
        return _int_floordiv(x, y)
    else:
        return _float_floordiv(x, y)


def floor_divide(A, B):
    logger.debug("GEMS_CAMBRICON FLOOR_DIVIDE")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        return floor_div_func(A, B, False)
    elif isinstance(A, torch.Tensor):
        return floor_div_func_tensor_scalar(A, B, False)
    elif isinstance(B, torch.Tensor):
        return floor_div_func_scalar_tensor(A, B, False)
    else:
        # Both scalar
        return torch.tensor(A // B)


def floor_divide_(A, B):
    logger.debug("GEMS_CAMBRICON FLOOR_DIVIDE_")
    if isinstance(B, torch.Tensor):
        return floor_div_func(A, B, True, out0=A)
    else:
        return floor_div_func_tensor_scalar(A, B, True, out0=A)


def div_mode(A, B, rounding_mode=None):
    logger.debug("GEMS_CAMBRICON DIV_MODE")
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
    logger.debug("GEMS_CAMBRICON DIV_MODE_")
    if rounding_mode is None and not (A.dtype.is_floating_point or A.dtype.is_complex):
        raise RuntimeError(f"floating result cannot be cast to {A.dtype}")
    if rounding_mode in ("trunc", "floor"):
        dtype = torch.result_type(A, B)
        if not torch.can_cast(dtype, A.dtype):
            raise RuntimeError(
                f"result type {dtype} can't be cast to the desired output type {A.dtype}"
            )
    if rounding_mode is None:
        return true_divide_(A, B)
    elif rounding_mode == "trunc":
        return trunc_divide_(A, B)
    elif rounding_mode == "floor":
        return floor_divide_(A, B)
    else:
        msg = f"div expected rounding_mode to be one of None, 'trunc', or 'floor' but found {rounding_mode}."
        raise ValueError(msg)
