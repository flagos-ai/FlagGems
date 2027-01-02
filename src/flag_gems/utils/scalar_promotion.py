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

"""Metadata-only promotion and lossless runtime scalar transport.

Comparison and fmod kernels first use the common result dtype. Division uses
opmath directly on the original operands, without rounding through that result.
"""

import math
import struct

import torch
import triton
import triton.language as tl
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND, elementwise_dtypes

from flag_gems.utils.scalar_utils import wrap_scalar_to_dtype
from flag_gems.utils.type_utils import convert_scalar_to_dtype

_TORCH_TO_TRITON = {
    torch.bool: tl.int1,
    torch.uint8: tl.uint8,
    torch.int8: tl.int8,
    torch.int16: tl.int16,
    torch.int32: tl.int32,
    torch.int64: tl.int64,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}


FP8_STORAGE_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2fnuz,
)


def promoted_dtypes(*operands, kind="DEFAULT", allow_fp8_storage=False):
    # Weak Python real scalars cannot widen a lone real floating tensor.
    # Keep ATen promotion for mixed tensors, subclasses and other kinds.
    if (
        operands
        and kind in ("DEFAULT", "INT_TO_FLOAT")
        and type(operands[0]) is torch.Tensor
        and operands[0].dtype
        in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and all(type(x) in (bool, int, float) for x in operands[1:])
    ):
        result = operands[0].dtype
        compute = torch.float32 if result in (torch.float16, torch.bfloat16) else result
        return compute, result
    compute, result = elementwise_dtypes(
        *operands, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND[kind]
    )
    if result not in _TORCH_TO_TRITON and not (
        allow_fp8_storage and result in FP8_STORAGE_DTYPES
    ):
        raise NotImplementedError(f"unsupported pointwise dtype: {result}")
    return compute, result


def validate_inplace_cast(target, *operands, kind="DEFAULT"):
    _, dtype = promoted_dtypes(target, *operands, kind=kind)
    if not torch.can_cast(dtype, target.dtype):
        raise RuntimeError(f"result type {dtype} cannot be cast to {target.dtype}")


_UNSIGNED_COMPARISON_DTYPES = {
    torch.uint16: tl.uint16,
    torch.uint32: tl.uint32,
    torch.uint64: tl.uint64,
}


def comparison_dtype(a, b):
    """Compare in the common dtype. FP8 loads are exact in FP32."""
    dtype = torch.result_type(a, b)
    if dtype in FP8_STORAGE_DTYPES:
        return torch.float32
    return dtype


def narrow_ascend_weak_fp64_tensors(a, b, dtype):
    """Adapt weak FP64 device tensors without changing the chosen opmath."""
    from flag_gems.runtime import device as runtime_device

    if (
        dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not isinstance(a, torch.Tensor)
        or not isinstance(b, torch.Tensor)
        or (a.device.type != "npu" and runtime_device.vendor_name != "iluvatar")
        or b.device != a.device
    ):
        return a, b
    left = a.ndim == 0 and a.dtype == torch.float64
    right = b.ndim == 0 and b.dtype == torch.float64
    if not (left or right):
        return a, b

    from flag_gems.runtime.backend._ascend.weak_fp64 import weak_fp64_to_fp32

    return (
        weak_fp64_to_fp32(a) if left else a,
        weak_fp64_to_fp32(b) if right else b,
    )


def comparison_payload(value, dtype):
    return scalar_payload(wrap_scalar_to_dtype(value, dtype), dtype)


def kernel_dtype(dtype):
    if dtype in _UNSIGNED_COMPARISON_DTYPES:
        return _UNSIGNED_COMPARISON_DTYPES[dtype]
    return _TORCH_TO_TRITON[dtype]


def scalar_payload(value, dtype):
    # Triton's ordinary Python float ABI is fp32, even when the other input
    # is fp64. Send the binary64 payload as a runtime integer, not constexpr.
    is_bits = dtype == torch.float64 and isinstance(value, float)
    if is_bits:
        value = struct.unpack("q", struct.pack("d", value))[0]
    return value, is_bits


@triton.jit
def cast_operand(value, DTYPE: tl.constexpr, IS_BITS: tl.constexpr):
    if IS_BITS:
        value = value.to(tl.int64).to(tl.float64, bitcast=True)
    return value.to(DTYPE)


def pointwise_output(operands, dtype, out=None, *, resize=False):
    tensors = [x for x in operands if isinstance(x, torch.Tensor)]
    # Scalar arguments add no broadcast dimensions. The existing allocation
    # below is exactly empty_like for one tensor without an explicit output.
    if out is None and len(tensors) == 1 and type(tensors[0]) is torch.Tensor:
        return torch.empty_like(tensors[0], dtype=dtype)
    shape = torch.broadcast_shapes(*(x.shape for x in tensors))
    device = tensors[0].device
    if any(x.device != device for x in tensors):
        raise RuntimeError("pointwise operands must be on the same device")
    if out is None:
        for tensor in tensors:
            if tensor.shape == shape:
                return torch.empty_like(tensor, dtype=dtype)
        return torch.empty(shape, dtype=dtype, device=device)
    if out.device != device:
        raise RuntimeError("pointwise output must be on the input device")
    if not torch.can_cast(dtype, out.dtype):
        raise RuntimeError(f"result type {dtype} cannot be cast to {out.dtype}")
    if out.shape != shape:
        if not resize:
            raise RuntimeError(f"output shape {out.shape} does not match {shape}")
        out.resize_(shape)
    return out


def checked_clamp_scalar(value, dtype):
    # clamp's Scalar overload uses checked_convert. Comparisons instead allow
    # narrowing/wrapping, so they must not call this helper.
    if dtype.is_floating_point:
        if math.isfinite(value) and abs(value) > torch.finfo(dtype).max:
            raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
    elif dtype != torch.bool:
        return convert_scalar_to_dtype(value, dtype)
    return value
