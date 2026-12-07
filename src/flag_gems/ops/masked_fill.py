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
import math
import struct

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to, pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, False, False],
    dtypes=[None, None, None, tl.constexpr],
    promotion_methods=[(0, "NO_OPMATH")],
)
@triton.jit
def masked_fill_kernel(inp, mask, value, VALUE_IS_FP64_BITS: tl.constexpr):
    if VALUE_IS_FP64_BITS:
        value = tl.cast(value, tl.int64).to(tl.float64, bitcast=True)
    return tl.where(mask, tl.cast(value, inp.dtype), inp)


@pointwise_dynamic(is_tensor=[True, True, True], promotion_methods=[(0, "NO_OPMATH")])
@triton.jit
def masked_fill_tensor_kernel(inp, mask, value):
    # Convert the fill before selection so untouched int64 elements never pass
    # through a floating-point common type. The value remains on the device.
    return tl.where(mask, tl.cast(value, inp.dtype), inp)


@pointwise_dynamic(
    is_tensor=[True, True, True, False, False, False],
    dtypes=[None, None, None, None, None, tl.constexpr],
    num_outputs=2,
    promotion_methods=[(0, "NO_OPMATH"), (1, "NO_OPMATH")],
)
@triton.jit
def masked_fill_complex_scalar_kernel(
    real, imag, mask, value_real, value_imag, VALUE_IS_FP64_BITS: tl.constexpr
):
    if VALUE_IS_FP64_BITS:
        value_real = tl.cast(value_real, tl.int64).to(tl.float64, bitcast=True)
        value_imag = tl.cast(value_imag, tl.int64).to(tl.float64, bitcast=True)
    return (
        tl.where(mask, tl.cast(value_real, real.dtype), real),
        tl.where(mask, tl.cast(value_imag, imag.dtype), imag),
    )


@pointwise_dynamic(
    is_tensor=[True, True, True, True, True, False],
    dtypes=[None, None, None, None, None, tl.constexpr],
    num_outputs=2,
    promotion_methods=[(0, "NO_OPMATH"), (1, "NO_OPMATH")],
)
@triton.jit
def masked_fill_complex_tensor_kernel(
    real, imag, mask, value_real, value_imag, VALUE_IS_COMPLEX: tl.constexpr
):
    filled_imag = tl.cast(value_imag, imag.dtype) if VALUE_IS_COMPLEX else 0
    return (
        tl.where(mask, tl.cast(value_real, real.dtype), real),
        tl.where(mask, filled_imag, imag),
    )


def _scalar_payload(value, dtype):
    if not isinstance(value, (bool, int, float, complex)):
        raise TypeError("masked_fill requires a scalar or a scalar tensor")
    if dtype == torch.bool:
        return bool(value), False
    if isinstance(value, complex):
        if value.imag != 0:
            raise RuntimeError("a complex value cannot fill a real tensor")
        value = value.real
    if not dtype.is_floating_point:
        info = torch.iinfo(dtype)
        if isinstance(value, float) and not math.isfinite(value):
            raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
        minimum = (
            -info.max if dtype == torch.uint8 and isinstance(value, int) else info.min
        )
        if value < minimum or value > info.max:
            raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
        return (int(value) % 256 if dtype == torch.uint8 else int(value)), False
    if math.isfinite(value) and abs(value) > torch.finfo(dtype).max:
        raise RuntimeError(f"value cannot be converted to {dtype} without overflow")
    if dtype == torch.float64:
        # The ordinary Python-float kernel ABI is FP32. Send the original bits
        # as an integer argument instead of allocating a scalar device tensor.
        return struct.unpack("q", struct.pack("d", float(value)))[0], True
    return value, False


def _device_scalar_needs_checked_conversion(source, target):
    """Return whether a tensor's values can exceed Scalar conversion's range."""
    if source == target or source == torch.bool:
        return False
    if source.is_complex:
        if not target.is_complex:
            # A zero imaginary part is legal, so dtype alone cannot reject it.
            return True
        source = torch.float32 if source == torch.complex64 else torch.float64
    if target == torch.bool:
        return False
    if target.is_complex:
        target = torch.float32 if target == torch.complex64 else torch.float64
    if target.is_floating_point:
        maximum = torch.finfo(target).max
        if source.is_floating_point:
            return torch.finfo(source).max > maximum
        info = torch.iinfo(source)
        return max(abs(info.min), info.max) > maximum
    if source.is_floating_point:
        # Includes NaN/Inf and negative floating values for unsigned outputs.
        return True
    source_info, target_info = torch.iinfo(source), torch.iinfo(target)
    minimum = -target_info.max if target == torch.uint8 else target_info.min
    return source_info.min < minimum or source_info.max > target_info.max


def _masked_fill(inp, mask, value, *, out=None):
    if mask.dtype != torch.bool:
        raise RuntimeError("masked_fill only supports boolean masks")
    if mask.device != inp.device:
        raise RuntimeError("masked_fill requires input and mask on the same device")
    if out is not None and not broadcastable_to(mask.shape, inp.shape):
        raise RuntimeError("masked_fill_ cannot expand the input shape")
    out_args = {} if out is None else {"out0": out}
    if isinstance(value, torch.Tensor):
        if value.ndim != 0:
            raise RuntimeError("masked_fill only supports a 0-dimensional value tensor")
        if value.device.type == "cpu" or _device_scalar_needs_checked_conversion(
            value.dtype, inp.dtype
        ):
            # ATen's Tensor overload converts through Scalar. Only source
            # dtypes whose entire range is safe may skip that checked path.
            # This synchronization is necessary for narrowing conversions in
            # eager mode; that value-dependent path is not graph-capturable.
            if value.device.type != "cpu":
                is_capturing = getattr(
                    torch_device_fn, "is_current_stream_capturing", None
                )
                with torch_device_fn.device(inp.device):
                    if is_capturing is not None and is_capturing():
                        raise RuntimeError(
                            "masked_fill checked device-scalar conversion is not "
                            "supported during graph capture; use a scalar tensor "
                            "whose dtype range is contained in the input dtype"
                        )
            value = value.item()
        else:
            if value.device != inp.device:
                value = value.to(inp.device, non_blocking=True)
            if inp.is_complex():
                return _masked_fill_complex(inp, mask, value, out=out)
            return masked_fill_tensor_kernel(inp, mask, value, **out_args)
    if inp.is_complex():
        return _masked_fill_complex(inp, mask, value, out=out)
    payload, bits = _scalar_payload(value, inp.dtype)
    return masked_fill_kernel(inp, mask, payload, bits, **out_args)


def _masked_fill_complex(inp, mask, value, *, out=None):
    shape = torch.broadcast_shapes(inp.shape, mask.shape)
    if out is None:
        out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    real_inp, real_out = torch.view_as_real(inp), torch.view_as_real(out)
    real, imag = real_inp[..., 0], real_inp[..., 1]
    out_real, out_imag = real_out[..., 0], real_out[..., 1]
    if isinstance(value, torch.Tensor):
        is_complex = value.is_complex()
        if is_complex:
            parts = torch.view_as_real(value)
            value_real, value_imag = parts[0], parts[1]
        else:
            value_real = value_imag = value
        masked_fill_complex_tensor_kernel(
            real,
            imag,
            mask,
            value_real,
            value_imag,
            is_complex,
            out0=out_real,
            out1=out_imag,
        )
    else:
        value = complex(value)
        payload_real, bits = _scalar_payload(value.real, real.dtype)
        payload_imag, _ = _scalar_payload(value.imag, real.dtype)
        masked_fill_complex_scalar_kernel(
            real,
            imag,
            mask,
            payload_real,
            payload_imag,
            bits,
            out0=out_real,
            out1=out_imag,
        )
    return out


def masked_fill(inp, mask, value):
    logger.debug("GEMS MASKED_FILL")
    # pointwise_dynamic performs the mutual broadcast; functional masked_fill
    # may expand the input, unlike the inplace entry.
    return _masked_fill(inp, mask, value)


def masked_fill_(inp, mask, value):
    logger.debug("GEMS MASKED_FILL_")
    return _masked_fill(inp, mask, value, out=inp)
