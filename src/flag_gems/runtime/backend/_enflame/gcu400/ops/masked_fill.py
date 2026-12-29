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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to, libentry

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# Upper limit of resident programs per SIP: GCU400 has 24 SIPs, and ×2 leaves the grid-stride
# loop some load-balancing headroom without inflating launch/dispatch overhead with too many programs.
NUM_SIPS = 24
MAX_PROGRAMS = NUM_SIPS * 2
# Tile cap for flat 1D access: at 32768 elements (measured on [4096,4096] fp32), memory bandwidth
# already peaks at 2655 GB/s; 8192 reaches only 1527 GB/s, and 65536 actually drops back to 2505 GB/s.
MAX_BLOCK = 32768
MIN_BLOCK = 1024
# No device guard is needed in a single-card environment (each device-context switch costs ~3us, one of the main
# overheads for small tensors).
_NEED_DEVICE_GUARD = runtime_device.device_count > 1

# fp64/complex have no GCU400 Triton pointer lanes; on this backend they
# store their effective fp32/fp32-pair payload in the same storage, so the
# wide dtypes are handled through a metadata-only narrow alias.
_FLAT_SAFE_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.bool,
)
_WIDE_TO_NARROW = {
    torch.float64: torch.float32,
    torch.complex128: torch.complex64,
}


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def masked_fill_flat_kernel(
    inp_ptr,
    mask_ptr,
    out_ptr,
    n_elements,
    value,
    BLOCK: tl.constexpr,
):
    """Fast path for same-shape, both-way contiguous masked_fill: flatten to 1D, grid-stride walk.

    All three streams (inp / mask / out) are contiguous, so no per-dim stride or broadcast index.
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    offsets = tl.arange(0, BLOCK)
    num_blocks = (n_elements + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + offsets
        in_range = off < n_elements
        x = tl.load(inp_ptr + off, mask=in_range)
        mask_flag = tl.load(mask_ptr + off, mask=in_range)
        filled = tl.where(mask_flag, value.to(x.dtype), x)
        tl.store(out_ptr + off, filled, mask=in_range)


def _pick_block(n_elements):
    """Tile by element count: small tensors shrink it to fill the machine, large ones take the max."""
    elements_per_program = -(-n_elements // MAX_PROGRAMS)
    block = 1 << max(elements_per_program - 1, 0).bit_length()
    return max(MIN_BLOCK, min(MAX_BLOCK, block))


def _launch_flat(inp, mask, out, value):
    n_elements = inp.numel()
    block = _pick_block(n_elements)
    grid = min((n_elements + block - 1) // block, MAX_PROGRAMS)
    if _NEED_DEVICE_GUARD:
        with torch_device_fn.device(inp.device):
            masked_fill_flat_kernel[(grid,)](
                inp, mask, out, n_elements, value, BLOCK=block, num_warps=1
            )
    else:
        masked_fill_flat_kernel[(grid,)](
            inp, mask, out, n_elements, value, BLOCK=block, num_warps=1
        )


def _can_use_flat_path(inp, mask, value):
    """Flat path needs a scalar fill, same-shape contiguous mask, and a flat-safe dtype."""
    return (
        type(value) in (int, float, bool)
        and mask.dtype == torch.bool
        and mask.shape == inp.shape
        and inp.numel() > 0
        and inp.is_contiguous()
        and mask.is_contiguous()
        and inp.dtype in _FLAT_SAFE_DTYPES
        and not inp.is_conj()
        and not inp.is_neg()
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


@pointwise_dynamic(
    is_tensor=[True, True, False],
    promotion_methods=[(0, "NO_OPMATH")],
)
@triton.jit
def masked_fill_kernel(inp, mask, value):
    return tl.where(mask == 1, tl.cast(value, inp.dtype), inp)


@pointwise_dynamic(
    is_tensor=[True, True, True, False], promotion_methods=[(0, "NO_OPMATH")]
)
@triton.jit
def masked_fill_tensor_kernel(inp, mask, value, sign):
    # Convert the fill before selection so untouched int64 elements never pass
    # through a floating-point common type. The value remains on the device.
    # `sign` applies a lazy neg bit carried by a scalar Tensor operand.
    filled = tl.cast(value, inp.dtype)
    return tl.where(mask == 1, tl.where(sign < 0, -filled, filled), inp)


@pointwise_dynamic(
    is_tensor=[True, True, True, False, False, False, False],
    num_outputs=2,
    promotion_methods=[(0, "NO_OPMATH"), (1, "NO_OPMATH")],
)
@triton.jit
def masked_fill_complex_scalar_kernel(
    real,
    imag,
    mask,
    value_real,
    value_imag,
    sign_real,
    sign_imag,
):
    real = real * sign_real
    imag = imag * sign_imag
    return (
        tl.where(mask == 1, tl.cast(value_real, real.dtype), real),
        tl.where(mask == 1, tl.cast(value_imag, imag.dtype), imag),
    )


@pointwise_dynamic(
    is_tensor=[True, True, True, True, True, False, False, False, False, False],
    num_outputs=2,
    promotion_methods=[(0, "NO_OPMATH"), (1, "NO_OPMATH")],
)
@triton.jit
def masked_fill_complex_tensor_kernel(
    real,
    imag,
    mask,
    value_real,
    value_imag,
    value_is_complex,
    sign_real,
    sign_imag,
    sign_value_real,
    sign_value_imag,
):
    real = real * sign_real
    imag = imag * sign_imag
    filled_real = tl.cast(value_real, real.dtype) * sign_value_real
    filled_imag = (
        tl.where(
            value_is_complex,
            tl.cast(value_imag, imag.dtype),
            tl.cast(0.0, imag.dtype),
        )
        * sign_value_imag
    )
    return (
        tl.where(mask == 1, filled_real, real),
        tl.where(mask == 1, filled_imag, imag),
    )


def _physical_view(tensor):
    # Clear flags on a new metadata-only view, never on the caller's object.
    # Do not call conj/resolve_conj: those may be registered compute operators.
    conjugate, negative = tensor.is_conj(), tensor.is_neg()
    if conjugate or negative:
        tensor = tensor.as_strided(
            tensor.shape, tensor.stride(), tensor.storage_offset()
        )
        torch._C._set_conj(tensor, False)
        torch._C._set_neg(tensor, False)
    return tensor, conjugate, negative


def _wide_alias(tensor):
    """Metadata-only alias of a wide tensor in its effective narrow dtype.

    GCU400 has no fp64/complex128 Triton pointer lanes: float64 stores its
    fp32 payload per element and complex128 stores interleaved fp32 pairs, so
    the same storage can be viewed as float32/complex64 without a cast or copy.
    """
    narrow_dtype = _WIDE_TO_NARROW[tensor.dtype]
    alias = torch.empty(0, dtype=narrow_dtype, device=tensor.device)
    alias.set_(
        tensor.untyped_storage(),
        tensor.storage_offset(),
        tensor.shape,
        tensor.stride(),
    )
    if tensor.is_conj():
        torch._C._set_conj(alias, True)
    if tensor.is_neg():
        torch._C._set_neg(alias, True)
    return alias


def _masked_fill_complex(inp, mask, value, *, out=None):
    shape = torch.broadcast_shapes(inp.shape, mask.shape)
    if out is None:
        out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    result = out
    inp, inp_conj, inp_neg = _physical_view(inp)
    out, out_conj, out_neg = _physical_view(out)
    # Untouched in-place elements keep their physical bits without two negations.
    negate_real = inp_neg != out_neg
    negate_imag = (inp_conj != inp_neg) != (out_conj != out_neg)
    real_inp, real_out = torch.view_as_real(inp), torch.view_as_real(out)
    real, imag = real_inp[..., 0], real_inp[..., 1]
    out_real, out_imag = real_out[..., 0], real_out[..., 1]
    if isinstance(value, torch.Tensor):
        value, value_conj, value_neg = _physical_view(value)
        is_complex = value.is_complex()
        aliases_output = torch._C._is_alias_of(out, value)
        if is_complex:
            parts = torch.view_as_real(value)
            if aliases_output:
                # ATen reads the Tensor overload through Scalar before writes.
                # Snapshot physical components once, before any output CTA.
                from flag_gems.runtime.backend._enflame.gcu400.ops.clone import (
                    clone as _clone,
                )

                parts = _clone(parts)
            value_real, value_imag = parts[0], parts[1]
        else:
            if aliases_output:
                from flag_gems.runtime.backend._enflame.gcu400.ops.clone import (
                    clone as _clone,
                )

                value = _clone(value)
            value_real = value_imag = value
        masked_fill_complex_tensor_kernel(
            real,
            imag,
            mask,
            value_real,
            value_imag,
            is_complex,
            -1.0 if negate_real else 1.0,
            -1.0 if negate_imag else 1.0,
            -1.0 if value_neg != out_neg else 1.0,
            (
                -1.0
                if ((value_conj != value_neg) if is_complex else False)
                != (out_conj != out_neg)
                else 1.0
            ),
            out0=out_real,
            out1=out_imag,
        )
    else:
        value = complex(value)
        if out_conj:
            value = value.conjugate()
        if out_neg:
            value = -value
        payload_real, _ = _scalar_payload(value.real, real.dtype)
        payload_imag, _ = _scalar_payload(value.imag, real.dtype)
        masked_fill_complex_scalar_kernel(
            real,
            imag,
            mask,
            payload_real,
            payload_imag,
            -1.0 if negate_real else 1.0,
            -1.0 if negate_imag else 1.0,
            out0=out_real,
            out1=out_imag,
        )
    return result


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
        if value.dtype in _WIDE_TO_NARROW:
            value = _wide_alias(value)
        if value.device.type == "cpu" or _device_scalar_needs_checked_conversion(
            value.dtype, inp.dtype
        ):
            # ATen's Tensor overload converts through Scalar. Only source
            # dtypes whose entire range is safe may skip that checked path.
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
            # A scalar Tensor may carry a lazy neg/conj flag; clear it on a
            # metadata-only view and carry the logical value with a sign scalar.
            value, value_conj, value_neg = _physical_view(value)
            if out is not None and torch._C._is_alias_of(out, value):
                # ATen reads the Tensor overload through Scalar before writes;
                # snapshot before any output CTA can overwrite the storage.
                from flag_gems.runtime.backend._enflame.gcu400.ops.clone import (
                    clone as _clone,
                )

                value = _clone(value)
            sign = -1.0 if (value_neg != value_conj) else 1.0
            return masked_fill_tensor_kernel(inp, mask, value, sign, **out_args)
    if inp.is_complex():
        return _masked_fill_complex(inp, mask, value, out=out)
    payload, _ = _scalar_payload(value, inp.dtype)
    return masked_fill_kernel(inp, mask, payload, **out_args)


def _masked_fill_wide(inp, mask, value, *, inplace):
    if mask.dtype != torch.bool:
        raise RuntimeError("masked_fill only supports boolean masks")
    if mask.device != inp.device:
        raise RuntimeError("masked_fill requires input and mask on the same device")
    if inplace:
        if not broadcastable_to(mask.shape, inp.shape):
            raise RuntimeError("masked_fill_ cannot expand the input shape")
        inp_alias = _wide_alias(inp)
        _masked_fill(inp_alias, mask, value, out=inp_alias)
        return inp
    shape = torch.broadcast_shapes(inp.shape, mask.shape)
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    out_alias = _wide_alias(out)
    inp_alias = _wide_alias(inp)
    if tuple(inp_alias.shape) != tuple(shape):
        inp_alias = inp_alias.expand(shape)
    _masked_fill(inp_alias, mask, value, out=out_alias)
    return out


def masked_fill(inp, mask, value):
    if _can_use_flat_path(inp, mask, value):
        payload, _ = _scalar_payload(value, inp.dtype)
        out = torch.empty_like(inp)
        _launch_flat(inp, mask, out, payload)
        return out

    logger.debug("GEMS_ENFLAME_GCU400 MASKED_FILL")
    if inp.dtype in _WIDE_TO_NARROW and not runtime_device.support_fp64:
        return _masked_fill_wide(inp, mask, value, inplace=False)
    return _masked_fill(inp, mask, value)


def masked_fill_(inp, mask, value):
    if _can_use_flat_path(inp, mask, value):
        payload, _ = _scalar_payload(value, inp.dtype)
        _launch_flat(inp, mask, inp, payload)
        return inp

    logger.debug("GEMS_ENFLAME_GCU400 MASKED_FILL_")
    if inp.dtype in _WIDE_TO_NARROW and not runtime_device.support_fp64:
        return _masked_fill_wide(inp, mask, value, inplace=True)
    return _masked_fill(inp, mask, value, out=inp)
