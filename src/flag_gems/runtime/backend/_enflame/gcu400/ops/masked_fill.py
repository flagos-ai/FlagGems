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

# fp64/complex have no GCU400 Triton pointer lanes; those dtypes route to the narrowed path.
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


def _physical_view(tensor):
    conjugate, negative = tensor.is_conj(), tensor.is_neg()
    if conjugate or negative:
        tensor = tensor.as_strided(
            tensor.shape, tensor.stride(), tensor.storage_offset()
        )
        torch._C._set_conj(tensor, False)
        torch._C._set_neg(tensor, False)
    return tensor, conjugate, negative


def _logical_scalar(value):
    """GCU400 item() ignores lazy conj/neg, so apply flags after clearing them on a view."""
    physical, conjugate, negative = _physical_view(value)
    scalar = physical.item()
    if isinstance(scalar, complex):
        if conjugate:
            scalar = scalar.conjugate()
        if negative:
            scalar = -scalar
    elif negative:
        scalar = -scalar
    return scalar


@pointwise_dynamic(is_tensor=[True, True, False], promotion_methods=[(0, "NO_OPMATH")])
@triton.jit
def masked_fill_kernel(inp, expand_mask, value):
    return tl.where(expand_mask == 1, value.to(inp.dtype), inp)


def _masked_fill_complex(inp, mask, value, *, out=None):
    shape = torch.broadcast_shapes(inp.shape, mask.shape)
    if out is None:
        out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
        out_phys = out
        out_conj, out_neg = inp.is_conj(), inp.is_neg()
        mirror_flags = True
    else:
        out_phys, out_conj, out_neg = _physical_view(out)
        mirror_flags = False
    inp_phys, _, _ = _physical_view(inp)
    value = complex(value)
    if out_conj:
        value = value.conjugate()
    if out_neg:
        value = -value
    real_dtype = torch.float32 if inp.dtype == torch.complex64 else torch.float64
    payload_real, _ = _scalar_payload(value.real, real_dtype)
    payload_imag, _ = _scalar_payload(value.imag, real_dtype)
    real_in = torch.view_as_real(inp_phys)
    real_out = torch.view_as_real(out_phys)
    masked_fill_kernel(real_in[..., 0], mask, payload_real, out0=real_out[..., 0])
    masked_fill_kernel(real_in[..., 1], mask, payload_imag, out0=real_out[..., 1])
    if mirror_flags:
        if out_conj:
            torch._C._set_conj(out, True)
        if out_neg:
            torch._C._set_neg(out, True)
    return out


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
        value = _logical_scalar(value)
    if inp.is_complex():
        return _masked_fill_complex(inp, mask, value, out=out)
    payload, _ = _scalar_payload(value, inp.dtype)
    return masked_fill_kernel(inp, mask, payload, **out_args)


def _narrowed_masked_fill(inp, mask, value, *, inplace):
    narrow = _WIDE_TO_NARROW[inp.dtype]
    inp_narrow = inp.to(narrow)
    if isinstance(value, torch.Tensor) and value.dtype in _WIDE_TO_NARROW:
        value = value.to(_WIDE_TO_NARROW[value.dtype])
    if inplace:
        _masked_fill(inp_narrow, mask, value, out=inp_narrow)
        inp.copy_(inp_narrow)
        return inp
    return _masked_fill(inp_narrow, mask, value).to(inp.dtype)


def masked_fill(inp, mask, value):
    if _can_use_flat_path(inp, mask, value):
        payload, _ = _scalar_payload(value, inp.dtype)
        out = torch.empty_like(inp)
        _launch_flat(inp, mask, out, payload)
        return out

    logger.debug("GEMS_ENFLAME_GCU400 MASKED_FILL")
    if inp.dtype in _WIDE_TO_NARROW and not runtime_device.support_fp64:
        return _narrowed_masked_fill(inp, mask, value, inplace=False)
    return _masked_fill(inp, mask, value)


def masked_fill_(inp, mask, value):
    if _can_use_flat_path(inp, mask, value):
        payload, _ = _scalar_payload(value, inp.dtype)
        _launch_flat(inp, mask, inp, payload)
        return inp

    logger.debug("GEMS_ENFLAME_GCU400 MASKED_FILL_")
    if inp.dtype in _WIDE_TO_NARROW and not runtime_device.support_fp64:
        return _narrowed_masked_fill(inp, mask, value, inplace=True)
    return _masked_fill(inp, mask, value, out=inp)
