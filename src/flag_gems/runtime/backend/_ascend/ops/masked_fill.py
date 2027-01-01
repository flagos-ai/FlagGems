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

"""Ascend ``masked_fill`` / ``masked_fill_``.

The shared implementation already handles every argument-validation, broadcast,
checked-conversion, complex lazy-view and in-place view contract, so this
override keeps it and only changes what is Ascend specific:

* The shared Ascend pointwise tile (512) leaves the select kernel underfed:
  on 4096x4096 it measured 0.25-0.45x of ATen.  ``masked_fill_kernel`` reads
  the input and the mask and writes the output, and fits 8192 elements in the
  192 KiB unified buffer for every dtype it accepts (1.4-3.5x of ATen);
  ``masked_fill_tensor_kernel`` also reads a device fill value, so it keeps
  4096 to stay inside UB for int64 inputs and still measures 1.4-2.5x.
* ``float64`` and ``complex128`` inputs are served from ``int64`` bit views.
  The Ascend vector unit has no FP64 load path, so the shared FP64 kernels do
  not compile, while filling is a pure select that is exact on the raw 8-byte
  words.  Lazy negative/conjugate flags are applied by flipping the sign bit,
  mirroring the shared complex implementation.
"""

import logging
from dataclasses import replace

import torch
import triton
import triton.language as tl

from flag_gems.ops.masked_fill import _masked_fill as _generic_masked_fill
from flag_gems.ops.masked_fill import (
    _physical_view,
    _scalar_payload,
    masked_fill_kernel,
    masked_fill_tensor_kernel,
)
from flag_gems.utils import broadcastable_to, pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

_SIGN_BIT = -(1 << 63)


def _widen_kernel(kernel, tile):
    if kernel.config.max_tile_size >= tile:
        return
    kernel.config = replace(kernel.config, max_tile_size=tile)
    # Drop anything materialised under the previous config.
    kernel.overloads = {}
    kernel._kernel_info_cache = {}
    kernel._materialization_cache = {}


_widen_kernel(masked_fill_kernel, 8192)
_widen_kernel(masked_fill_tensor_kernel, 4096)


@pointwise_dynamic(
    is_tensor=[True, True, False, False],
    dtypes=[None, None, None, tl.constexpr],
    promotion_methods=[(0, "NO_OPMATH")],
    config=replace(get_codegen_config(), max_tile_size=8192),
)
@triton.jit
def _masked_fill_bits_kernel(inp, mask, value, FLIP_IN: tl.constexpr):
    # ``inp`` holds the raw 8-byte words of float64/complex128 values and
    # ``value`` the fill word; negating a value only flips its sign bit.
    if FLIP_IN:
        inp = inp ^ (-0x8000000000000000)
    return tl.where(mask, tl.cast(value, tl.int64), inp)


def _bits_view(tensor):
    # Same-itemsize view keeps storage offset and strides, including on
    # strided, broadcast and 0-dim tensors.
    return tensor.view(torch.int64)


def _fill_float64(inp, mask, value, out):
    inp_phys, _, inp_neg = _physical_view(inp)
    out_phys, _, out_neg = _physical_view(out)
    payload, _ = _scalar_payload(value, torch.float64)
    if out_neg:
        payload ^= _SIGN_BIT
    _masked_fill_bits_kernel(
        _bits_view(inp_phys),
        mask,
        payload,
        inp_neg != out_neg,
        out0=_bits_view(out_phys),
    )


def _fill_complex128(inp, mask, value, out):
    inp_phys, inp_conj, inp_neg = _physical_view(inp)
    out_phys, out_conj, out_neg = _physical_view(out)
    negate_real = inp_neg != out_neg
    negate_imag = (inp_conj != inp_neg) != (out_conj != out_neg)
    in_pair = torch.view_as_real(inp_phys).view(torch.int64)
    out_pair = torch.view_as_real(out_phys).view(torch.int64)
    value = complex(value)
    if out_conj:
        value = value.conjugate()
    if out_neg:
        value = -value
    payload_real, _ = _scalar_payload(value.real, torch.float64)
    payload_imag, _ = _scalar_payload(value.imag, torch.float64)
    _masked_fill_bits_kernel(
        in_pair[..., 0], mask, payload_real, negate_real, out0=out_pair[..., 0]
    )
    _masked_fill_bits_kernel(
        in_pair[..., 1], mask, payload_imag, negate_imag, out0=out_pair[..., 1]
    )


def _normalize_mask(inp, mask):
    """Materialise a 1-D broadcast mask.

    The Ascend Triton compiler fails to compile a rank-1 pointwise kernel
    whose mask operand has zero stride (a broadcast scalar or length-1 mask
    over a longer 1-D input); wider shapes are unaffected.  Expanding the
    mask here is metadata-only for the common same-shape case.
    """
    if (
        not (torch.is_tensor(inp) and torch.is_tensor(mask))
        or mask.dtype != torch.bool
        or mask.device != inp.device
        or (mask.shape == inp.shape and 0 not in mask.stride())
    ):
        return mask
    try:
        shape = torch.broadcast_shapes(inp.shape, mask.shape)
    except RuntimeError:
        return mask
    if len(shape) == 1 and (shape != mask.shape or 0 in mask.stride()):
        return mask.expand(shape).contiguous()
    return mask


def _masked_fill(inp, mask, value, *, out=None):
    if inp.dtype not in (torch.float64, torch.complex128):
        return _generic_masked_fill(inp, _normalize_mask(inp, mask), value, out=out)
    if mask.dtype != torch.bool:
        raise RuntimeError("masked_fill only supports boolean masks")
    if mask.device != inp.device:
        raise RuntimeError("masked_fill requires input and mask on the same device")
    if out is not None and not broadcastable_to(mask.shape, inp.shape):
        raise RuntimeError("masked_fill_ cannot expand the input shape")
    mask = _normalize_mask(inp, mask)
    if isinstance(value, torch.Tensor):
        if value.ndim != 0:
            raise RuntimeError("masked_fill only supports a 0-dimensional value tensor")
        # Snapshot the value as a Python scalar: it keeps the exact bits of
        # FP64/complex128 sources, applies the checked Scalar conversion, and
        # is immune to a value that aliases the output.
        value = value.item()
    if out is None:
        shape = torch.broadcast_shapes(inp.shape, mask.shape)
        out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    if inp.dtype == torch.float64:
        _fill_float64(inp, mask, value, out)
    else:
        _fill_complex128(inp, mask, value, out)
    return out


def masked_fill(inp, mask, value):
    logger.debug("GEMS_ASCEND MASKED_FILL")
    return _masked_fill(inp, mask, value)


def masked_fill_(inp, mask, value):
    logger.debug("GEMS_ASCEND MASKED_FILL_")
    return _masked_fill(inp, mask, value, out=inp)
