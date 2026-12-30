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
from typing import Optional

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)

_current_device = getattr(torch_device_fn, "current_device", None)

_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)

_FLOAT8_E8M0FNU = getattr(torch, "float8_e8m0fnu", None)

# 4096 x int32 = 16 KB per program at 4 warps.
_FLAT_COPY_BLOCK = 4096
# grid.x is capped by several backends (65535 on Enflame GCU); the kernel
# grid-strides from this cap so a large tensor still launches.
_MAX_GRID_X = 65535
# Offsets are int32, so the last masked tile must still fit in an int32.
_FLAT_COPY_MAX_ELEMS = 2**31 - 1 - _FLAT_COPY_BLOCK

_NARROW_INT_DTYPES = (torch.int8, torch.uint8, torch.int16)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _copy_kernel(src):
    return src


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _copy_to_bool_kernel(src):
    return src != 0


@pointwise_dynamic(
    is_tensor=[True, False, False],
    dtypes=[None, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, "DEFAULT")],
)
@triton.jit
def _copy_to_narrow_int_kernel(src, TO_UINT8: tl.constexpr, NEGATE: tl.constexpr):
    if src.dtype.primitive_bitwidth < 32:
        src = src.to(tl.float32)
    if NEGATE:
        src = -src
    # Direct float stores saturate. ATen narrows via int32 for signed types
    # but via int64 for uint8 (c10/util/TypeCast.h).
    return src.to(tl.int64 if TO_UINT8 else tl.int32)


@triton.jit
def _flat_copy_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Bounded-tile flat copy for contiguous same-dtype tensors.

    ``_copy_kernel`` tiles by shape with a fixed 512-element tile, which leaves
    only 8 B (fp16) or 4 B (bool/int8) per thread and loses bandwidth; a flat
    tile keeps the accesses contiguous and 128-bit wide.

    The grid is capped at the backend's grid.x limit, so a program walks a
    contiguous chunk of the tensor (chunk partitioning keeps DRAM locality; a
    pid-interleaved stride costs ~25x on a 4 GB copy). Partition complete tiles
    so every program owns a disjoint aligned range and the final tensor tail
    is the only partial tile. Computing the ceiling in tile units also avoids
    overflowing an int32 element count near the flat-copy limit.
    """
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    n_tiles = (n_elements - 1) // BLOCK_SIZE + 1
    chunk_tiles = (n_tiles + num_prog - 1) // num_prog
    start_tile = pid * chunk_tiles
    end_tile = tl.minimum(start_tile + chunk_tiles, n_tiles)
    for tile in tl.range(start_tile, end_tile):
        offsets = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        tl.store(dst_ptr + offsets, tl.load(src_ptr + offsets, mask=mask), mask=mask)


def _int32_viewable(tensor: torch.Tensor) -> bool:
    """Whether ``tensor.reshape(-1).view(torch.int32)`` is expressible.

    A different element size is only allowed when the byte offset is a multiple
    of 4, which a contiguous slice such as ``t[1:]`` does not satisfy.
    """
    esize = tensor.element_size()
    if (tensor.numel() * esize) % 4 != 0:
        return False
    return (tensor.storage_offset() * esize) % 4 == 0


def _flat_copy_plan(dst: torch.Tensor, src: torch.Tensor):
    """Return ``(as_int32, n_elements)`` for ``_flat_copy_kernel``, or None.

    Reinterpreting as int32 keeps accesses 128-bit wide regardless of element
    size and halves the element count for 8-byte dtypes. Both operands must be
    viewable or neither.
    """
    if src.shape != dst.shape or src.dtype != dst.dtype:
        return None
    if not src.is_contiguous() or not dst.is_contiguous():
        return None

    n_elements = src.numel()
    # A contiguous singleton can retain a non-unit stride after flattening,
    # which makes a size-changing dtype view invalid. Copy it in its own dtype.
    as_int32 = n_elements > 1 and _int32_viewable(src) and _int32_viewable(dst)
    if as_int32:
        n_elements = n_elements * src.element_size() // 4
    if n_elements > _FLAT_COPY_MAX_ELEMS:
        return None
    return as_int32, n_elements


def _flat_copy(
    dst: torch.Tensor, src: torch.Tensor, as_int32: bool, n_elements: int
) -> None:
    view = src.reshape(-1)
    out = dst.reshape(-1)
    if as_int32:
        view = view.view(torch.int32)
        out = out.view(torch.int32)

    n_tiles = (n_elements + _FLAT_COPY_BLOCK - 1) // _FLAT_COPY_BLOCK
    # grid.x is capped by several backends (65535 on Enflame GCU); the kernel
    # grid-strides from there.
    grid = (min(n_tiles, _MAX_GRID_X),)
    device_index = view.device.index
    if (
        _current_device is None
        or device_index is None
        or _current_device() == device_index
    ):
        _flat_copy_kernel[grid](view, out, n_elements, _FLAT_COPY_BLOCK)
    else:
        with torch_device_fn.device(device_index):
            _flat_copy_kernel[grid](view, out, n_elements, _FLAT_COPY_BLOCK)


@triton.jit(do_not_specialize=["width", "src_row_stride", "dst_row_stride"])
def _ppu_row_copy_kernel(
    src, dst, width, src_row_stride, dst_row_stride, BLOCK: tl.constexpr
):
    row = tl.program_id(1).to(tl.int64)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = col < width
    values = tl.load(src + row * src_row_stride + col, mask=valid, other=0)
    tl.store(dst + row * dst_row_stride + col, values, mask=valid)


def _ppu_row_copy_supported(dst: torch.Tensor, src: torch.Tensor) -> bool:
    # Non-overlapping pitched rows, a common 810E Prefill view.
    # Broadcast, layout conversion and other backends keep existing dispatch.
    if (
        runtime_device.vendor_name != "thead"
        or dst.ndim != 2
        or src.shape != dst.shape
        or dst.dtype != src.dtype
        or dst.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return False
    rows, width = dst.shape
    return (
        0 < rows <= 65535
        and 0 < width <= 2**31 - 512
        and src.stride(1) == dst.stride(1) == 1
        and src.stride(0) >= width
        and dst.stride(0) >= width
    )


def _ppu_row_copy(dst: torch.Tensor, src: torch.Tensor) -> None:
    rows, width = dst.shape
    grid = (triton.cdiv(width, 512), rows)
    args = (src, dst, width, src.stride(0), dst.stride(0), 512)
    if (
        _current_device is None
        or dst.device.index is None
        or _current_device() == dst.device.index
    ):
        _ppu_row_copy_kernel[grid](*args)
    else:
        with torch_device_fn.device(dst.device.index):
            _ppu_row_copy_kernel[grid](*args)


def _can_use_triton(dst: torch.Tensor, src: torch.Tensor) -> bool:
    if dst.layout != torch.strided or src.layout != torch.strided:
        return False
    if dst.device != src.device:
        return False
    if src.is_neg() or dst.is_neg():
        return False
    if dst.is_quantized or src.is_quantized:
        return False
    if src.is_complex() or dst.is_complex():
        # Preserve PyTorch's behaviour of warning when casting complex to real
        # by forcing the redispatch path, which issues the warning internally.
        return False
    if _FLOAT8_E8M0FNU is not None and (
        src.dtype == _FLOAT8_E8M0FNU or dst.dtype == _FLOAT8_E8M0FNU
    ):
        # Triton does not support float8 yet, so defer to PyTorch which has a reference implementation.
        return False
    return True


def _expand_like(src: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    if src.shape == target_shape:
        return src
    return src.expand(target_shape)


def copy(
    template: torch.Tensor, src: torch.Tensor, *, non_blocking: Optional[bool] = False
):
    logger.debug("GEMS COPY (functional)")
    out = torch.empty_strided(
        template.size(), template.stride(), dtype=template.dtype, device=template.device
    )
    copy_(out, src, non_blocking=bool(non_blocking))
    return out


def copy_(dst: torch.Tensor, src: torch.Tensor, non_blocking: bool = False):
    if isinstance(src, (int, float, bool)):
        src = torch.tensor(src, device=dst.device)
    elif not isinstance(src, torch.Tensor):
        raise TypeError("unsupport src type for copy_: ", type(src))

    # this is the same as PyTorch's check
    if dst._is_zerotensor():
        raise RuntimeError("ZeroTensors are immutable. Call clone() before copy_.")
    if src._is_zerotensor():
        return dst.zero_()

    if torch._C._is_alias_of(dst, src):
        # Align with PyTorch: if metadata fully matches, this is a no-op.
        if (
            dst.storage_offset() == src.storage_offset()
            and dst.stride() == src.stride()
            and dst.size() == src.size()
            and dst.dtype == src.dtype
            and dst.device == src.device
            and dst.is_conj() == src.is_conj()
            and dst.is_neg() == src.is_neg()
        ):
            return dst
        # Otherwise defer to PyTorch for well-defined semantics on overlapping writes.
        return torch.ops.aten.copy_.default.redispatch(
            _FALLBACK_KEYSET, dst, src, non_blocking
        )

    if _FLOAT8_E8M0FNU is not None and (
        src.dtype == _FLOAT8_E8M0FNU or dst.dtype == _FLOAT8_E8M0FNU
    ):
        return torch.ops.aten.copy_.default.redispatch(
            _FALLBACK_KEYSET, dst, src, non_blocking
        )

    if src.numel() > 2**31 - 1 or dst.numel() > 2**31 - 1:
        return torch.ops.aten.copy_.default.redispatch(
            _FALLBACK_KEYSET, dst, src, non_blocking
        )

    if not _can_use_triton(dst, src):
        return torch.ops.aten.copy_.default.redispatch(
            _FALLBACK_KEYSET, dst, src, non_blocking
        )

    if dst.numel() == 0:
        # Respect PyTorch behaviour: empty tensors should still validate broadcast.
        return torch.ops.aten.copy_.default.redispatch(
            _FALLBACK_KEYSET, dst, src, non_blocking
        )

    logger.debug("GEMS COPY_")

    plan = _flat_copy_plan(dst, src)
    if plan is not None:
        _flat_copy(dst, src, *plan)
        return dst

    # An expanded destination can map several output elements to one address.
    if torch._debug_has_internal_overlap(dst) == 1:
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location. Please clone() the tensor before "
            "performing the operation."
        )

    if _ppu_row_copy_supported(dst, src):
        _ppu_row_copy(dst, src)
        return dst

    if src.shape != dst.shape:
        # Equal shapes always broadcast to themselves, so only a mismatch can fail.
        try:
            broadcast_shape = torch.broadcast_shapes(dst.shape, src.shape)
        except RuntimeError as exc:
            raise RuntimeError(str(exc)) from exc

        if torch.Size(broadcast_shape) != dst.shape:
            raise RuntimeError(
                f"The broadcast shape {broadcast_shape} does not match destination shape {tuple(dst.shape)}"
            )

    expanded_src = _expand_like(src, dst.shape)

    if dst.dtype == torch.bool and src.dtype != torch.bool:
        kernel = _copy_to_bool_kernel
    elif src.dtype.is_floating_point and dst.dtype in _NARROW_INT_DTYPES:
        overload = _copy_to_narrow_int_kernel.instantiate(expanded_src.ndim)
        overload(expanded_src, dst.dtype == torch.uint8, False, out0=dst)
        return dst
    else:
        kernel = _copy_kernel
    overload = kernel.instantiate(expanded_src.ndim)
    overload(expanded_src, out0=dst)
    return dst
