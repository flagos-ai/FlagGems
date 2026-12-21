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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

# 64 KB is the largest tile that compiles in the 192 KB UB; the adaptive floor
# is 16 KB.  Block elements = tile bytes / element size.
_TILE_BYTES = 64 * 1024
_MIN_TILE_BYTES = 16 * 1024
_MIN_BLOCK = 1024
_MAX_BLOCK = 65536


@triton.jit
def _flat_clone_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    """Persistent flat copy: each program strides over its tiles.

    Full tiles stay unmasked; the sub-block remainder is masked and written by
    one program.  ``WIDE_OFFSETS`` promotes the tile index before scaling so
    ``tile * BLOCK_SIZE`` cannot overflow int32.
    """
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    n_full_tiles = n_elements // BLOCK_SIZE
    for tile in range(pid, n_full_tiles, step):
        if WIDE_OFFSETS:
            offsets = tile.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        else:
            offsets = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        tl.store(dst_ptr + offsets, tl.load(src_ptr + offsets))
    if NEED_MASK:
        if pid == n_full_tiles % step:
            if WIDE_OFFSETS:
                tile_off = n_full_tiles.to(tl.int64) * BLOCK_SIZE
            else:
                tile_off = n_full_tiles * BLOCK_SIZE
            offsets = tile_off + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            tl.store(
                dst_ptr + offsets, tl.load(src_ptr + offsets, mask=mask), mask=mask
            )


def _max_programs() -> int:
    """Persistent program cap: Ascend's ``max_grid_size`` is the vector-core count."""
    return get_codegen_config().max_grid_size[0]


def _clone_block_size(n_elements: int, element_size: int) -> int:
    """Largest tile in [16 KB, 64 KB] that spreads work across the vector cores."""
    tile_bytes = _TILE_BYTES
    max_programs = _max_programs()
    while tile_bytes > _MIN_TILE_BYTES:
        block = max(_MIN_BLOCK, min(_MAX_BLOCK, tile_bytes // element_size))
        if triton.cdiv(n_elements, block) >= max_programs:
            break
        tile_bytes //= 2
    return max(_MIN_BLOCK, min(_MAX_BLOCK, tile_bytes // element_size))


def _clone_grid(n_elements: int, block_size: int):
    """Persistent launch grid: at most one program per core."""
    tiles = triton.cdiv(n_elements, block_size)
    return (min(tiles, _max_programs()),)


class _CloneFunction(torch.autograd.Function):
    """Autograd node for ``clone``; backward is the identity VJP.

    Like ATen's ``CopyBackwards``, it reuses ``grad_output`` rather than
    copying it; the autograd engine clones on accumulation.
    """

    @staticmethod
    def forward(ctx, inp, memory_format):
        ctx.memory_format = memory_format
        return _clone_impl(inp, memory_format)

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out, None


def _allocate_preserve_format(inp: torch.Tensor) -> torch.Tensor:
    # Same strides are only valid for a non-overlapping dense layout.
    if torch.ops.aten.is_non_overlapping_and_dense(inp):
        return torch.empty_strided(
            inp.size(), inp.stride(), dtype=inp.dtype, device=inp.device
        )
    return torch.empty_like(inp, memory_format=torch.preserve_format)


def _launch_copy(src: torch.Tensor, dst: torch.Tensor):
    n_elements = src.numel()
    block_size = _clone_block_size(n_elements, src.element_size())
    # Past this point tile offsets can overflow int32.
    wide = n_elements + block_size > 2**31 - 1
    with torch_device_fn.device(src.device):
        _flat_clone_kernel[_clone_grid(n_elements, block_size)](
            src,
            dst,
            n_elements,
            block_size,
            n_elements % block_size != 0,
            wide,
        )


def _is_fake_or_meta(inp: torch.Tensor) -> bool:
    """Whether ``inp`` has metadata only (FakeTensor or meta, no storage)."""
    return inp.is_meta or hasattr(inp, "fake_mode")


def _clone_meta(inp: torch.Tensor, memory_format: torch.memory_format) -> torch.Tensor:
    """Allocate the output for a metadata-only input without launching kernels."""
    if memory_format == torch.preserve_format:
        return _allocate_preserve_format(inp)
    return torch.empty_like(inp, memory_format=memory_format)


def _clone_impl(inp: torch.Tensor, memory_format: torch.memory_format):
    # CPU/non-accelerator tensors bypass Triton and keep their requested layout.
    if inp.device.type != runtime.device.name:
        if memory_format == torch.preserve_format:
            out = _allocate_preserve_format(inp)
        else:
            out = torch.empty_like(inp, memory_format=memory_format)
        out.copy_(inp)
        return out

    if inp.numel() == 0:
        if memory_format == torch.preserve_format:
            return _allocate_preserve_format(inp)
        return torch.empty_like(inp, memory_format=memory_format)

    # FakeTensor/meta inputs have no storage to launch on.
    if _is_fake_or_meta(inp):
        return _clone_meta(inp, memory_format)

    # No complex dtype in Triton: copy interleaved real/imag via view_as_real.
    # The storage of a view that carries a lazy conjugate or negative bit holds the
    # values without the bit, and the kernels below would copy it as it is. copy_ hands
    # such a view to the native kernel, which applies the bit. The dispatcher materialises
    # the view through clone before an operator that has no kernel of its own for the bit.
    lazy_bits = inp.is_conj() or inp.is_neg()

    if inp.is_complex():
        if memory_format == torch.preserve_format:
            out = _allocate_preserve_format(inp)
            if not lazy_bits and (
                inp.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(inp)
            ):
                _launch_copy(torch.view_as_real(inp), torch.view_as_real(out))
            else:
                out.copy_(inp)
            return out

        if memory_format == torch.contiguous_format:
            out = torch.empty_like(inp, memory_format=torch.contiguous_format)
            if not lazy_bits and inp.is_contiguous():
                _launch_copy(torch.view_as_real(inp), torch.view_as_real(out))
            else:
                # copy_ avoids recursing back into clone for strided inputs.
                out.copy_(inp)
            return out

        # Other memory formats: fall back to native copy.
        out = torch.empty(inp.size(), dtype=inp.dtype, device=inp.device)
        out = out.to(memory_format=memory_format)
        out.copy_(inp)
        return out

    if memory_format == torch.preserve_format:
        out = _allocate_preserve_format(inp)
        # Same layout on both sides, so a flat storage copy is valid.
        if not lazy_bits and (
            inp.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(inp)
        ):
            _launch_copy(inp, out)
        else:
            out.copy_(inp)
        return out

    if memory_format == torch.contiguous_format:
        out = torch.empty_like(inp, memory_format=torch.contiguous_format)
        if not lazy_bits and inp.is_contiguous():
            _launch_copy(inp, out)
        else:
            out.copy_(inp)
        return out

    out = torch.empty(inp.size(), dtype=inp.dtype, device=inp.device)
    out = out.to(memory_format=memory_format)
    out.copy_(inp)
    return out


def clone(inp: torch.Tensor, memory_format: Optional[torch.memory_format] = None):
    """
    Returns a copy of the input tensor.

    Args:
        inp: The input tensor to clone.
        memory_format: The desired memory format of the returned tensor.
            Default is torch.preserve_format.
    """
    logger.debug("GEMS_ASCEND CLONE")

    if memory_format is None:
        memory_format = torch.preserve_format

    # Autograd node so the output carries a grad_fn.
    out = _CloneFunction.apply(inp, memory_format)
    return out
