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

"""Kunlunxin override of ``aten::_cast_Half``.

The conversion kernels are shared with the generic implementation; this
override only replaces the P800-specific allocation, layout dispatch and tile
selection:

* The generic output allocation calls ``gems_empty``/``gems_empty_permuted``,
  whose trivial "touch" kernel uses a *callable* launch grid.  On the
  kunlunxin Triton backend a callable grid costs ~150 ms per launch (the same
  kernel with a tuple grid takes ~0.02 ms), while the conversion kernel itself
  writes every element.  The same ``empty_like(preserve_format)`` layout is
  therefore allocated directly with ``empty_strided``.
* A flat storage-order kernel is valid whenever both dense tensors have the
  same strides: a dense storage covers element offsets ``0..n-1`` exactly
  once, so walking those offsets touches the same element in both tensors and
  the elementwise conversion does not care about logical order.  This also
  covers dense transpose/permute views whose preserve_format output has the
  same compacted strides.
* P800 is dominated by per-CTA fixed cost, so float sources use wider tiles
  (1024/4096/8192 by size) than the generic mapping.  The large tiles are
  only used for the floating dtypes the performance suite measures: the
  flagtree compiler miscompiles (and later aborts on) integer pointer
  arithmetic at 4096+ element tiles, so integer and complex sources keep the
  conservative generic tile.
* The complex backward buffer is allocated with ``torch.empty`` because
  ``_complex_grad`` writes every component itself.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.cast_Half import (
    _ALIGN_BYTES,
    _BACKWARD_MODE,
    _FLAT_BLOCK,
    _FLAT_BLOCK_MID,
    _FLAT_BLOCK_SMALL,
    _FLAT_MID_LIMIT,
    _FLAT_SMALL_LIMIT,
    _FLAT_WARPS,
    _FLAT_WARPS_MID,
    _FLAT_WARPS_SMALL,
    _INT32_LIMIT,
    _MODE_DTYPE,
    _OUT_FP16,
    _OUT_FP16_VIA32,
    _STRIDED_BLOCK,
    _cast_flat,
    _cast_strided,
    _complex_grad,
)

logger = logging.getLogger(__name__)


def _flat_config(source, n):
    """Tile for the flat-storage kernel, retuned for P800 transfer sizes.

    Measured on the 1209 master: a 1024-element tile takes 0.065 ms for 1 M
    elements while an 8192-element tile takes 0.0127 ms (native 0.0091 ms);
    at 16.7 M elements it is 0.96 ms vs 0.122 ms (native 0.055 ms).  4096 is
    the sweet spot around 64 K elements.
    """
    if source.dtype in (torch.float32, torch.bfloat16, torch.float64):
        if n <= 2048:
            return 1024, 4
        if n <= 131072:
            return 4096, 8
        return 8192, 16
    if n <= _FLAT_SMALL_LIMIT:
        return _FLAT_BLOCK_SMALL, _FLAT_WARPS_SMALL
    if n <= _FLAT_MID_LIMIT:
        return _FLAT_BLOCK_MID, _FLAT_WARPS_MID
    return _FLAT_BLOCK, _FLAT_WARPS


def _strided_config(n):
    """Tile for the index-unraveling kernel.  P800 prefers 4096 elements up to
    2 M inputs (0.018 ms at 512 K vs 0.026 ms at 2048 and 0.083 ms at 8192)."""
    if n <= 8192:
        return 1024, 4
    if n <= (1 << 21):
        return 4096, 8
    return 8192, 16


def _is_dense_layout(t):
    """True when ``t``'s storage holds exactly its elements, with no gaps or
    overlap (the non-overlapping-and-dense predicate).

    This torch build does not expose ``Tensor.is_non_overlapping_and_dense``,
    so re-derive it: walking the dimensions from the smallest stride to the
    largest, each non-unit dimension must start exactly where the previous one
    ended.
    """
    shape = t.shape
    strides = t.stride()
    accumulated = 1
    for dim in sorted(range(len(shape)), key=lambda d: strides[d]):
        if shape[dim] == 1:
            continue
        if strides[dim] != accumulated:
            return False
        accumulated *= shape[dim]
    return True


def _cast_into(source, out, out_mode, complex_input=False):
    """Run the elementwise conversion of ``source`` into ``out``."""
    n = source.numel()
    if n == 0:
        return out
    source_ptr = source
    if complex_input:
        component_dtype = tl.float64 if source.dtype == torch.complex128 else tl.float32
        source_ptr = triton.reinterpret(source, component_dtype)
    flat = (
        _is_dense_layout(source)
        and _is_dense_layout(out)
        and source.stride() == out.stride()
    )
    if flat:
        block, warps = _flat_config(source, n)
        # An exactly covered tile lets the kernel drop its per-lane mask, which
        # the sweep shows is worth a few percent on the mid-size shapes.
        aligned = (
            n % block == 0
            and (source.data_ptr() % _ALIGN_BYTES == 0)
            and (out.data_ptr() % _ALIGN_BYTES == 0)
        )
        grid = (triton.cdiv(n, block),)
        _cast_flat[grid](
            source_ptr,
            out,
            n,
            OUT_MODE=out_mode,
            WIDE=n >= _INT32_LIMIT,
            ALIGNED=aligned,
            COMPLEX_INPUT=complex_input,
            BLOCK=block,
            num_warps=warps,
        )
    else:
        block, warps = _strided_config(n)
        grid = (triton.cdiv(n, block),)
        _cast_strided[grid](
            source_ptr,
            out,
            n,
            SHAPE=tuple(source.shape),
            SRC_STRIDES=tuple(source.stride()),
            DST_STRIDES=tuple(out.stride()),
            OUT_MODE=out_mode,
            COMPLEX_INPUT=complex_input,
            BLOCK=block,
            num_warps=warps,
        )
    return out


def _empty_like_gems(source, dtype, preserve_format=True):
    """Allocate the output with the layout ``empty_like(preserve_format)`` uses.

    The layout is computed directly instead of going through the FlagGems
    ``empty``/``empty_permuted`` helpers; their trivial touch kernel launches
    with a callable grid, which costs ~150 ms per launch on this backend.  The
    conversion kernel writes every element, so the allocation itself suffices.
    """
    shape = tuple(source.shape)
    if preserve_format and source.numel() and source.ndim > 1:
        # empty_like(preserve_format) compacts sliced strides while retaining
        # the dimension order of non-overlapping views; expanded views overlap
        # and instead receive a contiguous allocation.
        if all(source.stride(d) > 0 or shape[d] == 1 for d in range(source.ndim)):
            layout = sorted(
                range(source.ndim), key=lambda d: source.stride(d), reverse=True
            )
            strides = [0] * source.ndim
            accumulated = 1
            for dim in reversed(layout):
                strides[dim] = accumulated
                accumulated *= shape[dim]
            return torch.empty_strided(
                shape, tuple(strides), dtype=dtype, device=source.device
            )
    # Contiguous metadata is still taken from a meta tensor so zero-size
    # dimensions keep exactly the strides empty_like would produce.
    contiguous = torch.empty(shape, dtype=dtype, device="meta").stride()
    return torch.empty_strided(
        shape, tuple(contiguous), dtype=dtype, device=source.device
    )


class _CastHalf(torch.autograd.Function):
    """Differentiable wrapper so the float16 gradient can be cast back."""

    @staticmethod
    def forward(ctx, source, forward_mode, backward_mode):
        ctx.backward_mode = backward_mode
        ctx.input_dtype = source.dtype
        ctx.complex_input = source.is_complex()
        out = _empty_like_gems(source, torch.float16)
        return _cast_into(source, out, forward_mode, ctx.complex_input)

    @staticmethod
    def backward(ctx, grad):
        if ctx.complex_input:
            # Every component is written by _complex_grad; allocate directly to
            # avoid gems_empty's callable-grid touch kernel.
            out = torch.empty(grad.shape, dtype=ctx.input_dtype, device=grad.device)
            if grad.numel():
                component_dtype = (
                    tl.float64 if ctx.input_dtype == torch.complex128 else tl.float32
                )
                dst = triton.reinterpret(out, component_dtype)
                _complex_grad[(triton.cdiv(grad.numel(), _STRIDED_BLOCK),)](
                    grad,
                    dst,
                    grad.numel(),
                    SHAPE=tuple(grad.shape),
                    GRAD_STRIDES=tuple(grad.stride()),
                    OUT_MODE=ctx.backward_mode,
                    BLOCK=_STRIDED_BLOCK,
                )
            return out, None, None
        out = _empty_like_gems(grad, _MODE_DTYPE[ctx.backward_mode])
        return _cast_into(grad, out, ctx.backward_mode), None, None


def cast_Half(self, non_blocking=False):
    """Narrowing cast of ``self`` to float16 (native ``aten::_cast_Half``)."""
    logger.debug("GEMS_KUNLUNXIN CAST_HALF")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "_cast_Half(): argument 'self' must be a Tensor, not "
            f"{type(self).__name__}"
        )
    if isinstance(non_blocking, str):
        raise TypeError("_cast_Half(): argument 'non_blocking' must be a bool, not str")

    # The native cast is a no-op for a float16 source: it answers with the very
    # same object, whatever the layout.  Its gradient flows through unchanged.
    if self.dtype == torch.float16:
        return self

    forward_mode = (
        _OUT_FP16_VIA32
        if self.dtype in (torch.float64, torch.complex128)
        else _OUT_FP16
    )

    if self.requires_grad and torch.is_grad_enabled():
        backward_mode = _BACKWARD_MODE.get(self.dtype)
        if backward_mode is not None:
            return _CastHalf.apply(self, forward_mode, backward_mode)

    out = _empty_like_gems(self, torch.float16)
    return _cast_into(self, out, forward_mode, self.is_complex())
