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

from .cast_Byte import _infer_dense_strides, _row_partition, _uniform_multiple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# XPU3 override of aten::_cast_Short.
#
# Same two problems as the sibling _cast_Byte override, plus the tile size:
#
#  * `empty_like(self)` Preserve semantics are not honoured by the vendor
#    runtime for strided inputs that are not non-overlapping-and-dense, so the
#    generic op reports contiguous output strides where the reference keeps the
#    dense-ified layout (`infer_dense_strides`).  This override allocates the
#    reference layout itself and reuses cast_Byte's layout analysis
#    (_uniform_multiple / _row_partition).
#  * the generic `_cast_flat_kernel` is always masked and runs with the default
#    codegen options.  Measured at 16.7M fp32: 1.09ms generic vs 0.108ms with an
#    unmasked BLOCK=65536 tile (torch: 0.157ms).  The mask costs ~2x, the
#    1024-wide tile most of the rest, and `isCloseMemoryAsync=False` keeps the
#    unrolled copy deterministic (same flag the other kunlunxin overrides use).
#
# Non-overlapping-and-dense inputs (contiguous, transposed, channels_last,
# permuted) keep their strides in the output, so the flat storage order is the
# same for input and output and one unmasked linear pass is exact.
_FLAT_TILE_BIG = 65536
_FLAT_TILE_MID = 32768
_FLAT_TILE_SMALL = 8192
_FLAT_BSL = 16384
_FLAT_UNROLL = 16
_FAST_LAUNCH = dict(
    num_warps=4,
    buffer_size_limit=_FLAT_BSL,
    unroll_num=_FLAT_UNROLL,
    isCloseMemoryAsync=False,
)


@triton.jit
def _cast_short_value(x, FROM_FP8: tl.constexpr):
    # Same conversion chain as the generic kernel: f32/f64 truncate through
    # int32 (the XPU fptosi saturates like the vendor cast), fp8 widens first.
    if FROM_FP8:
        return x.to(tl.float32).to(tl.int32).to(tl.int16)
    return x.to(tl.int32).to(tl.int16)


@triton.jit
def _cast_short_flat_kernel(
    X, Y, N, MULT: tl.constexpr, FROM_FP8: tl.constexpr, BLOCK: tl.constexpr
):
    # MULT == 1 is the non-overlapping-and-dense case.  MULT == c > 1 is a
    # uniform subsample (x[::2], x[:, ::2]): the dense output index maps to
    # c * out_flat in the input, so it stays a single affine pass.
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(X + offsets * MULT, mask, other=0)
    tl.store(Y + offsets, _cast_short_value(x, FROM_FP8), mask)


@triton.jit
def _cast_short_flat_kernel_unmasked(X, Y, FROM_FP8: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets)
    tl.store(Y + offsets, _cast_short_value(x, FROM_FP8))


@triton.jit
def _cast_short_row_kernel(
    X,
    Y,
    SHAPE: tl.constexpr,
    X_STRIDES: tl.constexpr,
    Y_STRIDES: tl.constexpr,
    ROW_DIM: tl.constexpr,
    ROW_LEN: tl.constexpr,
    NCOL_BLOCKS: tl.constexpr,
    FROM_FP8: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program copies BLOCK consecutive columns of one "row" along the dense
    # output's stride-1 dimension; the row index is decomposed with scalar
    # arithmetic so no per-lane div/mod is emitted (see cast_Byte for the
    # XPUTC-8029/XPUTC-7980 background on scatter/gather formulations).
    pid = tl.program_id(0)
    row = pid // NCOL_BLOCKS
    col_block = pid % NCOL_BLOCKS
    src_base = 0
    dst_base = 0
    remaining = row
    for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
        if dim != ROW_DIM:
            idx = remaining % SHAPE[dim]
            src_base += idx * X_STRIDES[dim]
            dst_base += idx * Y_STRIDES[dim]
            remaining //= SHAPE[dim]
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < ROW_LEN
    x = tl.load(X + src_base + cols * X_STRIDES[ROW_DIM], mask, other=0)
    tl.store(
        Y + dst_base + cols * Y_STRIDES[ROW_DIM],
        _cast_short_value(x, FROM_FP8),
        mask,
    )


def _flat_tile(numel):
    """Tile width for the linear kernel (tuned on XPU3 per transfer size)."""
    if numel >= 1 << 22:
        return _FLAT_TILE_BIG
    if numel >= 1 << 18:
        return _FLAT_TILE_MID
    if numel >= _FLAT_TILE_SMALL:
        return _FLAT_TILE_SMALL
    return max(1024, triton.next_power_of_2(numel))


def cast_Short(self, non_blocking=False):
    """Kunlunxin override of ``aten::_cast_Short``."""
    logger.debug("GEMS_KUNLUNXIN CAST_SHORT")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "_cast_Short(): argument 'self' must be a Tensor, not "
            + type(self).__name__
        )
    if not isinstance(non_blocking, (bool, int, float)):
        raise TypeError(
            "_cast_Short(): argument 'non_blocking' must be a bool, not "
            + type(non_blocking).__name__
        )

    # Same-dtype contract: the native operator returns the input object itself.
    if self.dtype == torch.int16:
        return self

    is_complex = self.is_complex()
    src = self
    if is_complex:
        # Casting complex -> real keeps the real part; .real is a zero-copy view
        # with doubled strides (and it materialises the lazy conjugate bit).
        src = src.real

    from_fp8 = src.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    n = src.numel()

    # The reference keeps the input strides for non-overlapping-and-dense
    # inputs, so storage order is shared and one linear pass is exact.  Complex
    # inputs are excluded: .real doubles every stride, so its storage holds the
    # imaginary parts too and the identity copy would be wrong.
    if not is_complex and (
        src.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(src)
    ):
        out = torch.empty_strided(
            src.size(), src.stride(), dtype=torch.int16, device=src.device
        )
        if n == 0:
            return out
        block = _flat_tile(n)
        if n % block == 0:
            _cast_short_flat_kernel_unmasked[(n // block,)](
                src, out, FROM_FP8=from_fp8, BLOCK=block, **_FAST_LAUNCH
            )
        else:
            _cast_short_flat_kernel[(triton.cdiv(n, block),)](
                src,
                out,
                n,
                1,
                FROM_FP8=from_fp8,
                BLOCK=block,
                **_FAST_LAUNCH,
            )
        return out

    # Match the reference output layout (empty_like Preserve -> infer_dense).
    # Derived from `self` so complex inputs use their own (undoubled) strides.
    strides = _infer_dense_strides(tuple(self.size()), self.stride())
    out = torch.empty_strided(src.size(), strides, dtype=torch.int16, device=src.device)
    if n == 0:
        return out

    mult = _uniform_multiple(tuple(src.size()), src.stride(), strides)
    if mult is None and n == 1:
        # Single-element views: the size-1 dimensions are skipped by
        # _uniform_multiple, and every stride addresses the same element.
        mult = 1
    if mult is not None:
        # Uniform subsample: single affine pass, output order == flat output.
        block = _flat_tile(n)
        _cast_short_flat_kernel[(triton.cdiv(n, block),)](
            src,
            out,
            n,
            mult,
            FROM_FP8=from_fp8,
            BLOCK=block,
            **_FAST_LAUNCH,
        )
    else:
        row_dim, row_len, rows, block, ncol = _row_partition(tuple(src.size()), strides)
        _cast_short_row_kernel[(rows * ncol,)](
            src,
            out,
            tuple(src.size()),
            src.stride(),
            tuple(strides),
            row_dim,
            row_len,
            ncol,
            FROM_FP8=from_fp8,
            BLOCK=block,
        )
    return out
