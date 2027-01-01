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

"""Triton implementation of ``aten::_convert_indices_from_coo_to_csr``.

The operator consumes a rank-0/rank-1 COO row-index vector plus the row count
``size`` and returns the CSR row pointers, an integral tensor of length
``size + 1`` with ``out[0] == 0`` and ``out[r + 1] == out[r] + count(r)``.
It is the COO -> CSR index conversion used when a sparse COO tensor is turned
into a compressed row tensor.

For a sorted index vector every pointer is a closed-form lower bound::

    out[k] = #{ i : idx[i] < k }        for k in [0, size]

so the whole table is produced by one independent binary search per output
position: one kernel, no atomics, no scratch buffer. ``_convert_indices_from_coo_to_csr``
does not validate sortedness (the native operator does not either), so the
kernel evaluates the same lower-bound definition on any input value layout.

Each program owns ``BLOCK_K`` consecutive output positions. The index vector is
read through its strides, so a view with a non-zero storage offset is honoured
exactly like the native operator. ``size`` may exceed the index count: the
trailing rows simply stay empty.
"""

import logging
import warnings

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Index dtypes the native operator accepts; floats, bool and complex have no
# kernel and are rejected by the wrapper.
_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)

# Output positions per program. A small tile keeps every lane on its own
# dependent gather chain, which measured fastest for both short pointer tables
# and large index vectors (the kernel is latency-bound, not bandwidth-bound).
_BLOCK_K = 1024
# Eight warps match the 1024-wide tile (128 lanes per warp).
_NUM_WARPS = 8
# grid.x hardware limit (grid.y and grid.z are limited to 255 each); larger
# launches are rejected by the backend.
_MAX_GRID = 65535


@triton.jit
def _coo_to_csr_lower_bound_kernel(
    idx_ptr,
    out_ptr,
    n,
    size,
    stride,
    steps,
    BLOCK_K: tl.constexpr,
):
    # Two-dimensional launch: grid.x alone caps at 65535, i.e. ~67M output
    # positions at BLOCK_K = 1024, which large row counts can exceed.
    # Flattening the two program ids keeps one CTA per tile for any table
    # size.  A grid-stride loop is deliberately not used here:
    # gcu-compiler miscompiles a runtime-trip bisection loop nested inside
    # another runtime-trip loop -- from the second outer iteration on, the
    # search runs on a wrong key vector while the store addresses stay
    # correct.  Two-dimensional grids remove the nesting entirely.
    # Widen the tile index before scaling it: with grid.y up to 255 the flat
    # tile id can reach ~16.7M, and tile_id * BLOCK_K overflows int32 past
    # 2.1M tiles (i.e. > 2**31 output positions).
    tile_id = (tl.program_id(0) + tl.program_id(1) * tl.num_programs(0)).to(tl.int64)
    k = tile_id * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    lo = tl.zeros([BLOCK_K], dtype=tl.int64)
    hi = tl.zeros([BLOCK_K], dtype=tl.int64) + n

    for _ in range(steps):
        mid = (lo + hi) >> 1
        m = mid < n
        v = tl.load(idx_ptr + mid * stride, mask=m, other=0)
        c = m & (v.to(tl.int64) < k)
        lo = tl.where(c, mid + 1, lo)
        hi = tl.where(c, hi, mid)

    tl.store(out_ptr + k, lo.to(out_ptr.dtype.element_ty), mask=k <= size)


def _check_size(size):
    if isinstance(size, bool):
        # ``bool`` is an ``int`` subclass and reaches the native schema as 1/0.
        return int(size)
    if not isinstance(size, int):
        raise TypeError(
            "_convert_indices_from_coo_to_csr: size must be an int, got "
            f"{type(size).__name__}"
        )
    return size


def convert_indices_from_coo_to_csr(self, size, *, out_int32=False, out=None):
    """Convert a COO row-index vector into CSR row pointers.

    ``aten::convert_indices_from_coo_to_csr(Tensor self, int size,
    *, bool out_int32=False) -> Tensor``. The result has length ``size + 1``
    and is int64 unless ``out_int32=True``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 CONVERT_INDICES_FROM_COO_TO_CSR")
    inp = self
    if not isinstance(inp, torch.Tensor):
        raise TypeError(
            "_convert_indices_from_coo_to_csr: input must be a Tensor, got "
            f"{type(inp).__name__}"
        )
    if inp.dtype not in _INT_DTYPES:
        raise RuntimeError(
            f"_convert_indices_from_coo_to_csr not implemented for '{inp.dtype}'"
        )
    if inp.dim() > 1:
        raise RuntimeError(
            "_convert_indices_from_coo_to_csr: expected a 0-D or 1-D index "
            f"tensor, got a {inp.dim()}-D tensor"
        )
    if not isinstance(out_int32, bool):
        raise TypeError(
            "_convert_indices_from_coo_to_csr: out_int32 must be a bool, got "
            f"{type(out_int32).__name__}"
        )
    size = _check_size(size)
    if size < 0:
        raise RuntimeError(f"Trying to create tensor with negative dimension {size}")

    n = inp.numel()
    if size == 0 and n != 0:
        # Nothing can be stored in a zero-row table; the native operator
        # corrupts memory here instead of reporting the invalid geometry.
        raise RuntimeError(
            "_convert_indices_from_coo_to_csr: a non-empty index tensor needs "
            "size >= 1"
        )

    out_dtype = torch.int32 if out_int32 else torch.int64
    if out is None:
        out = torch.empty(size + 1, dtype=out_dtype, device=inp.device)
    else:
        if out.dtype != out_dtype:
            raise RuntimeError(
                f"Expected out tensor to have dtype {out_dtype}, but got {out.dtype}"
            )
        if out.numel() != size + 1:
            out.resize_(size + 1)

    # A non-contiguous out buffer is written through a contiguous staging
    # buffer: the kernel addresses the output linearly, and the native kernel
    # silently ignores out strides, whereas the schema promises a correct write.
    target = out
    staging = None
    if not out.is_contiguous():
        staging = torch.empty(size + 1, dtype=out_dtype, device=inp.device)
        target = staging

    # Cap each grid dimension at the hardware limit (grid.x 65535, grid.y 255)
    # and let grid.y carry the overflow so one CTA still owns exactly one
    # tile.  65535 * 255 tiles cover ~1.7e10 rows, far beyond any allocatable
    # output table.
    num_tiles = triton.cdiv(size + 1, _BLOCK_K)
    grid_x = min(num_tiles, _MAX_GRID)
    grid_y = triton.cdiv(num_tiles, grid_x)
    grid = (grid_x, grid_y)
    _coo_to_csr_lower_bound_kernel[grid](
        inp,
        target,
        n,
        size,
        inp.stride(0) if inp.dim() == 1 else 1,
        n.bit_length(),
        BLOCK_K=_BLOCK_K,
        num_warps=_NUM_WARPS,
    )
    if staging is not None:
        out.copy_(staging)
    return out


def convert_indices_from_coo_to_csr_out(self, size, *, out_int32=False, out):
    """``aten::_convert_indices_from_coo_to_csr.out``: write into ``out``."""
    logger.debug("GEMS_ENFLAME_GCU400 CONVERT_INDICES_FROM_COO_TO_CSR_OUT")
    if not isinstance(out, torch.Tensor):
        raise TypeError(
            "_convert_indices_from_coo_to_csr.out: out must be a Tensor, got "
            f"{type(out).__name__}"
        )
    return convert_indices_from_coo_to_csr(self, size, out_int32=out_int32, out=out)


def _convert_indices_from_coo_to_csr(self, size, *, out_int32=False, out=None):
    warnings.warn(
        "_convert_indices_from_coo_to_csr is deprecated "
        "and will be removed in a future release; "
        "use convert_indices_from_coo_to_csr instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return convert_indices_from_coo_to_csr(self, size, out_int32=out_int32, out=out)


def _convert_indices_from_coo_to_csr_out(self, size, *, out_int32=False, out):
    warnings.warn(
        "_convert_indices_from_coo_to_csr_out is deprecated "
        "and will be removed in a future release; "
        "use convert_indices_from_coo_to_csr_out instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return convert_indices_from_coo_to_csr_out(self, size, out_int32=out_int32, out=out)
