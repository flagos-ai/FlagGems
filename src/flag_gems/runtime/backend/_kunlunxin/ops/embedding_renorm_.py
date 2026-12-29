# Copyright 2026, The FlagOS Contributors.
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

from flag_gems.ops.embedding_renorm_ import (
    embedding_renorm_ as _generic_embedding_renorm_,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# On this backend a kernel that reduces over one embedding row and then writes
# the scaled row back pays two fixed costs: roughly 150 ns per program (the
# scattered one-program-per-index layout needs ~25k programs for the common
# half-table index count) and a layout conversion when vector stores follow a
# tl.sum. Measured over the benchmark table sizes that made a 7-9 ms operation.
# When the indexed set covers a sizeable part of the table it is far cheaper to
# mark the referenced rows and rewrite the whole table with row-major tiles:
# ~0.5 ms for the largest benchmark shape. Rows that are not referenced (or are
# already within max_norm) are multiplied by exactly 1.0 and written back
# unchanged, which round-trips float16/bfloat16/float32 bit-exactly.
_ROWS_PER_TILE = 32
_TILE_ELEMS = 16384
_MAX_BLOCK = 1024
# Dense rewriting wins once the index list covers at least 1/8 of the table.
_DENSE_MIN_COVERAGE = 8


@libentry()
@triton.jit(do_not_specialize=["idx_stride", "num_embeddings"])
def _embedding_renorm_prepare_indices_kernel(
    idx_ptr,
    out_ptr,
    status_ptr,
    n,
    idx_stride,
    num_embeddings,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    idx = tl.load(idx_ptr + offs.to(tl.int64) * idx_stride, mask=mask, other=0).to(
        tl.int64
    )
    bad = mask & ((idx < -num_embeddings) | (idx >= num_embeddings))
    if tl.sum(bad.to(tl.int32), axis=0) > 0:
        tl.store(status_ptr, 1)
    normalized = tl.where(idx < 0, idx + num_embeddings, idx)
    tl.store(out_ptr + offs, normalized, mask=mask)


@libentry()
@triton.jit
def _embedding_renorm_mark_kernel(mask_ptr, idx_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    # Duplicate indices store the same value, so the plain store needs no
    # atomic: every writer leaves the byte at 1.
    tl.store(mask_ptr + idx, 1, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["max_norm"])
def _embedding_renorm_rows_kernel(
    weight_ptr,
    mask_ptr,
    row_base,
    row_stride,
    N: tl.constexpr,
    max_norm,
    norm_type: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = (row_base + pid * R + tl.arange(0, R)).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    ptrs = weight_ptr + rows[:, None] * row_stride + offs[None, :]

    x = tl.load(ptrs).to(tl.float32)
    if norm_type == 2.0:
        norm = tl.sqrt(tl.sum(x * x, axis=1))
    elif norm_type == 1.0:
        norm = tl.sum(tl.abs(x), axis=1)
    else:
        abs_x = tl.abs(x)
        powed = tl.where(abs_x > 0.0, tl.exp(norm_type * tl.log(abs_x)), 0.0)
        norm = tl.exp((1.0 / norm_type) * tl.log(tl.sum(powed, axis=1)))

    selected = tl.load(mask_ptr + rows) != 0
    # Rows outside the index list keep scale == 1.0 and are rewritten verbatim.
    scale = tl.where(selected & (norm > max_norm), max_norm / (norm + 1e-7), 1.0)
    tl.store(ptrs, x * scale[:, None])


def _row_tiles(num_embeddings, block):
    """Split the table into exact row tiles, largest tile first.

    A partial tail tile would need a per-row store mask to avoid writing past
    the table, and masked vector stores lower poorly here. Covering every row
    with whole tiles avoids that; table sizes that cannot be decomposed into
    tiles of at least two rows keep the generic kernel.
    """
    tiles = []
    offset = 0
    remaining = num_embeddings
    for rows in (_ROWS_PER_TILE, 16, 8, 4, 2):
        if rows * block > _TILE_ELEMS:
            continue
        count = remaining // rows
        if count:
            tiles.append((offset, count, rows))
            offset += count * rows
            remaining -= count * rows
    return tiles if remaining == 0 else None


def embedding_renorm_(weight, indices, max_norm, norm_type):
    logger.debug("GEMS_KUNLUNXIN EMBEDDING_RENORM_")
    assert weight.dim() == 2, "embedding_renorm_ expects a 2D weight matrix"

    num_embeddings, N = weight.shape
    flat_indices = indices.flatten()
    num_idx = flat_indices.numel()

    # Materialize a contiguous, normalized copy of the indices before any
    # device store. flatten() can preserve a non-unit stride (e.g. [::2]),
    # which the dense mark kernel cannot walk with a unit-stride pointer.
    # Match ATen: negative entries in [-num_embeddings, 0) wrap, and entries
    # outside [-num_embeddings, num_embeddings) raise IndexError before the
    # weight or mask is touched.
    if num_idx > 0:
        prepared_indices = torch.empty(
            num_idx, dtype=torch.int64, device=indices.device
        )
        status = torch.zeros(1, dtype=torch.int32, device=indices.device)
        with torch_device_fn.device(weight.device):
            _embedding_renorm_prepare_indices_kernel[(triton.cdiv(num_idx, 1024),)](
                flat_indices,
                prepared_indices,
                status,
                num_idx,
                flat_indices.stride(0),
                num_embeddings,
                BLOCK=1024,
            )
        if int(status.item()) != 0:
            raise IndexError("index out of range in self")
    else:
        prepared_indices = flat_indices

    # Mirror the generic wrapper's autograd bridge: the dense tiled path and
    # the empty early-return mutate the weight without a grad_fn, so delegate
    # differentiable calls to the generic path (which routes through
    # EmbeddingRenormFunction) before taking either shortcut.
    if (
        isinstance(weight, torch.Tensor)
        and weight.requires_grad
        and torch.is_grad_enabled()
    ):
        return _generic_embedding_renorm_(weight, prepared_indices, max_norm, norm_type)

    if num_idx == 0 or N == 0 or num_embeddings == 0:
        return weight

    # The dense path needs full rows (no column mask) and unit column stride
    # so the tile stays a dense row-major sweep; everything else keeps the
    # generic sorted-dedup kernel.
    block = triton.next_power_of_2(N)
    dense = (
        N == block
        and block <= _MAX_BLOCK
        and weight.stride(1) == 1
        and num_idx * _DENSE_MIN_COVERAGE >= num_embeddings
    )
    if not dense:
        return _generic_embedding_renorm_(weight, prepared_indices, max_norm, norm_type)

    # Cover the table with whole row tiles; a partial tail tile cannot store
    # the last rows without a per-row store mask, which lowers poorly here.
    tiles = _row_tiles(num_embeddings, block)
    if tiles is None:
        return _generic_embedding_renorm_(weight, prepared_indices, max_norm, norm_type)

    mask = torch.zeros(num_embeddings, dtype=torch.uint8, device=weight.device)
    max_norm = float(max_norm)
    norm_type = float(norm_type)

    with torch_device_fn.device(weight.device):
        _embedding_renorm_mark_kernel[(triton.cdiv(num_idx, 1024),)](
            mask, prepared_indices, num_idx, BLOCK=1024
        )
        for row_base, count, rows in tiles:
            _embedding_renorm_rows_kernel[(count,)](
                weight,
                mask,
                row_base,
                weight.stride(0),
                N,
                max_norm,
                norm_type,
                R=rows,
                BLOCK=block,
            )

    return weight
