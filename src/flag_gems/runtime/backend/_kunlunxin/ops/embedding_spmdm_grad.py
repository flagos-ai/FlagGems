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
"""Kunlunxin (XPU) override of ``embedding_spmdm_grad``.

The generic implementation builds the table gradient with
``tl.atomic_add`` into ``grad_embedding_table``.  ``tl.atomic_add`` on this
backend silently drops updates whenever two programs hit the same address
concurrently (measured on-device: every table row that receives more than one
bag keeps only a subset of the contributions; the accuracy tests fail on ~2-4%
of the rows and a dedicated probe reproduces the loss for *masked*,
*tail-masked-clamped* and *fully unmasked* variants alike).  There is therefore
no atomic-based formulation that can pass here.

This override computes the same sum without atomics, reusing the counting-sort
("CSR") machinery already proven in
``_kunlunxin/ops/_embedding_bag_dense_backward.py``:

1. map every sample to a **row block** ``g = index // BW`` (``G = cdiv(V, BW)``
   blocks, ``BW`` chosen so ``G <= 2048``);
2. stable counting-sort the samples by block (count -> per-tile prefix ->
   rank -> scatter), with the existing ``_ebdb_*`` kernels driven by the block
   ids instead of the row ids;
3. one program per ``(row, d-block)`` walks only its own block's sample list
   serially and accumulates the matching contributions in registers.  Every
   output row has exactly one writer, so no atomics are involved at all.

The weights gradient is conflict-free in the generic kernel as well, but its
``tl.load(..., mask=..., other=0.0)`` is not honoured on this backend, so it is
re-implemented with clamped loads + ``tl.where`` gating (same pattern as
``_embedding_bag_per_sample_weights_backward.py``).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._kunlunxin.ops._embedding_bag_dense_backward import (
    _ebdb_count_kernel,
    _ebdb_rank_kernel,
    _ebdb_scan_kernel,
    _ebdb_tile_prefix_kernel,
    _ebdb_tile_total_kernel,
)
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Reuse the embeddings-bag backward tiling constants: 128 rows / 128 samples
# per program for the count pass, 128-wide scan, 64 samples per rank program.
_ROWS_TILE = 128
_SAMP_TILE = 128
_RANK_TILE = 64

# Keep the number of row blocks bounded: the count pass is O(num_samples * G)
# and the row-gather pass is O(V * D * num_samples / G).  G = 2048 balances the
# two for the benchmark matrix (V in [1e3, 1.3e5], D in [32, 256]).
_MAX_ROW_BLOCKS = 2048

_BLOCK_D = 64
_BLOCK = 256
_NUM_WARPS = 1


@libentry()
@triton.jit
def _spmdm_grad_block_id_kernel(
    indices,
    block_ids,
    num_samples,
    BW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offs < num_samples
    safe = tl.minimum(offs, num_samples - 1)
    idx = tl.load(indices + safe).to(tl.int32)
    tl.store(block_ids + offs, idx // BW, mask=live)


@libentry()
@triton.jit
def _spmdm_grad_rows_kernel(
    order_ptr,
    start_ptr,
    counts_ptr,
    indices_ptr,
    grad_ptr,
    weights_ptr,
    out_ptr,
    embedding_dim,
    bag_size,
    stride_indices_batch,
    stride_indices_bag,
    stride_grad_batch,
    stride_weights_batch,
    stride_weights_bag,
    stride_out_row,
    HAS_WEIGHTS: tl.constexpr,
    BW: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One program per ``(row, d-block)``: accumulate the row's samples."""
    row = tl.program_id(0)
    block_d = tl.program_id(1)

    offsets_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offsets_d < embedding_dim
    safe_d = tl.minimum(offsets_d, embedding_dim - 1)

    gid = row // BW
    start = tl.load(start_ptr + gid)
    count = tl.load(counts_ptr + gid)

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for k in range(count):
        k = k.to(tl.int32)
        sample = tl.load(order_ptr + start + k).to(tl.int32)
        bag = sample // bag_size
        position = sample - bag * bag_size
        value = tl.load(
            indices_ptr + bag * stride_indices_batch + position * stride_indices_bag
        ).to(tl.int32)
        match = value == row
        # Clamp the (rare) non-matching lanes onto sample 0; the payload is
        # gated below, so only the address needs to be legal.
        g_sample = tl.where(match, sample, 0)
        g_bag = g_sample // bag_size
        g_pos = g_sample - g_bag * bag_size
        grad = tl.load(grad_ptr + g_bag * stride_grad_batch + safe_d).to(tl.float32)
        if HAS_WEIGHTS:
            scale = tl.load(
                weights_ptr + g_bag * stride_weights_batch + g_pos * stride_weights_bag
            ).to(tl.float32)
            grad = grad * scale
        acc += tl.where(match & mask_d, grad, 0.0)

    tl.store(out_ptr + row * stride_out_row + offsets_d, acc, mask=mask_d)


@libentry()
@triton.jit
def _spmdm_grad_weights_kernel(
    grad_ptr,
    table_ptr,
    indices_ptr,
    out_ptr,
    num_embeddings,
    embedding_dim,
    bag_size,
    stride_table_row,
    stride_table_dim,
    stride_indices_batch,
    stride_indices_bag,
    stride_grad_batch,
    stride_out_batch,
    stride_out_bag,
    NUM_D_BLOCKS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One program per sample: ``<grad_output[bag], table[index]>``."""
    sample = tl.program_id(0)
    bag = sample // bag_size
    position = sample - bag * bag_size
    index = tl.load(
        indices_ptr + bag * stride_indices_batch + position * stride_indices_bag
    ).to(tl.int32)
    valid = (index >= 0) & (index < num_embeddings)
    index = tl.where(valid, index, 0)

    result = 0.0
    for block in range(NUM_D_BLOCKS):
        offsets_d = block * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offsets_d < embedding_dim
        safe_d = tl.minimum(offsets_d, embedding_dim - 1)
        table = tl.load(
            table_ptr + index * stride_table_row + safe_d * stride_table_dim
        ).to(tl.float32)
        grad = tl.load(grad_ptr + bag * stride_grad_batch + safe_d).to(tl.float32)
        table = tl.where(mask_d, table, 0.0)
        grad = tl.where(mask_d, grad, 0.0)
        result += tl.sum(table * grad)

    tl.store(
        out_ptr + bag * stride_out_batch + position * stride_out_bag,
        tl.where(valid, result, 0.0),
    )


def _block_d(embedding_dim: int) -> int:
    return min(max(triton.next_power_of_2(embedding_dim), _BLOCK_D), 64)


def _build_block_index(indices_flat, n_samples, num_weights):
    """Stable counting-sort of samples by row block (atomic-free).

    Returns ``(counts, start, order, n_rows_pad)`` with the same contract as
    ``_embedding_bag_dense_backward._build_csr`` but at block granularity.
    """
    device = indices_flat.device
    n_rows_pad = max(_ROWS_TILE, triton.next_power_of_2(num_weights))
    n_samp_tiles = triton.cdiv(n_samples, _SAMP_TILE)
    counts = torch.empty(n_rows_pad, dtype=torch.int32, device=device)
    start = torch.empty(n_rows_pad, dtype=torch.int32, device=device)
    tile_count = torch.empty(
        n_samp_tiles * n_rows_pad, dtype=torch.int32, device=device
    )
    prefix = torch.empty(n_samp_tiles * n_rows_pad, dtype=torch.int32, device=device)
    n_row_blocks = n_rows_pad // _ROWS_TILE
    _ebdb_count_kernel[(n_samp_tiles, n_row_blocks)](
        indices_flat,
        tile_count,
        n_samples,
        num_weights,
        -1,
        NWP=n_rows_pad,
        BW=_ROWS_TILE,
        NS=_SAMP_TILE,
    )
    n_tiles_buf = torch.full(
        (n_rows_pad,), n_samp_tiles, dtype=torch.int32, device=device
    )
    _ebdb_tile_prefix_kernel[(n_samp_tiles, n_row_blocks)](
        tile_count,
        prefix,
        n_tiles_buf,
        NWP=n_rows_pad,
        BW=_ROWS_TILE,
    )
    _ebdb_tile_total_kernel[(n_row_blocks,)](
        tile_count,
        counts,
        n_tiles_buf,
        NWP=n_rows_pad,
        BW=_ROWS_TILE,
    )
    _ebdb_scan_kernel[(1,)](counts, start, TILE=n_rows_pad)
    n_rank_blocks = triton.cdiv(n_samples, _RANK_TILE)
    order = torch.empty(
        n_samples + n_rank_blocks * _RANK_TILE, dtype=torch.int32, device=device
    )
    _ebdb_rank_kernel[(n_rank_blocks,)](
        indices_flat,
        start,
        prefix,
        order,
        n_samples,
        num_weights,
        -1,
        NWP=n_rows_pad,
        TS=_RANK_TILE,
        NS=_SAMP_TILE,
    )
    return counts, start, order, n_rows_pad


def embedding_spmdm_grad(
    grad_output: torch.Tensor,
    embedding_table: torch.Tensor,
    indices: torch.Tensor,
    per_sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return ``(grad_embedding_table, grad_per_sample_weights)``."""
    from flag_gems.ops.embedding_spmdm_grad import (
        _validate_embedding_spmdm_grad_inputs,
        _validate_grad_output,
    )

    logger.debug("GEMS_KUNLUNXIN EMBEDDING_SPMDM_GRAD")
    num_embeddings, embedding_dim, batch_size, bag_size = (
        _validate_embedding_spmdm_grad_inputs(
            embedding_table, indices, per_sample_weights
        )
    )
    _validate_grad_output(grad_output, embedding_table, batch_size, embedding_dim)

    device = embedding_table.device
    n_samples = batch_size * bag_size
    indices_flat = indices.reshape(-1)
    if not indices_flat.is_contiguous():
        indices_flat = indices_flat.contiguous()

    grad = grad_output.contiguous()
    has_weights = per_sample_weights is not None
    weights_arg = per_sample_weights if has_weights else embedding_table
    weights_strides = per_sample_weights.stride() if has_weights else (0, 0)

    # Row-block partition: keep the counting pass bounded (<= _MAX_ROW_BLOCKS
    # blocks) while keeping the per-row sample lists short.
    bw = max(1, triton.next_power_of_2(triton.cdiv(num_embeddings, _MAX_ROW_BLOCKS)))
    num_blocks = triton.cdiv(num_embeddings, bw)

    grad_embedding_table = torch.empty(
        (num_embeddings, embedding_dim),
        dtype=embedding_table.dtype,
        device=device,
    )

    with torch_device_fn.device(device):
        block_ids = torch.empty(n_samples, dtype=torch.int32, device=device)
        _spmdm_grad_block_id_kernel[(triton.cdiv(n_samples, _BLOCK),)](
            indices_flat,
            block_ids,
            n_samples,
            BW=bw,
            BLOCK=_BLOCK,
        )
        counts, start, order, _ = _build_block_index(block_ids, n_samples, num_blocks)
        rows_block_d = _block_d(embedding_dim)
        _spmdm_grad_rows_kernel[(num_embeddings, -(-embedding_dim // rows_block_d))](
            order,
            start,
            counts,
            indices,
            grad,
            weights_arg,
            grad_embedding_table,
            embedding_dim,
            bag_size,
            *indices.stride(),
            grad.stride(0),
            *weights_strides,
            grad_embedding_table.stride(0),
            HAS_WEIGHTS=has_weights,
            BW=bw,
            BLOCK_D=rows_block_d,
            num_warps=_NUM_WARPS,
        )

    if per_sample_weights is None:
        return grad_embedding_table, None

    grad_per_sample_weights = torch.empty(
        per_sample_weights.shape,
        dtype=per_sample_weights.dtype,
        device=device,
    )
    weights_block_d = _block_d(embedding_dim)
    num_d_blocks = triton.cdiv(embedding_dim, weights_block_d)
    with torch_device_fn.device(device):
        _spmdm_grad_weights_kernel[(n_samples,)](
            grad,
            embedding_table,
            indices,
            grad_per_sample_weights,
            num_embeddings,
            embedding_dim,
            bag_size,
            embedding_table.stride(0),
            embedding_table.stride(1),
            *indices.stride(),
            grad.stride(0),
            *grad_per_sample_weights.stride(),
            NUM_D_BLOCKS=num_d_blocks,
            BLOCK_D=weights_block_d,
            num_warps=_NUM_WARPS,
        )
    return grad_embedding_table, grad_per_sample_weights


__all__ = ["embedding_spmdm_grad"]
