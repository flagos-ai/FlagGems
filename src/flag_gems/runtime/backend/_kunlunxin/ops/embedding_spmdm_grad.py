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
"""Kunlunxin override for ``embedding_spmdm_grad``.

The generic table-gradient kernel accumulates contributions with
``tl.atomic_add``. On this XPU backend floating-point ``tl.atomic_add`` is
unreliable: conflicting updates are silently dropped (nondeterministic
mismatches whenever two bag positions share an index), with or without a
lane mask.

The override keeps the generic validation and replaces both kernels:

* table gradient: a conflict-free gather, one program per (embedding row,
  d-block) scanning every (batch, bag) sample, with clamped loads and an
  arithmetic mask (no atomics, deterministic result);
* weights gradient: clamped loads with an arithmetic mask instead of masked
  ``tl.load(..., other=0.0)``, which on this XPU backend can return live
  memory for tail lanes when the embedding dimension is not a power of two.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.embedding_spmdm_grad import (
    _validate_embedding_spmdm_grad_inputs,
    _validate_grad_output,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["embedding_spmdm_grad"]


@libentry()
@triton.jit(
    do_not_specialize=[
        "num_samples",
        "embedding_dim",
        "bag_size",
        "stride_grad_batch",
        "stride_grad_dim",
        "stride_indices_batch",
        "stride_indices_bag",
        "stride_weights_batch",
        "stride_weights_bag",
        "stride_grad_table_row",
        "stride_grad_table_dim",
    ]
)
def _embedding_spmdm_grad_table_kernel(
    grad_output,
    indices,
    per_sample_weights,
    grad_embedding_table,
    num_samples,
    embedding_dim,
    bag_size,
    stride_grad_batch,
    stride_grad_dim,
    stride_indices_batch,
    stride_indices_bag,
    stride_weights_batch,
    stride_weights_bag,
    stride_grad_table_row,
    stride_grad_table_dim,
    HAS_WEIGHTS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Row-parallel, atomic-free embedding-table gradient.

    Each program owns one embedding row and a BLOCK_D slice of the embedding
    dimension, scans all ``batch * bag_size`` samples, and accumulates the
    grad_output rows whose index selects this row.
    """
    row = tl.program_id(0)
    block_d = tl.program_id(1)
    offsets_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offsets_d < embedding_dim
    safe_d = tl.minimum(offsets_d, embedding_dim - 1)

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for sample in range(0, num_samples):
        bag = sample // bag_size
        position = sample - bag * bag_size
        index = tl.load(
            indices + bag * stride_indices_batch + position * stride_indices_bag
        ).to(tl.int64)
        hit = index == row
        gv = tl.load(
            grad_output + bag * stride_grad_batch + safe_d * stride_grad_dim
        ).to(tl.float32)
        gv = tl.where(mask_d, gv, 0.0)
        if HAS_WEIGHTS:
            scale = tl.load(
                per_sample_weights
                + bag * stride_weights_batch
                + position * stride_weights_bag
            ).to(tl.float32)
            gv = gv * scale
        acc += tl.where(hit, gv, 0.0)

    tl.store(
        grad_embedding_table
        + row * stride_grad_table_row
        + offsets_d * stride_grad_table_dim,
        acc.to(grad_embedding_table.dtype.element_ty),
        mask=mask_d,
    )


@libentry()
@triton.jit(
    do_not_specialize=[
        "num_samples",
        "num_embeddings",
        "embedding_dim",
        "bag_size",
        "stride_grad_batch",
        "stride_grad_dim",
        "stride_table_row",
        "stride_table_dim",
        "stride_indices_batch",
        "stride_indices_bag",
        "stride_grad_weights_batch",
        "stride_grad_weights_bag",
    ]
)
def _embedding_spmdm_grad_weights_kernel(
    grad_output,
    embedding_table,
    indices,
    grad_per_sample_weights,
    num_embeddings,
    embedding_dim,
    bag_size,
    num_samples,
    stride_grad_batch,
    stride_grad_dim,
    stride_table_row,
    stride_table_dim,
    stride_indices_batch,
    stride_indices_bag,
    stride_grad_weights_batch,
    stride_grad_weights_bag,
    NUM_D_BLOCKS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Per-sample-weight gradient: dot(grad_output[bag], table[index])."""
    sample = tl.program_id(0)
    bag = sample // bag_size
    position = sample - bag * bag_size
    index = tl.load(
        indices + bag * stride_indices_batch + position * stride_indices_bag
    ).to(tl.int64)
    valid = (sample < num_samples) & (index >= 0) & (index < num_embeddings)
    safe_index = tl.where(valid, index, 0)
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for block in range(NUM_D_BLOCKS):
        offsets_d = block * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offsets_d < embedding_dim
        safe_d = tl.minimum(offsets_d, embedding_dim - 1)
        grad = tl.load(
            grad_output + bag * stride_grad_batch + safe_d * stride_grad_dim
        ).to(tl.float32)
        table = tl.load(
            embedding_table + safe_index * stride_table_row + safe_d * stride_table_dim
        ).to(tl.float32)
        accumulator += tl.where(mask_d & valid, grad * table, 0.0)

    result = tl.sum(accumulator, axis=0)
    tl.store(
        grad_per_sample_weights
        + bag * stride_grad_weights_batch
        + position * stride_grad_weights_bag,
        result.to(grad_per_sample_weights.dtype.element_ty),
        mask=sample < num_samples,
    )


def embedding_spmdm_grad(
    grad_output: torch.Tensor,
    embedding_table: torch.Tensor,
    indices: torch.Tensor,
    per_sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    logger.debug("GEMS_KUNLUNXIN EMBEDDING_SPMDM_GRAD")
    num_embeddings, embedding_dim, batch_size, bag_size = (
        _validate_embedding_spmdm_grad_inputs(
            embedding_table, indices, per_sample_weights
        )
    )
    _validate_grad_output(grad_output, embedding_table, batch_size, embedding_dim)

    num_samples = batch_size * bag_size
    grad_embedding_table = torch.empty_like(embedding_table)
    # BLOCK_D > 64 inside the sample loop trips TritonXPUUnrollControl.
    table_block_d = min(64, triton.next_power_of_2(embedding_dim))
    table_grid = (
        num_embeddings,
        triton.cdiv(embedding_dim, table_block_d),
    )
    weights_arg = (
        per_sample_weights if per_sample_weights is not None else embedding_table
    )
    weights_strides = (
        per_sample_weights.stride() if per_sample_weights is not None else (0, 0)
    )

    with torch_device_fn.device(embedding_table.device):
        _embedding_spmdm_grad_table_kernel[table_grid](
            grad_output,
            indices,
            weights_arg,
            grad_embedding_table,
            num_samples,
            embedding_dim,
            bag_size,
            *grad_output.stride(),
            *indices.stride(),
            *weights_strides,
            *grad_embedding_table.stride(),
            HAS_WEIGHTS=per_sample_weights is not None,
            BLOCK_D=table_block_d,
        )

    if per_sample_weights is None:
        return grad_embedding_table, None

    grad_per_sample_weights = torch.empty(
        per_sample_weights.shape,
        dtype=per_sample_weights.dtype,
        device=per_sample_weights.device,
    )
    weights_block_d = min(256, triton.next_power_of_2(embedding_dim))
    num_d_blocks = triton.cdiv(embedding_dim, weights_block_d)
    with torch_device_fn.device(embedding_table.device):
        _embedding_spmdm_grad_weights_kernel[(num_samples,)](
            grad_output,
            embedding_table,
            indices,
            grad_per_sample_weights,
            num_embeddings,
            embedding_dim,
            bag_size,
            num_samples,
            *grad_output.stride(),
            *embedding_table.stride(),
            *indices.stride(),
            *grad_per_sample_weights.stride(),
            NUM_D_BLOCKS=num_d_blocks,
            BLOCK_D=weights_block_d,
        )
    return grad_embedding_table, grad_per_sample_weights
