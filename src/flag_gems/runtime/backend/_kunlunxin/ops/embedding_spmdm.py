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
"""Kunlunxin (XPU) override of ``embedding_spmdm``.

The generic kernel cannot compile on this backend: its 2D
``[BLOCK_BAG, BLOCK_D]`` gather tile fails ``TritonXPUCoreTiling`` with
``'arith.cmpi' op requires all operands to have the same type`` (the ``range``
induction variable is i64 there while ``bag_size`` is i32) and, once that is
sidestepped, the ``tl.sum(values, axis=0)`` reduction still fails with
``'triton_xpu.convert_layout' op requires ...`` / ``'scf.for' op 0-th init and
0th region ...``.

This override keeps the same semantics but uses the shape that is known to
lower on this backend (same structure as ``_embedding_bag_dense_backward.py``'s
gather-row kernel): one program owns one bag, register-resident fp32
accumulators that are 64 lanes wide, and a serial loop over the bag positions.
Each iteration loads one int index + a contiguous 64-lane slice of the table
row.  There is no reduction, no 2D layout conversion and no ``tl.dot``.

Two configuration levers, both measured on this backend:

* ``UNROLL`` (8 bag positions per loop body): the loop-carried accumulator
  makes the per-iteration scalar index load -> row load chain latency bound,
  and issuing several independent gather chains back-to-back amortizes that
  latency (and cuts loop trip count); positions past ``bag_size`` are clamped
  to ``bag_size - 1`` and zero-gated with ``tl.where``, so no masked scalar
  loads are used.
* ``CHUNKS`` (1/2/4 consecutive 64-lane accumulators per program): a single
  128-lane accumulator fails ``TritonXPUUnrollControl`` / ``uni_sram``
  lowering, but several independent 64-lane accumulators lower fine.  When
  ``embedding_dim`` is an exact multiple of ``64 * CHUNKS`` the host selects
  ``CHUNKS = 2`` (D=128) or ``4`` (D=256, ...), so one program covers the whole
  row and repeats the index load once instead of once per 64-lane block.  The
  chunked path is only used for exact multiples so every chunk store mask is
  full at runtime; non-multiple widths (and the tail tiles of ``D > 256``)
  stay on the 1-chunk path, which has a single masked store as before.

Load-time notes (this backend ignores ``mask=``/``other=`` on loads and on the
``range`` induction type):
  * every load is unmasked from a clamped in-bounds address and the value is
    zero-gated with ``tl.where`` (never ``other=``);
  * loop scalars are cast to i32 where they feed addresses;
  * ``BLOCK_D`` is capped at 64: a 128-wide accumulator in this
    dynamic-loop kernel fails ``TritonXPUUnrollControl`` compilation, and
    256-wide tiles trip the cluster-encoding type verifier.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_BLOCK_D = 64
_UNROLL = 8
_NUM_WARPS = 4


@libentry()
@triton.jit
def embedding_spmdm_fwd_kernel(
    embedding_table,
    indices,
    per_sample_weights,
    output,
    num_embeddings,
    embedding_dim,
    bag_size,
    n_iters,
    stride_table_row,
    stride_table_dim,
    stride_indices_batch,
    stride_indices_bag,
    stride_weights_batch,
    stride_weights_bag,
    HAS_WEIGHTS: tl.constexpr,
    CHUNKS: tl.constexpr,
    UNROLL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bag = tl.program_id(0)
    block_d = tl.program_id(1)

    base_d = block_d * (BLOCK_D * CHUNKS) + tl.arange(0, BLOCK_D)
    offsets_d0 = base_d
    mask_d0 = offsets_d0 < embedding_dim
    safe_d0 = tl.minimum(offsets_d0, embedding_dim - 1)
    acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if CHUNKS >= 2:
        offsets_d1 = base_d + BLOCK_D
        mask_d1 = offsets_d1 < embedding_dim
        safe_d1 = tl.minimum(offsets_d1, embedding_dim - 1)
        acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if CHUNKS >= 4:
        offsets_d2 = base_d + 2 * BLOCK_D
        mask_d2 = offsets_d2 < embedding_dim
        safe_d2 = tl.minimum(offsets_d2, embedding_dim - 1)
        acc2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        offsets_d3 = base_d + 3 * BLOCK_D
        mask_d3 = offsets_d3 < embedding_dim
        safe_d3 = tl.minimum(offsets_d3, embedding_dim - 1)
        acc3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for it in range(n_iters):
        for k in tl.static_range(UNROLL):
            p = (it * UNROLL + k).to(tl.int32)
            in_range = p < bag_size
            pc = tl.minimum(p, bag_size - 1)
            index = tl.load(
                indices + bag * stride_indices_batch + pc * stride_indices_bag
            ).to(tl.int32)
            valid = (index >= 0) & (index < num_embeddings) & in_range
            safe_index = tl.where(valid, index, 0)
            row_ptr = embedding_table + safe_index * stride_table_row
            if HAS_WEIGHTS:
                scale = tl.load(
                    per_sample_weights
                    + bag * stride_weights_batch
                    + pc * stride_weights_bag
                ).to(tl.float32)
                scale = tl.where(in_range, scale, 0.0)

            values0 = tl.load(row_ptr + safe_d0 * stride_table_dim).to(tl.float32)
            values0 = tl.where(valid & mask_d0, values0, 0.0)
            if HAS_WEIGHTS:
                values0 = values0 * scale
            acc0 += values0
            if CHUNKS >= 2:
                values1 = tl.load(row_ptr + safe_d1 * stride_table_dim).to(tl.float32)
                values1 = tl.where(valid & mask_d1, values1, 0.0)
                if HAS_WEIGHTS:
                    values1 = values1 * scale
                acc1 += values1
            if CHUNKS >= 4:
                values2 = tl.load(row_ptr + safe_d2 * stride_table_dim).to(tl.float32)
                values2 = tl.where(valid & mask_d2, values2, 0.0)
                if HAS_WEIGHTS:
                    values2 = values2 * scale
                acc2 += values2
                values3 = tl.load(row_ptr + safe_d3 * stride_table_dim).to(tl.float32)
                values3 = tl.where(valid & mask_d3, values3, 0.0)
                if HAS_WEIGHTS:
                    values3 = values3 * scale
                acc3 += values3

    tl.store(output + bag * embedding_dim + offsets_d0, acc0, mask=mask_d0)
    if CHUNKS >= 2:
        tl.store(output + bag * embedding_dim + offsets_d1, acc1, mask=mask_d1)
    if CHUNKS >= 4:
        tl.store(output + bag * embedding_dim + offsets_d2, acc2, mask=mask_d2)
        tl.store(output + bag * embedding_dim + offsets_d3, acc3, mask=mask_d3)


def embedding_spmdm(
    embedding_table: torch.Tensor,
    indices: torch.Tensor,
    per_sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Look up fixed-length bags and reduce each bag with a weighted sum."""
    # Validate through the generic implementation's shared contract so the two
    # paths (and the backward) accept exactly the same inputs.
    from flag_gems.ops.embedding_spmdm import _validate_embedding_spmdm_inputs

    logger.debug("GEMS_KUNLUNXIN EMBEDDING_SPMDM")
    num_embeddings, embedding_dim, batch_size, bag_size = (
        _validate_embedding_spmdm_inputs(embedding_table, indices, per_sample_weights)
    )
    output = torch.empty(
        (batch_size, embedding_dim),
        dtype=embedding_table.dtype,
        device=embedding_table.device,
    )
    # 64 is the widest single accumulator that lowers on this backend (see
    # module docstring); exact multiples use 2/4 independent 64-lane chunks so
    # one program covers the whole row, everything else uses the safe 1-chunk
    # path with its single masked store.
    if embedding_dim >= 4 * _BLOCK_D and embedding_dim % (4 * _BLOCK_D) == 0:
        chunks = 4
    elif embedding_dim >= 2 * _BLOCK_D and embedding_dim % (2 * _BLOCK_D) == 0:
        chunks = 2
    else:
        chunks = 1
    grid = (batch_size, -(-embedding_dim // (_BLOCK_D * chunks)))
    n_iters = (bag_size + _UNROLL - 1) // _UNROLL

    weights_arg = (
        per_sample_weights if per_sample_weights is not None else embedding_table
    )
    weights_strides = (
        per_sample_weights.stride() if per_sample_weights is not None else (0, 0)
    )
    with torch_device_fn.device(embedding_table.device):
        embedding_spmdm_fwd_kernel[grid](
            embedding_table,
            indices,
            weights_arg,
            output,
            num_embeddings,
            embedding_dim,
            bag_size,
            n_iters,
            *embedding_table.stride(),
            *indices.stride(),
            *weights_strides,
            HAS_WEIGHTS=per_sample_weights is not None,
            CHUNKS=chunks,
            UNROLL=_UNROLL,
            BLOCK_D=_BLOCK_D,
            num_warps=_NUM_WARPS,
        )
    return output


__all__ = ["embedding_spmdm"]
