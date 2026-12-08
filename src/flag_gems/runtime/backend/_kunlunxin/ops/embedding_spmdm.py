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
gather-row kernel): one program owns one ``(bag, d-block)`` pair, a 1D fp32
register accumulator, and a *dynamic* serial loop over the bag positions.  Each
iteration loads one int index + one contiguous ``BLOCK_D`` slice of the table
row.  There is no reduction, no 2D layout conversion and no ``tl.dot``.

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
_NUM_WARPS = 4


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _block_d(embedding_dim: int) -> int:
    """Largest safe power-of-two width for this backend (64 or 128)."""
    return min(max(_next_power_of_2(embedding_dim), _BLOCK_D), 64)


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
    stride_table_row,
    stride_table_dim,
    stride_indices_batch,
    stride_indices_bag,
    stride_weights_batch,
    stride_weights_bag,
    HAS_WEIGHTS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bag = tl.program_id(0)
    block_d = tl.program_id(1)

    offsets_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offsets_d < embedding_dim
    safe_d = tl.minimum(offsets_d, embedding_dim - 1)

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for position in range(bag_size):
        position = position.to(tl.int32)
        index = tl.load(
            indices + bag * stride_indices_batch + position * stride_indices_bag
        ).to(tl.int32)
        valid = (index >= 0) & (index < num_embeddings)
        safe_index = tl.where(valid, index, 0)
        values = tl.load(
            embedding_table + safe_index * stride_table_row + safe_d * stride_table_dim
        ).to(tl.float32)
        values = tl.where(valid & mask_d, values, 0.0)
        if HAS_WEIGHTS:
            scale = tl.load(
                per_sample_weights
                + bag * stride_weights_batch
                + position * stride_weights_bag
            ).to(tl.float32)
            values = values * scale
        acc += values

    tl.store(
        output + bag * embedding_dim + offsets_d,
        acc,
        mask=mask_d,
    )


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
    block_d = _block_d(embedding_dim)
    grid = (batch_size, -(-embedding_dim // block_d))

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
            *embedding_table.stride(),
            *indices.stride(),
            *weights_strides,
            HAS_WEIGHTS=per_sample_weights is not None,
            BLOCK_D=block_d,
            num_warps=_NUM_WARPS,
        )
    return output


__all__ = ["embedding_spmdm"]
