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

"""Fused sequence copy and padding for MetaX GPUs."""

import logging
import math
import struct

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _pad_sequence_kernel(
    Out,
    P0,
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    P7,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    Span,
    Batch,
    Start,
    Padding: tl.constexpr,
    Feature: tl.constexpr,
    BatchFirst: tl.constexpr,
    Wide: tl.constexpr,
    Block: tl.constexpr,
):
    # One program copies one tile from one sequence. Keep lengths dynamic
    # so a new combination of sequence lengths can reuse the same kernel.
    IndexType: tl.constexpr = tl.int64 if Wide else tl.int32
    owner = tl.program_id(1)
    src = P0
    size = S0
    src = tl.where(owner == 1, P1, src)
    size = tl.where(owner == 1, S1, size)
    src = tl.where(owner == 2, P2, src)
    size = tl.where(owner == 2, S2, size)
    src = tl.where(owner == 3, P3, src)
    size = tl.where(owner == 3, S3, size)
    src = tl.where(owner == 4, P4, src)
    size = tl.where(owner == 4, S4, size)
    src = tl.where(owner == 5, P5, src)
    size = tl.where(owner == 5, S5, size)
    src = tl.where(owner == 6, P6, src)
    size = tl.where(owner == 6, S6, size)
    src = tl.where(owner == 7, P7, src)
    size = tl.where(owner == 7, S7, size)

    base = tl.program_id(0).to(IndexType) * Block
    lane = tl.arange(0, Block)
    offsets = base + lane
    values = tl.load(src + offsets, mask=offsets < size, other=Padding)
    seq = Start.to(IndexType) + owner
    if BatchFirst:
        dst = seq * Span + offsets
    elif Feature % Block == 0:
        # A whole tile fits in one row. Compute the row once per program.
        dst = ((base // Feature) * Batch + seq) * Feature + base % Feature + lane
    else:
        dst = ((offsets // Feature) * Batch + seq) * Feature + offsets % Feature
    tl.store(Out + dst, values, mask=offsets < Span)


def pad_sequence(sequences, batch_first=False, padding_value=0.0):
    logger.debug("GEMS_METAX PAD_SEQUENCE")
    batch = len(sequences)
    if batch == 0:
        raise RuntimeError("pad_sequence empty input")

    first = sequences[0]
    if first.ndim == 0:
        raise RuntimeError("pad_sequence expects tensors with at least one dimension")
    tail = first.shape[1:]
    dtype = first.dtype
    device = first.device
    inputs = []
    lengths = []
    for seq in sequences:
        shape = seq.shape
        if not shape or shape[1:] != tail:
            raise RuntimeError("pad_sequence expects matching trailing dimensions")
        if seq.device != device:
            raise RuntimeError("pad_sequence expects all tensors on the same device")
        if seq.dtype != dtype:
            seq = seq.to(dtype=dtype)
        if not seq.is_contiguous():
            seq = seq.contiguous()
        inputs.append(seq)
        lengths.append(shape[0])

    length = max(lengths)
    feature = math.prod(tail)
    span = length * feature
    shape = (batch, length, *tail) if batch_first else (length, batch, *tail)
    out = torch.empty(shape, dtype=dtype, device=device)
    if span == 0:
        return out

    # Preserve double precision padding without materializing an fp32 literal.
    target = out
    if dtype == torch.float64:
        target = out.view(torch.int64)
        inputs = [seq.view(torch.int64) for seq in inputs]
        padding_value = struct.unpack("q", struct.pack("d", float(padding_value)))[0]

    block = 256 if span <= 4096 else 2048
    if not batch_first and feature % 256 == 0:
        # Largest power of two dividing a row, capped at the tile size.
        block = min(block, feature & -feature)
    grid_x = triton.cdiv(span, block)
    with torch_device_fn.device(device):
        for start in range(0, batch, 8):
            group = inputs[start : start + 8]
            count = len(group)
            sizes = [n * feature for n in lengths[start : start + count]]
            # Unused argument slots have no corresponding program in the grid.
            group += [group[0]] * (8 - count)
            sizes += [0] * (8 - count)
            _pad_sequence_kernel[(grid_x, count)](
                target,
                *group,
                *sizes,
                span,
                batch,
                start,
                padding_value,
                feature,
                batch_first,
                batch * span >= 2**31,
                block,
                num_warps=4,
            )
    return out
