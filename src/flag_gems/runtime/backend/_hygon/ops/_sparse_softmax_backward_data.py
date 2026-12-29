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
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops._sparse_softmax_backward_data import (
    _sparse_softmax_backward_data as _generic_backward,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _linear_key(IDX, pos, valid, NNZ, SHAPE: tl.constexpr):
    key = tl.zeros(pos.shape, tl.int32)
    for i in tl.static_range(len(SHAPE)):
        coord = tl.load(IDX + i * NNZ + pos, valid, other=0)
        key = key * SHAPE[i] + coord.to(tl.int32)
    return key


@triton.jit
def _count_bits(x):
    # SWAR population count on the 32-bit support bitmap.
    x = x.to(tl.uint32)
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return (((x * 0x01010101).to(tl.uint32)) >> 24).to(tl.int32)


@libentry()
@triton.jit
def _mark_support(IDX, BITS, NNZ, SHAPE: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = pos < NNZ
    key = _linear_key(IDX, pos, live, NNZ, SHAPE)
    tl.atomic_or(BITS + (key >> 5), 1 << (key & 31), mask=live, sem="relaxed")


@libentry()
@triton.jit
def _block_offsets(BITS, LOCAL, COUNT, WORDS, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = _count_bits(tl.load(BITS + i, i < WORDS, other=0))
    tl.store(LOCAL + i, tl.cumsum(count, 0) - count, i < WORDS)
    tl.store(COUNT + tl.program_id(0), tl.sum(count, 0))


@libentry()
@triton.jit
def _prefix(COUNT, BASE, TOTAL, N, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    v = tl.load(COUNT + i, i < N, other=0)
    tl.store(BASE + i, tl.cumsum(v, 0) - v, i < N)
    tl.store(TOTAL, tl.sum(v, 0))


@libentry()
@triton.jit
def _join_values(
    IDX,
    VALUES,
    BITS,
    LOCAL,
    BASE,
    SUMS,
    KEYS,
    NNZ,
    SHAPE: tl.constexpr,
    D: tl.constexpr,
    IS_OUTPUT: tl.constexpr,
    SCAN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    key = _linear_key(IDX, i // D, i < NNZ * D, NNZ, SHAPE)
    word = key >> 5
    bit = (1 << (key & 31)).to(tl.uint32)
    bits = tl.load(BITS + word).to(tl.uint32)
    valid = (i < NNZ * D) & ((bits & bit) != 0)
    rank = tl.load(BASE + word // SCAN) + tl.load(LOCAL + word)
    slot = rank + _count_bits(bits & (bit - 1))
    val = tl.load(VALUES + i, valid, other=0.0)
    tl.atomic_add(SUMS + slot * D + i % D, val, mask=valid, sem="relaxed")
    if IS_OUTPUT:
        # Duplicates share a slot. Select a single, identical linear key.
        tl.atomic_or(KEYS + slot, key, mask=valid & (i % D == 0), sem="relaxed")


@libentry()
@triton.jit
def _pool(
    KEYS,
    Y,
    DY,
    RED,
    NNZ,
    TRAILING: tl.constexpr,
    EXTENT: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < NNZ * D
    key = tl.load(KEYS + i // D, live, other=0)
    pool = key // (TRAILING * EXTENT) * TRAILING + key % TRAILING
    v = tl.load(Y + i, live, other=0.0) * tl.load(DY + i, live, other=0.0)
    tl.atomic_add(RED + pool * D + i % D, v, mask=live, sem="relaxed")


@libentry()
@triton.jit
def _finish(
    KEYS,
    Y,
    DY,
    RED,
    IDX,
    RESULT,
    NNZ,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    TRAILING: tl.constexpr,
    EXTENT: tl.constexpr,
    D: tl.constexpr,
    DENSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < NNZ * D
    key = tl.load(KEYS + i // D, live, other=0)
    for j in tl.static_range(len(SHAPE)):
        coord = key // STRIDES[j] % SHAPE[j]
        tl.store(IDX + j * NNZ + i // D, coord, live & (i % D == 0))
    y = tl.load(Y + i, live, other=0.0)
    grad = tl.load(DY + i, live, other=0.0)
    if DENSE:
        row = tl.reshape(tl.where(live, y * grad, 0.0), (BLOCK // D, D))
        dot = tl.sum(row, 1)
        diff = tl.reshape(grad, (BLOCK // D, D)) - dot[:, None]
        val = y * tl.reshape(diff, (BLOCK,))
    else:
        pool = key // (TRAILING * EXTENT) * TRAILING + key % TRAILING
        dot = tl.load(RED + pool * D + i % D, live, other=0.0)
        val = y * (grad - dot)
    tl.store(RESULT + i, val, live)


def _sparse_softmax_backward_data(grad_output, output, dim, self, out=None):
    fallback = _generic_backward
    if (
        not isinstance(grad_output, torch.Tensor)
        or not isinstance(output, torch.Tensor)
        or not grad_output.is_sparse
        or not output.is_sparse
        or grad_output.shape != output.shape
        or grad_output.sparse_dim() != output.sparse_dim()
        or grad_output.dtype != output.dtype
        or output.dtype not in (torch.float32, torch.float64)
        or grad_output.device != output.device
        or not output.is_cuda
        or not 0 <= dim < output.ndim
        or output._nnz() == 0
        or out is not None
    ):
        return fallback(grad_output, output, dim, self, out=out)
    sd = output.sparse_dim()
    shape = tuple(output.shape[:sd])
    domain = math.prod(shape)
    width = math.prod(output.shape[sd:])
    dense = dim >= sd
    if (
        not 1 <= sd <= 6
        or not 0 < domain <= 2**24
        or not 1 <= width <= 256
        or width & (width - 1)
        or (dense and output.ndim != sd + 1)
        or (not dense and domain // shape[dim] * width > 2**24)
        or max(grad_output._nnz(), output._nnz()) * width >= 2**30
    ):
        return fallback(grad_output, output, dim, self, out=out)
    logger.debug("GEMS_HYGON SPARSE_SOFTMAX_BACKWARD_DATA")
    dev = output.device
    block, scan = 256, 512
    words = triton.cdiv(domain, 32)
    blocks = triton.cdiv(words, scan)
    bits = torch.zeros(words, device=dev, dtype=torch.int32)
    local = torch.empty_like(bits)
    count = torch.empty(blocks, device=dev, dtype=torch.int32)
    base = torch.empty_like(count)
    total = torch.empty((), device=dev, dtype=torch.int32)
    oi = output._indices().contiguous()
    with torch_device_fn.device(dev):
        _mark_support[(triton.cdiv(output._nnz(), block),)](
            oi, bits, output._nnz(), shape, block
        )
        _block_offsets[(blocks,)](bits, local, count, words, scan)
        _prefix[(1,)](count, base, total, blocks, triton.next_power_of_2(blocks))
        nnz = int(total.item())
        indices = torch.empty((sd, nnz), dtype=torch.long, device=dev)
        keys = torch.zeros(nnz, dtype=torch.int32, device=dev)
        y = torch.zeros((nnz, width), dtype=output.dtype, device=dev)
        dy = torch.zeros_like(y)
        for tensor, idx, dest, is_output in (
            (output, oi, y, True),
            (grad_output, grad_output._indices().contiguous(), dy, False),
        ):
            n = tensor._nnz()
            if n:
                _join_values[(triton.cdiv(n * width, block),)](
                    idx,
                    tensor._values().contiguous(),
                    bits,
                    local,
                    base,
                    dest,
                    keys,
                    n,
                    shape,
                    width,
                    is_output,
                    scan,
                    block,
                )
        strides = tuple(math.prod(shape[i + 1 :]) for i in range(sd))
        grid = (triton.cdiv(nnz * width, block),)
        trailing = 1 if dense else strides[dim]
        extent = output.shape[dim]
        sums = None
        if not dense:
            sums = torch.zeros((domain // extent, width), device=dev, dtype=y.dtype)
            _pool[grid](keys, y, dy, sums, nnz, trailing, extent, width, block)
        result = torch.empty_like(y)
        _finish[grid](
            keys,
            y,
            dy,
            sums,
            indices,
            result,
            nnz,
            shape,
            strides,
            trailing,
            extent,
            width,
            dense,
            block,
        )
    return torch.sparse_coo_tensor(
        indices, result.view(nnz, *output.shape[sd:]), output.shape, is_coalesced=True
    )
