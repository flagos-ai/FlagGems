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


import torch
import triton
import triton.language as tl

from flag_gems.ops.argsort import argsort
from flag_gems.ops.contiguous import contiguous
from flag_gems.ops.selection_radix import radix
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry


@libentry()
@triton.jit(do_not_specialize=["N", "K", "START", "NUMEL"])
def _select_from_order_kernel(
    x, order, values, indices, N, K, START, NUMEL, BLOCK: tl.constexpr
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < NUMEL
    row = offset // K
    col = offset % K + START
    index = tl.load(order + row * N + col, valid, other=0).to(tl.int64)
    value = tl.load(x + row * N + index, valid, other=0)
    tl.store(values + offset, value, valid)
    tl.store(indices + offset, index, valid)


def _select_from_order(x, order, start, count):
    shape = x.shape[:-1] + (count,)
    values = torch.empty(shape, dtype=x.dtype, device=x.device)
    indices = torch.empty(shape, dtype=torch.int64, device=x.device)
    if values.numel():
        with torch_device_fn.device(x.device):
            _select_from_order_kernel[(triton.cdiv(values.numel(), 1024),)](
                x,
                order,
                values,
                indices,
                x.shape[-1],
                count,
                start,
                values.numel(),
                BLOCK=1024,
            )
    return values, indices


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "width", "k"])
def _packed_topk_tile(
    X,
    Keys,
    Next,
    Values,
    Ids,
    n,
    width,
    k,
    BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
    MERGE: tl.constexpr,
    FINAL: tl.constexpr,
    LARGEST: tl.constexpr,
    FILTER: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    col = tile * BLOCK + lane
    if MERGE:
        packed = tl.load(Keys + row * width + col, col < width, other=0).to(
            tl.uint64, bitcast=True
        )
    else:
        x = tl.load(X + row * n + col, col < n, other=0)
        if x.dtype.is_floating():
            f = x.to(tl.float32)
            u = f.to(tl.uint32, bitcast=True)
            a = u & 0x7FFFFFFF
            rank = tl.where(u >> 31 != 0, ~u, u ^ 0x80000000)
            rank = tl.where(a == 0, 0x80000000, rank)
            rank = tl.where(a > 0x7F800000, 0xFFFFFFFF, rank).to(tl.uint32)
        elif x.dtype.is_int_signed():
            rank = x.to(tl.int32).to(tl.uint32, bitcast=True) ^ 0x80000000
        else:
            rank = x.to(tl.uint32)
        if not LARGEST:
            rank = ~rank
        packed = (rank.to(tl.uint64) << 32) | (~col.to(tl.uint32)).to(tl.uint64)
        packed = tl.where(col < n, packed, 0)
    slot = tl.arange(0, KEEP)
    if FILTER and not FINAL and KEEP > 1:
        # Intermediate runs need only the winning set. Select 32-bit scores and
        # compact IDs without sorting the 64-bit payload until the final block.
        score = (packed >> 32).to(tl.uint32)
        lower = tl.min(tl.topk(score, KEEP), 0)
        valid = packed != 0
        high = valid & (score > lower)
        equal = valid & (score == lower)
        equal_base = tl.sum(high.to(tl.int32), 0)
        pos = tl.where(
            high,
            tl.cumsum(high.to(tl.int32)) - 1,
            equal_base + tl.cumsum(equal.to(tl.int32)) - 1,
        )
        row_base = (row * tl.num_programs(0) + tile) * KEEP
        tl.store(
            Next + row_base + pos,
            packed.to(tl.int64, bitcast=True),
            (high | equal) & (pos < KEEP),
        )
        used = tl.sum(valid.to(tl.int32), 0)
        tl.store(Next + row_base + slot, 0, slot >= used)
    else:
        if BLOCK == 1:
            winners = packed
        elif KEEP == 1:
            winners = tl.max(packed, 0) + tl.full((1,), 0, tl.uint64)
        else:
            winners = tl.topk(packed, KEEP)
        if FINAL:
            idx = (~winners.to(tl.uint32)).to(tl.int64)
            val = tl.load(X + row * n + idx, slot < k, other=0)
            tl.store(Values + row * k + slot, val, slot < k)
            tl.store(Ids + row * k + slot, idx, slot < k)
        else:
            offset = (row * tl.num_programs(0) + tile) * KEEP + slot
            tl.store(Next + offset, winners.to(tl.int64, bitcast=True))


def _packed_topk(x, k, largest):
    n = x.shape[-1]
    rows = x.numel() // n
    keep = triton.next_power_of_2(k)
    block = min(triton.next_power_of_2(n), max(512, 2 * keep))
    filter_runs = keep >= 64 and n > block
    out_shape = (*x.shape[:-1], k)
    values = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    ids = torch.empty(out_shape, device=x.device, dtype=torch.int64)
    # Every merge sees ordered, unique (score, original column) keys. Padding
    # sorts below even a valid -inf, and final values are reloaded verbatim.
    width = n
    previous = ids
    merging = False
    with torch_device_fn.device(x.device):
        while True:
            size = min(block, triton.next_power_of_2(width))
            tiles = triton.cdiv(width, size)
            final = tiles == 1
            dest = (
                ids
                if final
                else torch.empty(
                    (rows, tiles * keep), device=x.device, dtype=torch.int64
                )
            )
            _packed_topk_tile[(tiles, rows)](
                x,
                previous,
                dest,
                values,
                ids,
                n,
                width,
                k,
                size,
                keep,
                merging,
                final,
                largest,
                filter_runs,
                num_warps=8 if size >= 4096 else 4,
            )
            if final:
                return values, ids
            previous = dest
            width = tiles * keep
            merging = True


def row_topk(x, k, dim, largest):
    rows = contiguous(x.movedim(dim, -1))
    width = rows.shape[-1]
    if width >= 32768 and 128 <= k <= width // 8:
        values, indices = radix(
            rows, k, largest, gs=128 if width >= 262144 else 64, b=1024
        )
    elif k <= 1024:
        values, indices = _packed_topk(rows, k, largest)
    else:
        order = argsort(rows, dim=-1, descending=largest)
        values, indices = _select_from_order(rows, order, 0, k)
    return values.movedim(-1, dim), indices.movedim(-1, dim)


@torch.library.custom_op("flag_gems_row_topk::select", mutates_args=())
def select(
    input: torch.Tensor, k: int, dim: int, largest: bool, sorted: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    # A sorted result also satisfies the unordered TopK contract.
    return row_topk(input, k, dim, largest)


@select.register_fake
def _fake(input, k, dim, largest, sorted):
    shape = list(input.movedim(dim, -1).shape)
    shape[-1] = k
    values = input.new_empty(shape).movedim(-1, dim)
    indices = input.new_empty(shape, dtype=torch.int64).movedim(-1, dim)
    return values, indices


def _setup_context(ctx, inputs, output):
    x, _, dim, _, _ = inputs
    ctx.input_shape = x.shape
    ctx.dim = dim
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(output[1])


if hasattr(torch, "musa"):
    # Let MUSA own both directions of the custom op. Lowering zeros and
    # scatter together needs Inductor's mtgpu tuner, which the FlagTree
    # 0.7.0 MUSA build does not include.
    @torch.library.custom_op(
        "flag_gems_row_topk::musa_scatter_grad", mutates_args=(), device_types="musa"
    )
    def _musa_scatter_grad(
        grad_values: torch.Tensor, indices: torch.Tensor, dim: int, shape: list[int]
    ) -> torch.Tensor:
        grad_input = grad_values.new_zeros(shape)
        return grad_input.scatter_(dim, indices, grad_values)

    @_musa_scatter_grad.register_fake
    def _fake_scatter_grad(grad_values, indices, dim, shape):
        return grad_values.new_empty(shape)

    def _scatter_context(ctx, inputs, output):
        _, indices, dim, _ = inputs
        ctx.dim = dim
        ctx.save_for_backward(indices)

    def _scatter_backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        return grad.gather(ctx.dim, indices), None, None, None

    _musa_scatter_grad.register_autograd(
        _scatter_backward, setup_context=_scatter_context
    )


def _backward(ctx, grad_values, unused_indices):
    (indices,) = ctx.saved_tensors
    if grad_values.device.type == "musa":
        grad_input = _musa_scatter_grad(
            grad_values, indices, ctx.dim, list(ctx.input_shape)
        )
    else:
        grad_input = grad_values.new_zeros(ctx.input_shape)
        grad_input.scatter_(ctx.dim, indices, grad_values)
    return grad_input, None, None, None, None


select.register_autograd(_backward, setup_context=_setup_context)
