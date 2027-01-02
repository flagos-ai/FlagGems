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
#
import torch
import triton
import triton.language as tl

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry


def _radix_entry(kernel):
    # This multi-launch chain is host-bound on NVIDIA. Native Triton binding
    # reuses the compiled kernels without the additional LibEntry lookup.
    if device.vendor_name == "nvidia":
        return kernel
    return libentry(cache_binding=True)(kernel)


@triton.jit
def _float_order(value):
    if value.dtype == tl.float32:
        bits = value.to(tl.uint32, bitcast=True)
        sign: tl.constexpr = 0x80000000
        infinity: tl.constexpr = 0x7F800000
        mask: tl.constexpr = 0xFFFFFFFF
    else:
        bits = value.to(tl.uint16, bitcast=True).to(tl.uint32)
        sign: tl.constexpr = 0x8000
        infinity: tl.constexpr = 0x7F80 if value.dtype == tl.bfloat16 else 0x7C00
        mask: tl.constexpr = 0xFFFF
    magnitude = bits & (sign - 1)
    key = tl.where((bits & sign) != 0, bits ^ mask, bits ^ sign)
    key = tl.where(magnitude == 0, sign, key)
    return tl.where(magnitude > infinity, mask, key).to(tl.uint32)


@_radix_entry
@triton.jit(do_not_specialize=["width", "row_stride", "col_stride", "shift"])
def _digit_histogram(
    X, State, Hist, width, row_stride, col_stride, shift, TILE: tl.constexpr
):
    shard = tl.program_id(0)
    shards = tl.num_programs(0)
    row = tl.program_id(1).to(tl.int64)
    prefix = tl.full((), 0, tl.uint32)
    if shift < X.dtype.element_ty.primitive_bitwidth - 8:
        prefix = tl.load(State + 2 * row).to(tl.uint32, bitcast=True)
    histogram = tl.full((256,), 0, tl.int32)
    for start in range(shard * TILE, width, shards * TILE):
        col = start + tl.arange(0, TILE)
        valid = col < width
        value = tl.load(
            X + row * row_stride + col.to(tl.int64) * col_stride, valid, other=0
        )
        key = _float_order(value)
        if shift < X.dtype.element_ty.primitive_bitwidth - 8:
            valid = valid & ((key >> (shift + 8)) == prefix)
        digit = ((key >> shift) & 255).to(tl.int32)
        # Some backends fold an out-of-range histogram bin into bin zero.
        # Count masked lanes in a known bin and subtract their contribution.
        counts = tl.histogram(tl.where(valid, digit, 0), 256)
        masked = tl.sum((~valid).to(tl.int32), 0)
        histogram += counts - tl.where(tl.arange(0, 256) == 0, masked, 0)
    tl.store(Hist + (row * shards + shard) * 256 + tl.arange(0, 256), histogram)


@_radix_entry
@triton.jit(do_not_specialize=["k", "shift"])
def _choose_digit(
    State, Hist, k, SHARDS: tl.constexpr, shift, FIRST_SHIFT: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    digit = tl.arange(0, 256)
    offsets = tl.arange(0, SHARDS)[:, None] * 256 + digit[None, :]
    counts = tl.sum(tl.load(Hist + row * SHARDS * 256 + offsets), 0)
    end = tl.cumsum(counts, 0)
    if shift == FIRST_SHIFT:
        prefix = tl.full((), 0, tl.uint32)
        remaining = k
    else:
        prefix = tl.load(State + row * 2).to(tl.uint32, bitcast=True)
        remaining = tl.load(State + row * 2 + 1)
    begin = end - counts
    contains_rank = (begin < remaining) & (remaining <= end)
    chosen = tl.max(tl.where(contains_rank, digit, 0), 0)
    skipped = tl.max(tl.where(contains_rank, begin, 0), 0)
    new_prefix = (prefix << 8) | chosen.to(tl.uint32)
    tl.store(State + 2 * row, new_prefix.to(tl.int32, bitcast=True))
    tl.store(State + 2 * row + 1, remaining - skipped)


@_radix_entry
@triton.jit(do_not_specialize=["width", "row_stride", "col_stride"])
def _find_index(X, State, Indices, width, row_stride, col_stride, TILE: tl.constexpr):
    shard = tl.program_id(0)
    shards = tl.num_programs(0)
    row = tl.program_id(1).to(tl.int64)
    selected = tl.load(State + 2 * row).to(tl.uint32, bitcast=True)
    best = -1
    for start in range(shard * TILE, width, shards * TILE):
        col = start + tl.arange(0, TILE)
        value = tl.load(
            X + row * row_stride + col.to(tl.int64) * col_stride, col < width, other=0
        )
        match = (col < width) & (_float_order(value) == selected)
        best = tl.maximum(best, tl.max(tl.where(match, col, -1), 0))
    tl.store(Indices + row * shards + shard, best)


@_radix_entry
@triton.jit(do_not_specialize=["row_stride", "col_stride"])
def _emit_rank(
    X, Partial, Values, Indices, row_stride, col_stride, SHARDS: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    idx = tl.max(tl.load(Partial + row * SHARDS + tl.arange(0, SHARDS)), 0)
    tl.store(Indices + row, idx.to(tl.int64))
    # Copy the selected bits, including the payload and sign of a NaN.
    if X.dtype.element_ty == tl.float32:
        raw_type: tl.constexpr = tl.uint32
    else:
        raw_type: tl.constexpr = tl.uint16
    raw_x = X.to(tl.pointer_type(raw_type))
    raw_values = Values.to(tl.pointer_type(raw_type))
    tl.store(
        raw_values + row,
        tl.load(raw_x + row * row_stride + idx.to(tl.int64) * col_stride),
    )


def radix_kthvalue(inp, k, dim, keepdim):
    """Find one order statistic using native-width digits and bounded per-row storage."""
    x = inp.movedim(dim, -1)
    if x.ndim > 2 and not x.is_contiguous():
        from flag_gems.ops.contiguous import contiguous

        x = contiguous(x)
    width = x.shape[-1]
    rows = x.numel() // width
    row_stride = x.stride(-2) if x.ndim > 1 else width
    col_stride = x.stride(-1)
    shards = min(64, triton.next_power_of_2(triton.cdiv(width, 1024)))
    state = torch.empty((rows, 2), device=x.device, dtype=torch.int32)
    histogram = torch.empty((rows, shards, 256), device=x.device, dtype=torch.int32)
    partial = torch.empty((rows, shards), device=x.device, dtype=torch.int32)
    values = torch.empty(x.shape[:-1], dtype=x.dtype, device=x.device)
    indices = torch.empty_like(values, dtype=torch.int64)
    with torch_device_fn.device(x.device):
        first_shift = 8 * x.element_size() - 8
        for shift in range(first_shift, -1, -8):
            _digit_histogram[(shards, rows)](
                x, state, histogram, width, row_stride, col_stride, shift, 1024
            )
            _choose_digit[(rows,)](
                state, histogram, k, shards, shift, first_shift, num_warps=8
            )
        _find_index[(shards, rows)](
            x, state, partial, width, row_stride, col_stride, 1024
        )
        _emit_rank[(rows,)](x, partial, values, indices, row_stride, col_stride, shards)
    if keepdim:
        return values.unsqueeze(dim), indices.unsqueeze(dim)
    return values, indices


def use_radix_kthvalue(inp, k, dim):
    if not inp.ndim or not -inp.ndim <= dim < inp.ndim:
        return False
    width = inp.shape[dim]
    return (
        inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 65536 <= width <= 2**20
        and 1 <= k <= width
        and 0 < inp.numel() // width <= 65535
    )
