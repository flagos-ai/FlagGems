# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

_TILE = 512
_HAS_TLE = tle is not None and hasattr(tle, "gpu")
_HAS_TLE_SCAN = _HAS_TLE and hasattr(tle, "cumsum")
_GROUP = 32
_DIGIT_BLOCK = 16


@triton.jit
def _order_bf16(raw, descending):
    raw = raw.to(tl.uint32)
    mag = raw & 0x7FFF
    key = tl.where(raw >= 0x8000, raw ^ 0xFFFF, raw ^ 0x8000)
    key = tl.where(mag == 0, 0x8000, key)
    key = tl.where(mag > 0x7F80, 0xFFFF, key)
    return tl.where(descending, key ^ 0xFFFF, key).to(tl.uint32)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["width"])
def _short_bf16(X, Values, Indices, width, descending, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, TILE)
    raw = X.to(tl.pointer_type(tl.uint16)) + row * width
    values = Values.to(tl.pointer_type(tl.uint16)) + row * width
    bits = tl.load(raw + lane, lane < width, other=0)
    rank = _order_bf16(bits, descending)
    key = tl.where(lane < width, (rank << 16) | lane.to(tl.uint32), 0xFFFFFFFF)
    ordered = tl.sort(key, descending=False)
    index = (ordered & 65535).to(tl.int32)
    tl.store(values + lane, tl.load(raw + index, lane < width, other=0), lane < width)
    tl.store(Indices + row * width + lane, index.to(tl.int64), lane < width)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["width", "tiles"])
def _sort_tiles(
    X,
    Ordered,
    Histogram,
    width,
    tiles,
    descending,
    TILE: tl.constexpr,
    FIRST: tl.constexpr,
    HIST_ONLY: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    lane = tl.arange(0, TILE)
    col = tile * TILE + lane
    valid = col < width
    row_base = row * width
    if FIRST:
        bits = tl.load(
            X.to(tl.pointer_type(tl.uint16)) + row_base + col, valid, other=0
        )
        rank = _order_bf16(bits, descending)
        digit = rank & 255
        packed = (digit << 24) | (lane.to(tl.uint32) << 8) | (rank >> 8)
    else:
        data = X.to(tl.pointer_type(tl.uint32)) + row_base
        rank = tl.load(data + col, valid, other=0)
        digit = (rank >> 20) & 255
        packed = (digit << 16) | lane.to(tl.uint32)

    if not HIST_ONLY:
        ordered = tl.sort(
            tl.where(valid, packed, 0xFFFFFFFF).to(tl.uint32), descending=False
        )
        if FIRST:
            intermediate = ordered
        else:
            local = (ordered & 65535).to(tl.int32)
            intermediate = tl.load(data + tile * TILE + local, valid, other=0)
        tl.store(Ordered + row_base + col, intermediate, valid)

    bins = tl.arange(0, 256)
    counts = tl.histogram(tl.where(valid, digit, 0).to(tl.int32), 256)
    counts -= tl.where(bins == 0, tl.sum((~valid).to(tl.int32), 0), 0)
    tl.store(Histogram + (row * tiles + tile) * 256 + bins, counts)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["tiles", "groups"])
def _scan_tiles(
    Histogram,
    Prefix,
    GroupTotals,
    tiles,
    groups,
    GROUP: tl.constexpr,
    DIGITS: tl.constexpr,
):
    digit = tl.program_id(0) * DIGITS + tl.arange(0, DIGITS)
    row = tl.program_id(1).to(tl.int64)
    block = tl.program_id(2)
    tile = block * GROUP + tl.arange(0, GROUP)
    offset = (row * tiles + tile[:, None]) * 256 + digit[None, :]
    counts = tl.load(Histogram + offset, tile[:, None] < tiles, other=0)
    prefix = tl.cumsum(counts, axis=0) - counts
    total = tl.sum(counts, axis=0)
    tl.store(Prefix + offset, prefix, tile[:, None] < tiles)
    tl.store(GroupTotals + (row * groups + block) * 256 + digit, total)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["groups"])
def _scan_groups(
    NodeCounts,
    NodePrefixes,
    Total,
    groups,
    BLOCK_GROUPS: tl.constexpr,
    DIGITS: tl.constexpr,
):
    digit = tl.program_id(0) * DIGITS + tl.arange(0, DIGITS)
    row = tl.program_id(1).to(tl.int64)
    group = tl.arange(0, BLOCK_GROUPS)
    offset = (row * groups + group[:, None]) * 256 + digit[None, :]
    counts = tl.load(NodeCounts + offset, group[:, None] < groups, other=0)
    prefix = tl.cumsum(counts, axis=0) - counts
    tl.store(NodePrefixes + offset, prefix, group[:, None] < groups)
    tl.store(Total + row * 256 + digit, tl.sum(counts, axis=0))


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["width", "tiles", "groups"])
def _scatter_tiles(
    X,
    Ordered,
    Source,
    Histogram,
    Prefix,
    GroupPrefix,
    Totals,
    Result,
    Indices,
    width,
    tiles,
    groups,
    descending,
    GROUP: tl.constexpr,
    TILE: tl.constexpr,
    FIRST: tl.constexpr,
    SINGLE_GROUP: tl.constexpr,
    USE_TLE: tl.constexpr,
    TLE_SCAN: tl.constexpr,
    FUSED: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    lane = tl.arange(0, TILE)
    col = tile * TILE + lane
    row_base = row * width
    valid = col < width
    if FUSED:
        # The histogram stage reads the input directly. Reorder within the
        # scatter CTA and use shared memory for the second pass's local gather.
        if FIRST:
            raw = tl.load(
                Source.to(tl.pointer_type(tl.uint16)) + row_base + col, valid, other=0
            )
            rank = _order_bf16(raw, descending)
            packed = ((rank & 255) << 24) | (lane.to(tl.uint32) << 8) | (rank >> 8)
            packed = tl.sort(tl.where(valid, packed, 0xFFFFFFFF).to(tl.uint32))
        else:
            rank = tl.load(
                Source.to(tl.pointer_type(tl.uint32)) + row_base + col, valid, other=0
            )
            key = (((rank >> 20) & 255) << 16) | lane.to(tl.uint32)
            sorted_keys = tl.sort(tl.where(valid, key, 0xFFFFFFFF).to(tl.uint32))
            src_lane = tl.where(valid, sorted_keys & 65535, 0).to(tl.int32)
            shared = tle.gpu.alloc(
                (TILE,), tl.uint32, init_value=rank, nv_mma_shared_layout=False
            )
            packed = tl.load(tle.gpu.local_ptr(shared, (src_lane,)))
    else:
        packed = tl.load(
            Ordered.to(tl.pointer_type(tl.uint32)) + row_base + col, valid, other=0
        )
    bins = tl.arange(0, 256)
    if FIRST:
        digit = (packed >> 24).to(tl.int32)
    else:
        digit = ((packed >> 20) & 255).to(tl.int32)

    offset = (row * tiles + tile) * 256
    total = tl.load(Totals + row * 256 + bins)
    counts = tl.load(Histogram + offset + bins)
    before = tl.load(Prefix + offset + bins)
    if TLE_SCAN:
        bin_base, _ = tle.cumsum(total, axis=0, dtype=tl.int32)
        tile_base, _ = tle.cumsum(counts, axis=0, dtype=tl.int32)
    else:
        bin_base = tl.cumsum(total, axis=0) - total
        tile_base = tl.cumsum(counts, axis=0) - counts
    tile_prefix = bin_base + before
    if not SINGLE_GROUP:
        offset_group = (row * groups + tile // GROUP) * 256
        tile_prefix += tl.load(GroupPrefix + offset_group + bins)
    adjust = tile_prefix - tile_base
    if USE_TLE:
        local = tle.gpu.alloc(
            (256,), tl.int32, init_value=adjust, nv_mma_shared_layout=False
        )
        output_offset = tl.load(tle.gpu.local_ptr(local, (digit,)))
    else:
        output_offset = tl.gather(adjust, digit, axis=0)
    target = row_base + output_offset + lane
    if FIRST:
        index = tile * TILE + ((packed >> 8) & 65535)
        answer = ((packed & 255) << 20) | index.to(tl.uint32)
        tl.store(Result + target, answer.to(tl.int32, bitcast=True), valid)
    else:
        index = packed & ((1 << 20) - 1)
        raw = X.to(tl.pointer_type(tl.uint16)) + row_base
        values = Result.to(tl.pointer_type(tl.uint16))
        tl.store(values + target, tl.load(raw + index, valid, other=0), valid)
        tl.store(Indices + target, index.to(tl.int64), valid)


def _radix_rows(x, descending):
    tile = _TILE
    use_tle = x.device.type == "musa" and _HAS_TLE
    rows, width = x.shape
    tiles = triton.cdiv(width, tile)
    groups = triton.cdiv(tiles, _GROUP)
    # At large tile grids, save writing and rereading the locally ordered
    # workspace. Keep the separate scatter on smaller tile grids.
    minimum_tiles = 1024 if use_tle else 512
    fused = (
        _HAS_TLE
        and x.device.type in ("cuda", "musa")
        and tiles >= 2 * _GROUP
        and rows * tiles >= minimum_tiles
    )
    dims = (rows, width)
    middle = torch.empty(dims, device=x.device, dtype=torch.int32)
    ordered = middle if fused else torch.empty_like(middle)
    hist = torch.empty((rows, tiles, 256), device=x.device, dtype=torch.int32)
    prefix = torch.empty_like(hist)
    groups_total = torch.empty((rows, groups, 256), device=x.device, dtype=torch.int32)
    if groups > 1:
        groups_prefix = torch.empty_like(groups_total)
        total = torch.empty((rows, 256), device=x.device, dtype=torch.int32)
    else:
        groups_prefix = groups_total
        total = groups_total
    values = torch.empty_like(x)
    indices = torch.empty(dims, device=x.device, dtype=torch.int64)

    inputs = x
    with torch_device_fn.device(x.device):
        for step in range(2):
            first = step == 0
            _sort_tiles[(tiles, rows)](
                inputs,
                ordered,
                hist,
                width,
                tiles,
                descending,
                tile,
                first,
                fused,
                num_warps=4,
            )
            _scan_tiles[(256 // _DIGIT_BLOCK, rows, groups)](
                hist,
                prefix,
                groups_total,
                tiles,
                groups,
                _GROUP,
                _DIGIT_BLOCK,
                num_warps=4,
            )
            if groups > 1:
                _scan_groups[(256 // _DIGIT_BLOCK, rows)](
                    groups_total,
                    groups_prefix,
                    total,
                    groups,
                    triton.next_power_of_2(groups),
                    _DIGIT_BLOCK,
                    num_warps=4,
                )
            _scatter_tiles[(tiles, rows)](
                x,
                ordered,
                inputs,
                hist,
                prefix,
                groups_prefix,
                total,
                middle if first else values,
                indices,
                width,
                tiles,
                groups,
                descending,
                _GROUP,
                tile,
                first,
                groups == 1,
                use_tle,
                use_tle and _HAS_TLE_SCAN,
                fused,
                num_warps=4,
            )
            inputs = middle
    return values, indices


def bf16_rows(input, dim, descending):
    size = input.shape[dim]
    x = contiguous(input.movedim(dim, -1))
    shape = x.shape
    x = x.reshape(-1, size)
    if x.shape[-1] <= 512:
        values = torch.empty_like(x)
        indices = torch.empty_like(x, dtype=torch.int64)
        with torch_device_fn.device(x.device):
            _short_bf16[(x.shape[0],)](
                x,
                values,
                indices,
                size,
                descending,
                triton.next_power_of_2(size),
                num_warps=4,
            )
    else:
        values, indices = _radix_rows(x, descending)
    return values.reshape(shape).movedim(-1, dim), indices.reshape(shape).movedim(
        -1, dim
    )


@torch.library.custom_op("flag_gems_tle::stable_rows", mutates_args=())
def stable_rows(
    input: torch.Tensor, dim: int, descending: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    return bf16_rows(input, dim, descending)


@stable_rows.register_fake
def _meta(input, dim, descending):
    shape = input.movedim(dim, -1).shape
    values = input.new_empty(shape)
    indices = input.new_empty(shape, dtype=torch.int64)
    return values.movedim(-1, dim), indices.movedim(-1, dim)


def _setup(ctx, inputs, output):
    _, dim, _ = inputs
    _, indices = output
    ctx.dim = dim
    ctx.save_for_backward(indices)
    ctx.mark_non_differentiable(indices)


def _backward(ctx, grad_values, _):
    (indices,) = ctx.saved_tensors
    return (
        grad_values.new_zeros(grad_values.shape).scatter_(
            ctx.dim, indices, grad_values
        ),
        None,
        None,
    )


stable_rows.register_autograd(_backward, setup_context=_setup)
