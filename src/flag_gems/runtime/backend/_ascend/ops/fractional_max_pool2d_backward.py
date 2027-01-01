# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["total", "input_area", "output_area"])
def _scatter_gradient(
    grad, indices, result, total, input_area, output_area, block: tl.constexpr
):
    # A bounded flat grid also handles more planes than the launch limit.
    # Overlapping windows can select the same position in a plane.
    for pid in range(tl.program_id(0), tl.cdiv(total, block), tl.num_programs(0)):
        offsets = pid.to(tl.int64) * block + tl.arange(0, block)
        valid = offsets < total
        index = tl.load(indices + offsets, valid, other=-1)
        values = tl.load(grad + offsets, valid, other=0).to(tl.float32)
        base = offsets // output_area * input_area
        tl.atomic_add(
            result + base + index,
            values,
            mask=valid & (index >= 0) & (index < input_area),
        )


@triton.jit
def _accumulate_tile(values, target, owner, dst, src, expected, block: tl.constexpr):
    # Each source can hit only its recorded destination. If every source hits,
    # the inverse prediction is exact. No geometric restriction on indices
    # is needed, even for overlapping windows or externally supplied indices.
    addresses = target.to(tl.float32)
    hit = tl.gather(addresses, owner, axis=0) == dst
    acc = tl.where(hit, tl.gather(values, owner, axis=0), 0.0)
    if tl.sum(hit.to(tl.float32), axis=0) < expected:
        # Local offsets are exact in FP32. Every missing source s has
        # exactly one nonzero displacement s - owner[target[s]].
        predicted = tl.gather(owner.to(tl.float32), tl.maximum(target, 0), axis=0)
        delta = src.to(tl.float32) - predicted
        pending = tl.where((target >= 0) & (delta != 0), delta, block * 1.0)
        shift = tl.min(pending, axis=0)
        # Most rounding deviations affect one or two axes. Use a short
        # first pass, then bound the rest by the remaining integer span.
        for phase in range(2):
            if shift < block:
                if phase == 0:
                    limit = 2
                else:
                    last = tl.max(
                        tl.where(pending < block, pending, -block * 1.0), axis=0
                    )
                    limit = (last - shift).to(tl.int32) + 1
                for _ in range(limit):
                    if shift < block:
                        candidate = owner + shift.to(tl.int32)
                        lane = candidate & (block - 1)
                        actual = tl.gather(addresses, lane, axis=0)
                        take = (candidate == lane) & (actual == dst)
                        acc += tl.where(take, tl.gather(values, lane, axis=0), 0.0)
                        pending = tl.where(pending == shift, block * 1.0, pending)
                        shift = tl.min(pending, axis=0)
    return acc


@triton.jit
def _stage(grad, indices, start, left, src, ib, vb, block: tl.constexpr):
    # Bind both paths to the same UB allocations for older compilers.
    if left >= block:
        tle.dsa.copy(indices + start + src, ib, [block])
        tle.dsa.copy(grad + start + src, vb, [block])
    elif left > 0:
        tle.dsa.to_buffer(
            tl.load(indices + start + src, src < left, -1), bind_buffer=ib
        )
        tle.dsa.to_buffer(tl.load(grad + start + src, src < left, 0), bind_buffer=vb)


@libentry()
@triton.jit(do_not_specialize=["planes", "height", "width", "out_h", "out_w", "group"])
def _backward_planes(
    grad,
    indices,
    result,
    planes,
    height,
    width,
    out_h,
    out_w,
    group,
    block_in: tl.constexpr,
    block_out: tl.constexpr,
):
    # Each program owns whole planes, including all unselected zeros.
    area = height * width
    pooled = out_h * out_w
    src = tl.arange(0, block_out)
    dst = tl.arange(0, block_in)
    row = dst // width
    col = dst - row * width
    oy = (2 * row + 1) * out_h // (2 * height)
    ox = (2 * col + 1) * out_w // (2 * width)
    owner = tl.minimum(oy * out_w + ox, block_out - 1)
    base = src // pooled * area
    ib = tle.dsa.alloc([block_out], dtype=tl.int64, mem_addr_space=tle.dsa.ascend.UB)
    vb = tle.dsa.alloc(
        [block_out], dtype=grad.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    start = tl.program_id(0) * group * pooled
    _stage(grad, indices, start, planes * pooled - start, src, ib, vb, block_out)
    for pid in range(tl.program_id(0), tl.cdiv(planes, group), tl.num_programs(0)):
        first = pid * group
        count = tl.minimum(group, planes - first)
        mask = src < count * pooled
        index = tle.dsa.to_tensor(ib).to(tl.int32)
        # Materialize the values before reusing the buffers for the next tile.
        values = tl.where(mask, tle.dsa.to_tensor(vb).to(tl.float32), 0.0)
        nxt = (pid + tl.num_programs(0)) * group * pooled
        _stage(grad, indices, nxt, planes * pooled - nxt, src, ib, vb, block_out)
        valid = mask & (index >= 0) & (index < area)
        target = tl.where(valid, base + index, -1)
        acc = _accumulate_tile(
            values, target, owner, dst, src, count * pooled, block_out
        )
        tl.store(result + first * area + dst, acc, dst < count * area)


@libentry()
@triton.jit(do_not_specialize=["planes", "pooled", "span", "tiles"])
def _index_bounds(indices, bounds, planes, pooled, span, tiles, block: tl.constexpr):
    # Each strip reports the exact minimum and maximum saved index. This
    # lets the next kernel own its destination and write it once, even if
    # a source strip touches multiple destination strips.
    src = tl.arange(0, block)
    for pid in range(tl.program_id(0), planes * tiles, tl.num_programs(0)):
        plane = pid // tiles
        offset = (pid - plane * tiles) * span
        start = plane * pooled + offset
        valid = (src < span) & (src < pooled - offset)
        if planes * pooled - start >= block:
            index = tl.load(indices + start + src).to(tl.int32)
        else:
            index = tl.load(indices + start + src, valid, -1).to(tl.int32)
        lo = tl.min(tl.where(valid, index, 0x7FFFFFFF), axis=0)
        hi = tl.max(tl.where(valid, index, -1), axis=0)
        tl.store(bounds + pid, lo)
        tl.store(bounds + planes * tiles + pid, hi)


@libentry()
@triton.jit(
    do_not_specialize=[
        "planes",
        "height",
        "width",
        "out_h",
        "out_w",
        "rows",
        "step",
        "tiles",
        "parts",
    ]
)
def _backward_rows(
    grad,
    indices,
    bounds,
    result,
    planes,
    height,
    width,
    out_h,
    out_w,
    rows,
    step,
    tiles,
    parts,
    block_in: tl.constexpr,
    block_out: tl.constexpr,
    max_tiles: tl.constexpr,
):
    area = height * width
    pooled = out_h * out_w
    src = tl.arange(0, block_out)
    dst = tl.arange(0, block_in)
    y = dst // width
    x = dst - y * width
    ox = (2 * x + 1) * out_w // (2 * width)
    oy = (2 * y + 1) * out_h // (2 * height)
    owner = tl.minimum(oy * out_w + ox, block_out - 1)
    ib = tle.dsa.alloc([block_out], dtype=tl.int64, mem_addr_space=tle.dsa.ascend.UB)
    vb = tle.dsa.alloc(
        [block_out], dtype=grad.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    ids = tl.arange(0, max_tiles)
    span = rows * out_w
    for pid in range(tl.program_id(0), planes * parts, tl.num_programs(0)):
        plane = pid // parts
        origin = (pid - plane * parts) * step * width
        length = tl.minimum(step * width, area - origin)
        ptr = bounds + plane * tiles + ids
        lo = tl.load(ptr, ids < tiles, 0x7FFFFFFF)
        hi = tl.load(ptr + planes * tiles, ids < tiles, -1)
        include = (lo < origin + length) & (hi >= origin)
        first = tl.min(tl.where(include, ids, max_tiles), axis=0)
        stop = tl.max(tl.where(include, ids, -1), axis=0) + 1
        acc = tl.full((block_in,), 0.0, tl.float32)
        for tile in range(first, stop):
            start = plane * pooled + tile * span
            count = tl.minimum(span, pooled - tile * span)
            _stage(
                grad, indices, start, planes * pooled - start, src, ib, vb, block_out
            )
            index = tle.dsa.to_tensor(ib).to(tl.int32) - origin
            values = tle.dsa.to_tensor(vb).to(tl.float32)
            target = tl.where(
                (src < count) & (index >= 0) & (index < length), index, -1
            )
            acc += _accumulate_tile(values, target, owner, dst, src, count, block_out)
        tl.store(result + plane * area + origin + dst, acc, dst < length)


def fractional_max_pool2d_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    kernel_size,
    output_size,
    indices: torch.Tensor,
):
    """Accumulate gradients at the per-plane indices saved by the forward pass."""
    logger.debug("GEMS_ASCEND FRACTIONAL_MAX_POOL2D_BACKWARD")
    size = (
        (output_size, output_size)
        if isinstance(output_size, int)
        else tuple(output_size)
    )
    if (
        grad_output.shape != (*input.shape[:-2], *size)
        or indices.shape != grad_output.shape
    ):
        raise ValueError("fractional_max_pool2d_backward has inconsistent shapes")
    total = grad_output.numel()
    if not total:
        return torch.zeros_like(input)
    input_area = input.shape[-2] * input.shape[-1]
    output_area = size[0] * size[1]
    # A fixed UB budget bounds live index, gradient and accumulator vectors.
    block_in, block_out = 4096, 1024
    group = min(block_in // input_area, block_out // output_area)
    height, width = input.shape[-2:]
    out_h, out_w = size
    planes = total // output_area
    with torch_device_fn.device(input.device):
        limit = get_codegen_config().max_grid_size[0]
        grad = grad_output.contiguous()
        saved = indices.contiguous()
        compact = (
            max(input.numel(), total)
            < (1 << 31) - max(block_in, (limit + 1) * block_out)
            and saved.dtype == torch.int64
        )
        if group and compact:
            result = torch.empty(input.shape, device=input.device, dtype=grad.dtype)
            programs = min(triton.cdiv(planes, group), limit)
            _backward_planes[(programs,)](
                grad,
                saved,
                result,
                planes,
                height,
                width,
                out_h,
                out_w,
                group,
                block_in,
                block_out,
                multibuffer=False,
            )
            return result
        max_tiles = 64
        rows = min((block_in // width) * out_h // height, block_out // out_w)
        if (
            compact
            and rows
            and height <= 16384
            and triton.cdiv(out_h, rows) <= max_tiles
        ):
            tiles = triton.cdiv(out_h, rows)
            step = max(1, rows * height // out_h)
            parts = triton.cdiv(height, step)
            bounds = torch.empty(
                (2, planes, tiles), device=input.device, dtype=torch.int32
            )
            result = torch.empty(input.shape, device=input.device, dtype=grad.dtype)
            _index_bounds[(min(planes * tiles, limit),)](
                saved,
                bounds,
                planes,
                output_area,
                rows * out_w,
                tiles,
                block_out,
                multibuffer=False,
            )
            _backward_rows[(min(planes * parts, limit),)](
                grad,
                saved,
                bounds,
                result,
                planes,
                height,
                width,
                out_h,
                out_w,
                rows,
                step,
                tiles,
                parts,
                block_in,
                block_out,
                max_tiles,
                multibuffer=False,
            )
            return result
        result = torch.zeros(input.shape, device=input.device, dtype=torch.float32)
        programs = min(triton.cdiv(total, block_out), limit)
        _scatter_gradient[(programs,)](
            grad, saved, result, total, input_area, output_area, block_out
        )
        return result.to(grad.dtype)
