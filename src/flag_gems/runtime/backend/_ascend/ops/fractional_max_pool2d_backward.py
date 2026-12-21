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
def _accumulate_tile(values, target, owner, dst, src, block: tl.constexpr):
    # owner[d] is a prediction, not a restriction on the saved indices.
    # Every valid source s has one displacement s - owner[target[s]].
    # For each distinct displacement, gather one candidate per destination
    # and verify its actual target. Ascending shifts give source order,
    # including repeated indices and indices supplied by the caller.
    # UB gather accepts floating data. Tile-local offsets are exactly
    # representable in FP32, regardless of the global tensor size.
    predicted = tl.gather(owner.to(tl.float32), tl.maximum(target, 0), axis=0)
    shifts = tl.where(target >= 0, src - predicted.to(tl.int32), block)
    shift = tl.min(shifts, axis=0)
    acc = tl.full(dst.shape, 0.0, tl.float32)
    while shift < block:
        candidate = owner + shift
        lane = tl.minimum(tl.maximum(candidate, 0), block - 1)
        actual = tl.gather(target.to(tl.float32), lane, axis=0)
        take = (actual == dst) & (candidate == lane)
        acc += tl.where(take, tl.gather(values, lane, axis=0), 0.0)
        shifts = tl.where(shifts == shift, block, shifts)
        shift = tl.min(shifts, axis=0)
    return acc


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
    for pid in range(tl.program_id(0), tl.cdiv(planes, group), tl.num_programs(0)):
        first = pid * group
        count = tl.minimum(group, planes - first)
        start = first * pooled
        mask = src < count * pooled
        if (planes - first) * pooled >= block_out:
            tle.dsa.copy(indices + start + src, ib, [block_out])
            tle.dsa.copy(grad + start + src, vb, [block_out])
            index = tle.dsa.to_tensor(ib).to(tl.int32)
            values = tle.dsa.to_tensor(vb).to(tl.float32)
        else:
            index = tl.load(indices + start + src, mask, -1).to(tl.int32)
            values = tl.load(grad + start + src, mask, 0).to(tl.float32)
        valid = mask & (index >= 0) & (index < area)
        target = tl.where(valid, base + index, -1)
        acc = _accumulate_tile(values, target, owner, dst, src, block_out)
        tl.store(result + first * area + dst, acc, dst < count * area)


@libentry()
@triton.jit(
    do_not_specialize=["planes", "height", "width", "out_h", "out_w", "rows", "tiles"]
)
def _backward_rows(
    grad,
    indices,
    result,
    planes,
    height,
    width,
    out_h,
    out_w,
    rows,
    tiles,
    block_in: tl.constexpr,
    block_out: tl.constexpr,
):
    # Tiles in the same plane can overlap. Combine in UB when the actual
    # index span fits, then atomically add a contiguous strip in FP32.
    area = height * width
    pooled = out_h * out_w
    src = tl.arange(0, block_out)
    dst = tl.arange(0, block_in)
    y = dst // width
    x = dst - y * width
    ox = (2 * x + 1) * out_w // (2 * width)
    for pid in range(tl.program_id(0), planes * tiles, tl.num_programs(0)):
        plane = pid // tiles
        row = (pid - plane * tiles) * rows
        start = plane * pooled + row * out_w
        length = tl.minimum(rows, out_h - row) * out_w
        index = tl.load(indices + start + src, src < length, -1).to(tl.int32)
        values = tl.load(grad + start + src, src < length, 0).to(tl.float32)
        valid = (src < length) & (index >= 0) & (index < area)
        lo = tl.min(tl.where(valid, index, area), axis=0)
        hi = tl.max(tl.where(valid, index, -1), axis=0)
        origin = lo // width * width
        if hi - origin < block_in:
            oy = (2 * (y + origin // width) + 1) * out_h // (2 * height)
            local_row = tl.minimum(tl.maximum(oy - row, 0), rows - 1)
            owner = local_row * out_w + ox
            target = tl.where(valid, index - origin, -1)
            acc = _accumulate_tile(values, target, owner, dst, src, block_out)
            tl.atomic_add(
                result + plane * area + origin + dst, acc, mask=dst < area - origin
            )
        else:
            tl.atomic_add(result + plane * area + index, values, mask=valid)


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
            max(input.numel(), total) < (1 << 31) - block_in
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
        result = torch.zeros(input.shape, device=input.device, dtype=torch.float32)
        # Keep row divisions exact and the local coordinate products in range.
        if (
            compact
            and planes * out_h < 1 << 24
            and height <= 16384
            and width <= block_in
            and out_w <= block_out
        ):
            rows = max(
                1, min((block_in // width - 2) * out_h // height, block_out // out_w)
            )
            tiles = triton.cdiv(out_h, rows)
            programs = min(planes * tiles, limit)
            _backward_rows[(programs,)](
                grad,
                saved,
                result,
                planes,
                height,
                width,
                out_h,
                out_w,
                rows,
                tiles,
                block_in,
                block_out,
                multibuffer=False,
            )
        else:
            programs = min(triton.cdiv(total, block_out), limit)
            _scatter_gradient[(programs,)](
                grad, saved, result, total, input_area, output_area, block_out
            )
        return result.to(grad.dtype)
