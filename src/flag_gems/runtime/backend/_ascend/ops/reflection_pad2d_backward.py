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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
_MAX_GRID = 65535
_ROW_HALO_LIMIT = 2


@triton.jit
def _load_row(
    grad,
    row,
    row_valid,
    x,
    x_valid,
    LEFT,
    RIGHT,
    W,
    OW,
    STRIDE_W,
):
    center = x + LEFT
    value = tl.load(
        grad + row + center * STRIDE_W,
        row_valid & x_valid & (center >= 0) & (center < OW),
        other=0,
    ).to(tl.float32)
    if LEFT > 0 and RIGHT > 0 and LEFT + RIGHT < W - 1:
        # The left and right reflection intervals do not intersect.
        from_left = (x > 0) & (x <= LEFT)
        from_right = (x >= W - 1 - RIGHT) & (x < W - 1)
        reflected = tl.where(from_left, LEFT - x, 2 * (W - 1) + LEFT - x)
        value += tl.load(
            grad + row + reflected * STRIDE_W,
            row_valid & x_valid & (from_left | from_right),
            other=0,
        ).to(tl.float32)
    else:
        if LEFT > 0:
            left = LEFT - x
            value += tl.load(
                grad + row + left * STRIDE_W,
                row_valid & x_valid & (x > 0) & (left >= 0) & (left < OW),
                other=0,
            ).to(tl.float32)
        if RIGHT > 0:
            right = 2 * (W - 1) + LEFT - x
            value += tl.load(
                grad + row + right * STRIDE_W,
                row_valid & x_valid & (x < W - 1) & (right >= 0) & (right < OW),
                other=0,
            ).to(tl.float32)
    return value


@libentry()
@triton.jit(
    do_not_specialize=[
        "count",
        "start",
        "C",
        "H",
        "W",
        "OH",
        "OW",
        "LEFT",
        "RIGHT",
        "TOP",
        "BOTTOM",
        "SN",
        "SC",
        "SH",
        "SW",
    ]
)
def _reflection_pad2d_backward_flat(
    grad,
    out,
    count,
    start,
    C,
    H,
    W,
    OH,
    OW,
    LEFT,
    RIGHT,
    TOP,
    BOTTOM,
    SN,
    SC,
    SH,
    SW,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if WIDE:
        idx = idx.to(tl.int64)
        H = H.to(tl.int64)
        W = W.to(tl.int64)
    idx += start
    valid = idx < count
    x = idx % W
    plane_row = idx // W
    y = plane_row % H
    plane = plane_row // H
    if SN == C * SC:
        base = plane * SC
    else:
        base = plane // C * SN + plane % C * SC

    direct = y + TOP
    value = _load_row(
        grad + base,
        direct * SH,
        (direct >= 0) & (direct < OH),
        x,
        valid,
        LEFT,
        RIGHT,
        W,
        OW,
        SW,
    )
    if TOP > 0 and BOTTOM > 0 and TOP + BOTTOM < H - 1:
        from_top = (y > 0) & (y <= TOP)
        from_bottom = (y >= H - 1 - BOTTOM) & (y < H - 1)
        reflected = tl.where(from_top, TOP - y, 2 * (H - 1) + TOP - y)
        value += _load_row(
            grad + base,
            reflected * SH,
            from_top | from_bottom,
            x,
            valid,
            LEFT,
            RIGHT,
            W,
            OW,
            SW,
        )
    else:
        if TOP > 0:
            top = TOP - y
            value += _load_row(
                grad + base,
                top * SH,
                (y > 0) & (top >= 0) & (top < OH),
                x,
                valid,
                LEFT,
                RIGHT,
                W,
                OW,
                SW,
            )
        if BOTTOM > 0:
            bottom = 2 * (H - 1) + TOP - y
            value += _load_row(
                grad + base,
                bottom * SH,
                (y < H - 1) & (bottom >= 0) & (bottom < OH),
                x,
                valid,
                LEFT,
                RIGHT,
                W,
                OW,
                SW,
            )
    tl.store(out + idx, value, valid)


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def _transpose_spatial_planes(
    src,
    dst,
    M,
    N,
    TM: tl.constexpr,
    TN: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_n = tl.cdiv(N, TN)
    m = (pid // tiles_n) * TM
    n = (pid % tiles_n) * TN
    src_tile = tl.make_block_ptr(
        base=src,
        shape=(M, N),
        strides=(N, 1),
        offsets=(m, n),
        block_shape=(TM, TN),
        order=(1, 0),
    )
    dst_tile = tl.make_block_ptr(
        base=dst,
        shape=(N, M),
        strides=(M, 1),
        offsets=(n, m),
        block_shape=(TN, TM),
        order=(1, 0),
    )
    values = tl.load(src_tile, boundary_check=(0, 1), padding_option="zero")
    tl.store(dst_tile, tl.trans(values), boundary_check=(0, 1))


@triton.jit
def _spatial_load(src, index, plane, PLANES, BLOCK: tl.constexpr):
    tile = tl.make_block_ptr(
        base=src + index * PLANES,
        shape=(PLANES,),
        strides=(1,),
        offsets=(plane,),
        block_shape=(BLOCK,),
        order=(0,),
    )
    return tl.load(tile, boundary_check=(0,), padding_option="zero").to(tl.float32)


@triton.jit
def _spatial_row(
    src,
    x,
    row,
    plane,
    PLANES,
    BLOCK: tl.constexpr,
    W,
    L,
    R,
):
    value = _spatial_load(src, row + x + L, plane, PLANES, BLOCK)
    if L > 0:
        if (x > 0) & (x <= L):
            value += _spatial_load(src, row + L - x, plane, PLANES, BLOCK)
    if R > 0:
        if (x >= W - 1 - R) & (x < W - 1):
            value += _spatial_load(src, row + 2 * (W - 1) + L - x, plane, PLANES, BLOCK)
    return value


@libentry()
@triton.jit(do_not_specialize=["PLANES", "H", "W", "OW", "L", "R", "T", "B"])
def _fold_spatial_major(
    src,
    dst,
    PLANES,
    H,
    W,
    OW,
    L,
    R,
    T,
    B,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    per_position = tl.cdiv(PLANES, BLOCK)
    spatial = pid // per_position
    plane = pid % per_position * BLOCK
    y = spatial // W
    x = spatial % W
    value = _spatial_row(src, x, (y + T) * OW, plane, PLANES, BLOCK, W, L, R)
    if T > 0:
        if (y > 0) & (y <= T):
            value += _spatial_row(src, x, (T - y) * OW, plane, PLANES, BLOCK, W, L, R)
    if B > 0:
        if (y >= H - 1 - B) & (y < H - 1):
            reflected = (2 * (H - 1) + T - y) * OW
            value += _spatial_row(src, x, reflected, plane, PLANES, BLOCK, W, L, R)
    output = tl.make_block_ptr(
        base=dst + spatial * PLANES,
        shape=(PLANES,),
        strides=(1,),
        offsets=(plane,),
        block_shape=(BLOCK,),
        order=(0,),
    )
    tl.store(output, value.to(dst.dtype.element_ty), boundary_check=(0,))


def _launch_spatial_major(
    grad_output, result, planes, height, width, out_h, out_w, padding
):
    positions = height * width
    grad_positions = out_h * out_w
    plane_tile, spatial_tile = 64, 32
    block = 1024 if positions >= 784 else 512
    pack_grid = triton.cdiv(planes, plane_tile) * triton.cdiv(
        grad_positions, spatial_tile
    )
    fold_grid = positions * triton.cdiv(planes, block)
    unpack_grid = triton.cdiv(planes, plane_tile) * triton.cdiv(positions, spatial_tile)
    if max(pack_grid, fold_grid, unpack_grid) > _MAX_GRID:
        return False
    packed = torch.empty(
        (grad_positions, planes), device=grad_output.device, dtype=grad_output.dtype
    )
    folded = torch.empty(
        (positions, planes), device=grad_output.device, dtype=grad_output.dtype
    )
    _transpose_spatial_planes[(pack_grid,)](
        grad_output,
        packed,
        planes,
        grad_positions,
        plane_tile,
        spatial_tile,
        multibuffer=False,
    )
    _fold_spatial_major[(fold_grid,)](
        packed,
        folded,
        planes,
        height,
        width,
        out_w,
        *padding,
        block,
        multibuffer=False,
    )
    _transpose_spatial_planes[(unpack_grid,)](
        folded,
        result,
        positions,
        planes,
        spatial_tile,
        plane_tile,
        multibuffer=False,
    )
    return True


@triton.jit
def _load_halo_row(src, y, W, OW, L, COLS: tl.constexpr):
    row = tl.make_block_ptr(
        base=src + y * OW + L,
        shape=(W,),
        strides=(1,),
        offsets=(0,),
        block_shape=(COLS,),
        order=(0,),
    )
    return tl.load(row, boundary_check=(0,), padding_option="zero").to(tl.float32)


@triton.jit
def _load_halo_column(
    src,
    x,
    row,
    ys,
    H,
    OW,
    T,
    B,
    ROWS: tl.constexpr,
    HALO_LIMIT: tl.constexpr,
):
    col = tl.make_block_ptr(
        base=src + T * OW + x,
        shape=(H, 1),
        strides=(OW, 1),
        offsets=(row, 0),
        block_shape=(ROWS, 1),
        order=(1, 0),
    )
    value = tl.load(col, boundary_check=(0,), padding_option="zero").to(tl.float32)
    for y in tl.static_range(1, HALO_LIMIT + 1):
        if (y <= T) & (row <= y) & (y < row + ROWS):
            corner = tl.load(src + (T - y) * OW + x).to(tl.float32)
            value += tl.where(ys == y, corner, 0.0)
    for offset in tl.static_range(1, HALO_LIMIT + 1):
        y = H - 1 - offset
        if (offset <= B) & (row <= y) & (y < row + ROWS):
            corner = tl.load(src + (T + H - 1 + offset) * OW + x).to(tl.float32)
            value += tl.where(ys == y, corner, 0.0)
    return value


@libentry()
@triton.jit(do_not_specialize=["H", "W", "OH", "OW", "L", "R", "T", "B", "SLABS"])
def _fold_row_tiles(
    src,
    dst,
    H,
    W,
    OH,
    OW,
    L,
    R,
    T,
    B,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    SLABS,
    HALO_LIMIT: tl.constexpr,
):
    pid = tl.program_id(0)
    plane = pid // SLABS
    row = pid % SLABS * ROWS
    grad = src + plane * (OH * OW)
    center = tl.make_block_ptr(
        base=grad + T * OW + L,
        shape=(H, W),
        strides=(OW, 1),
        offsets=(row, 0),
        block_shape=(ROWS, COLS),
        order=(1, 0),
    )
    value = tl.load(center, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
    ys = row + tl.arange(0, ROWS)[:, None]
    xs = tl.arange(0, COLS)[None, :]
    for y in tl.static_range(1, HALO_LIMIT + 1):
        if (y <= T) & (row <= y) & (y < row + ROWS):
            halo = _load_halo_row(grad, T - y, W, OW, L, COLS)
            value += tl.where(ys == y, halo[None, :], 0.0)
    for offset in tl.static_range(1, HALO_LIMIT + 1):
        y = H - 1 - offset
        if (offset <= B) & (row <= y) & (y < row + ROWS):
            halo = _load_halo_row(grad, T + H - 1 + offset, W, OW, L, COLS)
            value += tl.where(ys == y, halo[None, :], 0.0)
    for x in tl.static_range(1, HALO_LIMIT + 1):
        if x <= L:
            halo = _load_halo_column(
                grad, L - x, row, ys, H, OW, T, B, ROWS, HALO_LIMIT
            )
            value += tl.where(xs == x, halo, 0.0)
    for offset in tl.static_range(1, HALO_LIMIT + 1):
        if offset <= R:
            right_x = W - 1 - offset
            halo = _load_halo_column(
                grad, L + W - 1 + offset, row, ys, H, OW, T, B, ROWS, HALO_LIMIT
            )
            value += tl.where(xs == right_x, halo, 0.0)
    output = tl.make_block_ptr(
        base=dst + plane * (H * W),
        shape=(H, W),
        strides=(W, 1),
        offsets=(row, 0),
        block_shape=(ROWS, COLS),
        order=(1, 0),
    )
    tl.store(output, value.to(dst.dtype.element_ty), boundary_check=(0, 1))


def _launch_row_tiles(
    grad_output, result, planes, height, width, out_h, out_w, padding
):
    rows = 16
    slabs = triton.cdiv(height, rows)
    grid = planes * slabs
    if grid > _MAX_GRID:
        return False
    _fold_row_tiles[(grid,)](
        grad_output,
        result,
        height,
        width,
        out_h,
        out_w,
        *padding,
        rows,
        128 if width <= 128 else 256,
        slabs,
        _ROW_HALO_LIMIT,
        multibuffer=False,
    )
    return True


def reflection_pad2d_backward(grad_output, self, padding):
    """Sum the padded gradient at each input position's reflected preimages."""
    logger.debug("GEMS_ASCEND REFLECTION_PAD2D_BACKWARD")
    if len(padding) != 4:
        raise ValueError("padding must be a sequence of 4 elements")
    if self.ndim not in (3, 4) or not all(self.shape[-3:]):
        raise RuntimeError("expected a 3D or 4D input with non-empty C, H and W")
    left, right, top, bottom = padding
    channels, height, width = self.shape[-3:]
    out_h, out_w = height + top + bottom, width + left + right
    if max(left, right) >= width or max(top, bottom) >= height:
        raise RuntimeError("padding size should be less than the input dimension")
    if out_h < 0 or out_w < 0 or (out_h == 0 and out_w == 0):
        raise RuntimeError("invalid reflection padding output size")
    if grad_output.shape != (*self.shape[:-2], out_h, out_w):
        raise RuntimeError("grad_output shape does not match the padded input")
    if grad_output.device != self.device or grad_output.dtype != self.dtype:
        raise RuntimeError("grad_output must have the same device and dtype as input")

    count = self.numel()
    if count and not grad_output.numel():
        return torch.zeros(self.shape, dtype=self.dtype, device=self.device)
    result = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    if not count:
        return result
    stride_c, stride_h, stride_w = grad_output.stride()[-3:]
    stride_n = grad_output.stride(0) if self.ndim == 4 else channels * stride_c
    max_grad_offset = sum(
        (size - 1) * stride
        for size, stride in zip(grad_output.shape, grad_output.stride())
    )
    block = 512
    wide = max(count + block, max_grad_offset) >= 2**31
    with torch_device_fn.device(self.device):
        planes = count // (height * width)
        if (
            planes >= 256
            and height * width <= 4096
            and width <= 64
            and grad_output.is_contiguous()
            and min(left, right, top, bottom) >= 0
            and not wide
            and _launch_spatial_major(
                grad_output, result, planes, height, width, out_h, out_w, padding
            )
        ):
            return result
        if (
            64 < width <= 256
            and min(left, right, top, bottom) >= 0
            and max(left, right, top, bottom) <= _ROW_HALO_LIMIT
            and grad_output.is_contiguous()
            and not wide
            and _launch_row_tiles(
                grad_output, result, planes, height, width, out_h, out_w, padding
            )
        ):
            return result
        # Each launch respects the runtime blockDim limit, including large
        # strided gradients and cases outside the contiguous tile path.
        # Wide index arithmetic avoids loss of precision in dynamic division
        # beyond the range of consecutively representable FP32 indices.
        wide = wide or count >= 2**24
        step = _MAX_GRID * block
        for start in range(0, count, step):
            grid = triton.cdiv(min(step, count - start), block)
            _reflection_pad2d_backward_flat[(grid,)](
                grad_output,
                result,
                count,
                start,
                channels,
                height,
                width,
                out_h,
                out_w,
                left,
                right,
                top,
                bottom,
                stride_n,
                stride_c,
                stride_h,
                stride_w,
                wide,
                block,
            )
    return result
