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

import logging
import operator

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
_MAX_GRID = 65535


@triton.jit
def _preimages(coord, length, padded, before, after):
    center = coord + before
    front = before - coord
    back = 2 * (length - 1) + before - coord
    center_valid = (center >= 0) & (center < padded)
    front_valid = (before > 0) & (coord > 0) & (front >= 0) & (front < padded)
    back_valid = (after > 0) & (coord < length - 1) & (back >= 0) & (back < padded)
    return center, front, back, center_valid, front_valid, back_valid


@triton.jit
def _bins(v, HALF: tl.constexpr):
    # From 64 upwards, every half is an integer multiple of 1/16. The sum of
    # nine such values is exact in FP32. Accumulate smaller terms apart.
    if HALF:
        large = tl.abs(v) >= 64.0
        return tl.where(large, v, 0.0), tl.where(large, 0.0, v)
    else:
        return v, tl.full(v.shape, 0.0, tl.float32)


@triton.jit
def _load_strided_row(grad, row, valid, x, w, ow, left, right, sw):
    center, front, back, vc, vf, vb = _preimages(x, w, ow, left, right)
    val = tl.load(grad + row + center * sw, valid & vc, other=0).to(tl.float32)
    hi, lo = _bins(val, grad.dtype.element_ty == tl.float16)
    if left > 0 and right > 0 and left + right < w - 1:
        reflected = tl.where(vf, front, back)
        val = tl.load(grad + row + reflected * sw, valid & (vf | vb), other=0).to(
            tl.float32
        )
        a, b = _bins(val, grad.dtype.element_ty == tl.float16)
        hi += a
        lo += b
    else:
        if left > 0:
            val = tl.load(grad + row + front * sw, valid & vf, other=0).to(tl.float32)
            a, b = _bins(val, grad.dtype.element_ty == tl.float16)
            hi += a
            lo += b
        if right > 0:
            val = tl.load(grad + row + back * sw, valid & vb, other=0).to(tl.float32)
            a, b = _bins(val, grad.dtype.element_ty == tl.float16)
            hi += a
            lo += b
    return hi, lo


@triton.jit
def _fold_strided_tile(
    grad,
    out,
    tile,
    count,
    c,
    h,
    w,
    oh,
    ow,
    left,
    right,
    top,
    bottom,
    sn,
    sc,
    sh,
    sw,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if WIDE:
        tile = tile.to(tl.int64)
        c = c.to(tl.int64)
        h = h.to(tl.int64)
        w = w.to(tl.int64)
    idx = tile * BLOCK + tl.arange(0, BLOCK)
    x = idx % w
    row = idx // w
    y = row % h
    plane = row // h
    if sn == c * sc:
        base = grad + plane * sc
    else:
        base = grad + plane // c * sn + plane % c * sc
    valid = idx < count
    center, front, back, vc, vf, vb = _preimages(y, h, oh, top, bottom)
    value, small = _load_strided_row(
        base, center * sh, valid & vc, x, w, ow, left, right, sw
    )
    if top > 0 and bottom > 0 and top + bottom < h - 1:
        reflected = tl.where(vf, front, back)
        a, b = _load_strided_row(
            base, reflected * sh, valid & (vf | vb), x, w, ow, left, right, sw
        )
        value += a
        small += b
    else:
        if top > 0:
            a, b = _load_strided_row(
                base, front * sh, valid & vf, x, w, ow, left, right, sw
            )
            value += a
            small += b
        if bottom > 0:
            a, b = _load_strided_row(
                base, back * sh, valid & vb, x, w, ow, left, right, sw
            )
            value += a
            small += b
    if grad.dtype.element_ty == tl.float16:
        value += small
    tl.store(out + idx, value, valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "tiles",
        "count",
        "c",
        "h",
        "w",
        "oh",
        "ow",
        "left",
        "right",
        "top",
        "bottom",
        "sn",
        "sc",
        "sh",
        "sw",
    ]
)
def _fold_strided(
    grad,
    out,
    tiles,
    count,
    c,
    h,
    w,
    oh,
    ow,
    left,
    right,
    top,
    bottom,
    sn,
    sc,
    sh,
    sw,
    COPY: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        if COPY:
            base = tile.to(tl.int64) * BLOCK
            i = tl.arange(0, BLOCK)
            if sn == 0 and sc == 0 and sh == 0 and sw == 0:
                value = tl.full((BLOCK,), tl.load(grad), grad.dtype.element_ty)
            else:
                value = tl.load(grad + base + i, i < count - base, other=0.0)
            tl.store(out + base + i, value, i < count - base)
        else:
            _fold_strided_tile(
                grad,
                out,
                tile,
                count,
                c,
                h,
                w,
                oh,
                ow,
                left,
                right,
                top,
                bottom,
                sn,
                sc,
                sh,
                sw,
                WIDE,
                BLOCK,
            )


@triton.jit
def _two_sum(a, b):
    # Keep low bits that can become significant after cancellation.
    total = a + b
    part = total - a
    return total, (a - (total - part)) + (b - part)


@triton.jit
def _fold_four(a, b, c, d):
    first, err1 = _two_sum(a, b)
    second, err2 = _two_sum(c, d)
    total = first + second
    return tl.where(tl.abs(total) == float("inf"), total, total + (err1 + err2))


@libentry()
@triton.jit(
    do_not_specialize=[
        "planes",
        "c",
        "h",
        "w",
        "oh",
        "ow",
        "left",
        "right",
        "top",
        "bottom",
        "sn",
        "sc",
        "sh",
        "sw",
        "pack",
        "rows",
        "slabs",
        "tiles",
    ]
)
def _fold_local(
    src,
    dst,
    planes,
    c,
    h,
    w,
    oh,
    ow,
    left,
    right,
    top,
    bottom,
    sn,
    sc,
    sh,
    sw,
    pack,
    rows,
    slabs,
    tiles,
    PACKED: tl.constexpr,
    OVERLAP: tl.constexpr,
    CORNERS: tl.constexpr,
    BLOCK: tl.constexpr,
    LOAD: tl.constexpr,
):
    # A whole number of slabs per wave keeps the gather map invariant as
    # a program moves between planes. Reserve the last lane as a zero.
    slab = tl.program_id(0) % slabs
    row = slab * rows
    n = tl.minimum(rows, h - row)
    first = tl.where(row <= top, 0, row + top)
    last = tl.where(row + n >= h - bottom, oh, row + n + top)
    i = tl.arange(0, BLOCK)
    if PACKED:
        p = i // (h * w)
        j = i - p * h * w
        offset = p * (oh * ow)
        valid = p < pack
    else:
        j = i
        offset = 0
        valid = i < n * w
    y0 = j // w
    y = row + y0
    x = j - y0 * w
    # Prefer the front halo when a point has two reflected preimages.
    vx = ((x > 0) & (x <= left)) | ((x < w - 1) & (x >= w - 1 - right))
    vy = ((y > 0) & (y <= top)) | ((y < h - 1) & (y >= h - 1 - bottom))
    xx = tl.where((x > 0) & (x <= left), left - x, 2 * (w - 1) + left - x)
    yy = tl.where((y > 0) & (y <= top), top - y, 2 * (h - 1) + top - y)
    yc = offset + (y + top - first) * sh
    yr = offset + (yy - first) * sh
    center = tl.minimum(yc + (x + left) * sw, LOAD - 1)
    horiz = tl.where(vx & valid, yc + xx * sw, LOAD - 1)
    vert = tl.where(vy & valid, yr + (x + left) * sw, LOAD - 1)
    corner = tl.where(vx & vy & valid, yr + xx * sw, LOAD - 1)
    if CORNERS:
        # All four-way contributions fit in a smaller contiguous vector.
        dx = left + right
        dy = top + bottom
        q = tl.arange(0, CORNERS)
        plane_idx = q // (dx * dy)
        u = (q // dx) % dy
        v = q % dx
        z = tl.where(u < top, u + 1, h - 1 - bottom + u - top)
        t = tl.where(v < left, v + 1, w - 1 - right + v - left)
        zr = tl.where(u < top, top - z, 2 * (h - 1) + top - z)
        tr = tl.where(v < left, left - t, 2 * (w - 1) + left - t)
        use = (plane_idx < pack) & (z >= row) & (z < row + n)
        start = plane_idx * oh * ow
        base = start + (z + top - first) * sh
        mirror = start + (zr - first) * sh
        ia = tl.where(use, base + (t + left) * sw, LOAD - 1)
        ib = tl.where(use, base + tr * sw, LOAD - 1)
        ic = tl.where(use, mirror + (t + left) * sw, LOAD - 1)
        idd = tl.where(use, mirror + tr * sw, LOAD - 1)
        indexes = tl.full((4 * CORNERS,), LOAD - 1, tl.int32)
        indexes = al.insert_slice(indexes, ia, (0,), (CORNERS,), (1,))
        indexes = al.insert_slice(indexes, ib, (CORNERS,), (CORNERS,), (1,))
        indexes = al.insert_slice(indexes, ic, (2 * CORNERS,), (CORNERS,), (1,))
        indexes = al.insert_slice(indexes, idd, (3 * CORNERS,), (CORNERS,), (1,))
        sy = tl.where(y <= top, y - 1, dy + y - h + 1)
        sx = tl.where(x <= left, x - 1, dx + x - w + 1)
        if PACKED:
            sy += p * dy
        dual = vx & vy & valid
        correction = tl.where(dual, sy * dx + sx, CORNERS - 1)
        center = tl.where(dual, LOAD - 1, center)
        extra = tl.where(dual, LOAD - CORNERS + correction, tl.where(vy, vert, horiz))
    if OVERLAP:
        # Three preimages along either axis require up to five more terms.
        both_x = valid & (x > 0) & (x <= left) & (x < w - 1) & (x >= w - 1 - right)
        both_y = valid & (y > 0) & (y <= top) & (y < h - 1) & (y >= h - 1 - bottom)
        x_last = (2 * (w - 1) + left - x) * sw
        y_last = offset + (2 * (h - 1) + top - y - first) * sh
        cx = tl.where(both_x, yc + x_last, LOAD - 1)
        rx = tl.where(both_x & vy, yr + x_last, LOAD - 1)
        cy = tl.where(both_y, y_last + (x + left) * sw, LOAD - 1)
        ry = tl.where(both_y & vx, y_last + xx * sw, LOAD - 1)
        xy = tl.where(both_y & both_x, y_last + x_last, LOAD - 1)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        plane = tile // slabs * pack
        if PACKED:
            k = tl.minimum(pack, planes - plane)
            addr = src + plane.to(tl.int64) * oh * ow
            length = k * oh * ow
            count = k * h * w
        else:
            addr = (
                src
                + (plane // c).to(tl.int64) * sn
                + (plane % c).to(tl.int64) * sc
                + first.to(tl.int64) * sh
            )
            length = (last - first - 1) * sh + (ow - 1) * sw + 1
            count = n * w
        a = tl.arange(0, LOAD)
        if OVERLAP and src.dtype.element_ty == tl.float16:
            values = tl.load(addr + a, a < length, other=0.0).to(tl.float32)
            indices = (center, horiz, vert, corner, cx, rx, cy, ry, xy)
            res = tl.full((BLOCK,), 0.0, tl.float32)
            small = tl.full((BLOCK,), 0.0, tl.float32)
            for term in tl.static_range(9):
                hi, lo = _bins(tl.gather(values, indices[term], 0), True)
                res += hi
                small += lo
            res += small
        else:
            values = tl.load(addr + a, a < length, other=0.0).to(tl.float32)
            # Four inputs below 128 have combined FP32 rounding error
            # below 2**-14. Only larger terms may require compensation.
            if CORNERS:
                samples = tl.gather(values, indexes, 0)
                aa = al.extract_slice(samples, (0,), (CORNERS,), (1,))
                bb = al.extract_slice(samples, (CORNERS,), (CORNERS,), (1,))
                cc = al.extract_slice(samples, (2 * CORNERS,), (CORNERS,), (1,))
                dd = al.extract_slice(samples, (3 * CORNERS,), (CORNERS,), (1,))
                if tl.max(tl.abs(samples), 0) >= 128.0:
                    exact = _fold_four(aa, bb, cc, dd)
                else:
                    exact = (aa + bb) + (cc + dd)
                values = al.insert_slice(
                    values, exact, (LOAD - CORNERS,), (CORNERS,), (1,)
                )
                res = tl.gather(values, center, 0) + tl.gather(values, extra, 0)
            elif src.dtype.element_ty == tl.float16:
                aa = tl.gather(values, center, 0).to(tl.float32)
                bb = tl.gather(values, horiz, 0).to(tl.float32)
                cc = tl.gather(values, vert, 0).to(tl.float32)
                dd = tl.gather(values, corner, 0).to(tl.float32)
                if tl.max(tl.abs(values), 0) >= 128.0:
                    res = _fold_four(aa, bb, cc, dd)
                else:
                    res = (aa + bb) + (cc + dd)
            else:
                res = tl.gather(values, center, 0) + tl.gather(values, horiz, 0)
                res += tl.gather(values, vert, 0) + tl.gather(values, corner, 0)
            if OVERLAP:
                res += tl.gather(values, cx, 0) + tl.gather(values, rx, 0)
                res += tl.gather(values, cy, 0) + tl.gather(values, ry, 0)
                res += tl.gather(values, xy, 0)
        tl.store(dst + (plane.to(tl.int64) * h + row) * w + i, res, i < count)


@triton.jit
def _fold_columns(
    src, dst, tile, h, w, oh, ow, left, right, top, bottom, columns, BLOCK: tl.constexpr
):
    # A wide row does not fit in UB. Keep space on both sides for its halo.
    line = tile // columns
    col = (tile - line * columns) * (BLOCK // 2)
    plane = line // h
    y = line - plane * h
    row = src + plane.to(tl.int64) * oh * ow + col
    a = tl.arange(0, BLOCK)
    size = tl.minimum(ow - col, BLOCK - 1)
    v = tl.load(row + (y + top).to(tl.int64) * ow + a, a < size, other=0.0).to(
        tl.float32
    )
    if ((y > 0) & (y <= top)) | ((y < h - 1) & (y >= h - 1 - bottom)):
        reflected = tl.where(y <= top, top - y, 2 * (h - 1) + top - y)
        mirror_row = tl.load(
            row + reflected.to(tl.int64) * ow + a, a < size, other=0.0
        ).to(tl.float32)
    else:
        mirror_row = tl.full((BLOCK,), 0.0, tl.float32)
    i = tl.arange(0, BLOCK // 2)
    x = col + i
    valid = ((x > 0) & (x <= left)) | ((x < w - 1) & (x >= w - 1 - right))
    mirror = tl.where(x <= left, left - x, 2 * (w - 1) + left - x)
    ix = tl.where(valid, mirror - col, BLOCK - 1)
    if src.dtype.element_ty == tl.float16:
        out = _fold_four(
            tl.gather(v, i + left, 0),
            tl.gather(v, ix, 0),
            tl.gather(mirror_row, i + left, 0),
            tl.gather(mirror_row, ix, 0),
        )
    else:
        v += mirror_row
        out = tl.gather(v, i + left, 0) + tl.gather(v, ix, 0)
    tl.store(dst + line.to(tl.int64) * w + x, out, x < w)


@libentry()
@triton.jit(
    do_not_specialize=[
        "h",
        "w",
        "oh",
        "ow",
        "left",
        "right",
        "top",
        "bottom",
        "rows",
        "slabs",
        "tiles",
        "columns",
    ]
)
def _fold_strip(
    src,
    dst,
    h,
    w,
    oh,
    ow,
    left,
    right,
    top,
    bottom,
    rows,
    slabs,
    tiles,
    columns,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if SPLIT:
        for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
            _fold_columns(
                src, dst, tile, h, w, oh, ow, left, right, top, bottom, columns, BLOCK
            )
        return
    # The horizontal mapping is shared across all complete rows.
    i = tl.arange(0, BLOCK)
    y = i // w
    x = i - y * w
    vx = ((x > 0) & (x <= left)) | ((x < w - 1) & (x >= w - 1 - right))
    xx = tl.where(x <= left, left - x, 2 * (w - 1) + left - x)
    center = tl.minimum(y * ow + x + left, BLOCK - 1)
    horiz = tl.where(vx & (y < rows), y * ow + xx, BLOCK - 1)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        plane = tile // slabs
        row = (tile - plane * slabs) * rows
        n = tl.minimum(rows, h - row)
        addr = src + plane.to(tl.int64) * oh * ow
        ptr = tl.make_block_ptr(
            base=addr + (row + top).to(tl.int64) * ow,
            shape=(n * ow,),
            strides=(1,),
            offsets=(0,),
            block_shape=(BLOCK,),
            order=(0,),
        )
        v = tl.load(ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
        if ((top > 0) & (row <= top)) | ((bottom > 0) & (row + n >= h - bottom)):
            lower = row > top
            start = tl.where(lower, h + top, 0)
            height = tl.where(lower, bottom, top)
            halo = tl.make_block_ptr(
                base=addr + start.to(tl.int64) * ow,
                shape=(height * ow,),
                strides=(1,),
                offsets=(0,),
                block_shape=(BLOCK // 2,),
                order=(0,),
            )
            a = tl.load(halo, boundary_check=(0,), padding_option="zero").to(tl.float32)
            ry = tl.where(lower, h - 2 - row, top - row) - i // ow
            rev = tl.where(
                (ry >= 0) & (ry < height) & (i < rows * ow),
                ry * ow + (i - (i // ow) * ow),
                BLOCK // 2 - 1,
            )
            if src.dtype.element_ty == tl.float16:
                reflected = tl.gather(a, rev, 0)
                # Keep the error of the vertical sums until the horizontal
                # pairs have cancelled. Both gathers share one index map.
                v, error = _two_sum(v, reflected)
                rounded = tl.gather(v, center, 0) + tl.gather(v, horiz, 0)
                residual = tl.gather(error, center, 0) + tl.gather(error, horiz, 0)
                res = tl.where(
                    tl.abs(rounded) == float("inf"), rounded, rounded + residual
                )
            else:
                v += tl.gather(a, rev, 0)
        else:
            if src.dtype.element_ty == tl.float16:
                res = tl.gather(v, center, 0) + tl.gather(v, horiz, 0)
        if src.dtype.element_ty != tl.float16:
            res = tl.gather(v, center, 0) + tl.gather(v, horiz, 0)
        out = tl.make_block_ptr(
            base=dst + (plane.to(tl.int64) * h + row) * w,
            shape=(n * w,),
            strides=(1,),
            offsets=(0,),
            block_shape=(BLOCK,),
            order=(0,),
        )
        tl.store(out, res.to(dst.dtype.element_ty), boundary_check=(0,))


def reflection_pad2d_backward(grad_output, self, padding):
    """Sum the padded gradient at each input position's reflected preimages."""
    logger.debug("GEMS_ASCEND REFLECTION_PAD2D_BACKWARD")
    if len(padding) != 4:
        raise ValueError("padding must be a sequence of 4 elements")
    if self.ndim not in (3, 4) or not all(self.shape[-3:]):
        raise RuntimeError("expected a 3D or 4D input with non-empty C, H and W")
    padding = tuple(operator.index(value) for value in padding)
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
    with torch_device_fn.device(self.device):
        cores = torch_device_fn.get_device_properties(self.device).vector_core_num
        # Resident work is bounded by the vector cores and the runtime grid limit.
        grid_limit = min(_MAX_GRID, cores)
        positions = height * width
        planes = count // positions
        contiguous = grad_output.is_contiguous()
        positive_padding = min(padding) >= 0
        copy = not any(padding) and (contiguous or max_grad_offset == 0)
        disjoint = (
            positive_padding and left + right < width - 1 and top + bottom < height - 1
        )
        if copy and max_grad_offset == 0:
            stride_n = stride_c = stride_h = stride_w = 0
        if disjoint and contiguous and not copy:
            # Subdivide low-occupancy inputs into smaller tiles. One lane
            # stays zero for absent reflected samples.
            block = 1024 if count <= cores * 4096 and out_w < 512 else 4096
            rows = (block - 1) // out_w
            column_tiles = 0
            halo_fits = max(top, bottom) * out_w < block // 2
            if out_w >= block or not halo_fits:
                if left + 2 * right < block // 2 and (
                    out_w >= block or out_h * out_w >= 4096
                ):
                    column_tiles = triton.cdiv(width, block // 2)
                    tiles = planes * height * column_tiles
            full_rows = (
                rows > 0
                and height > rows + top + bottom
                and halo_fits
                and (planes < cores or positions > 4096)
            )
            if full_rows or column_tiles:
                slabs = triton.cdiv(height, max(1, rows))
                if full_rows:
                    tiles = planes * slabs
                _fold_strip[(min(cores, tiles),)](
                    grad_output,
                    result,
                    height,
                    width,
                    out_h,
                    out_w,
                    *padding,
                    rows,
                    slabs,
                    tiles,
                    column_tiles,
                    bool(column_tiles),
                    block,
                    multibuffer=True,
                )
                return result
        if positive_padding and not copy:
            # Amortize the local index map over complete channel planes.
            block = 2048 if disjoint else 512
            packed = (
                contiguous
                and planes >= cores
                and positions <= block
                and out_h * out_w < 4096
            )
            if packed:
                # Allow a larger input tile if halos limit occupancy.
                load = 4096
                if (
                    grad_output.dtype == torch.float16
                    and disjoint
                    and block * out_h * out_w > positions * load
                ):
                    load = 8192
                pack = min(block // positions, (load - 1) // (out_h * out_w))
                rows = height
            else:
                pack = 1
                block = 1024 if not contiguous or count <= cores * 4096 else 2048
                load = 8192 if not contiguous else block * 2
                if not disjoint:
                    block = 512
                # The farthest halo sample lies at most twice its pad from
                # the center. Allow full-plane staging for transposed views.
                span = (out_w - 1) * stride_w + 1
                rows = 0
                if span < load:
                    available = 1 + (load - 1 - span) // max(stride_h, 1)
                    if available >= out_h:
                        rows = height
                    elif height > available + 2 * (top + bottom):
                        rows = available - 2 * max(top, bottom)
                    else:
                        rows = available - 2 * (top + bottom)
                    rows = min(block // width, rows)
            if rows > 0:
                slabs = triton.cdiv(height, rows)
                tiles = triton.cdiv(planes, pack) * slabs
                grid = max(1, cores // slabs) * slabs
                if grid <= _MAX_GRID:
                    # Reuse spare UB for one or four FP32 vectors. Keep
                    # a zero lane for points outside the reflected bands.
                    corners = (left + right) * (top + bottom) * pack
                    capacity = 0
                    if (
                        grad_output.dtype == torch.float16
                        and disjoint
                        and contiguous
                        and 0 < corners < 256
                    ):
                        need = 64 if corners < 64 else 256
                        if pack * out_h * out_w + need <= load:
                            capacity = need
                    _fold_local[(min(grid, tiles),)](
                        grad_output,
                        result,
                        planes,
                        channels,
                        height,
                        width,
                        out_h,
                        out_w,
                        *padding,
                        stride_n,
                        stride_c,
                        stride_h,
                        stride_w,
                        pack,
                        rows,
                        slabs,
                        tiles,
                        packed,
                        not disjoint,
                        capacity,
                        block,
                        load,
                        multibuffer=False,
                    )
                    return result
        block = 8192 if copy else 512
        tiles = triton.cdiv(count, block)
        wide = not copy and max(count + block, max_grad_offset) >= 2**24
        _fold_strided[(min(tiles, grid_limit),)](
            grad_output,
            result,
            tiles,
            count,
            channels,
            height,
            width,
            out_h,
            out_w,
            *padding,
            stride_n,
            stride_c,
            stride_h,
            stride_w,
            copy,
            wide,
            block,
            multibuffer=False,
        )
    return result
