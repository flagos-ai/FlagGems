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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import can_use_int32_index

logger = logging.getLogger(__name__)

_SLAB_WIDTH_SHIFT = 23
_SLAB_GRID_SHIFT = 16


@triton.jit
def _reflect(coordinate, pad, length):
    mirrored = tl.abs(coordinate - pad)
    return tl.minimum(mirrored, 2 * (length - 1) - mirrored)


@triton.jit
def _slab_quotient(index, divisor, reciprocal, shift: tl.constexpr):
    # Program indices fit in 16 bits. The rounded-up reciprocal overshoots
    # the quotient by at most one, and the unsigned product fits in 32 bits.
    estimate = ((index.to(tl.uint32) * reciprocal.to(tl.uint32)) >> shift).to(tl.int32)
    return estimate - (estimate * divisor > index).to(tl.int32)


@libentry()
@triton.jit(
    do_not_specialize=[
        "elements",
        "C",
        "D",
        "H",
        "W",
        "OD",
        "OH",
        "OW",
        "FRONT",
        "TOP",
        "LEFT",
        "SN",
        "SC",
        "SD",
        "SH",
        "SW",
        "TN",
        "TC",
        "TD",
        "TH",
        "TW",
    ]
)
def _reflection_pad3d_flat(
    source,
    destination,
    elements,
    C,
    D,
    H,
    W,
    OD,
    OH,
    OW,
    FRONT,
    TOP,
    LEFT,
    SN,
    SC,
    SD,
    SH,
    SW,
    TN,
    TC,
    TD,
    TH,
    TW,
    PACK: tl.constexpr,
    DENSE: tl.constexpr,
    COPY: tl.constexpr,
    WIDE: tl.constexpr,
    NEGATE: tl.constexpr,
    CONJUGATE: tl.constexpr,
    COMPONENT_WORDS: tl.constexpr,
    FLOAT_SIGN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if WIDE:
        elements = elements.to(tl.int64)
    for block in range(tl.program_id(0), tl.cdiv(elements, BLOCK), tl.num_programs(0)):
        if WIDE:
            block = block.to(tl.int64)
        offset = block * BLOCK + tl.arange(0, BLOCK)
        if DENSE and COPY:
            source_offset = offset
            destination_offset = offset
        else:
            voxel = offset // PACK
            w = voxel % OW
            row = voxel // OW
            h = row % OH
            plane = row // OH
            d = plane % OD
            nc = plane // OD
            if COPY:
                iw = w
                ih = h
                id_ = d
            else:
                iw = _reflect(w, LEFT, W)
                ih = _reflect(h, TOP, H)
                id_ = _reflect(d, FRONT, D)
            if DENSE:
                source_offset = (((nc * D + id_) * H + ih) * W + iw) * PACK
                destination_offset = offset
            else:
                n = nc // C
                c = nc % C
                source_offset = (n * SN + c * SC + id_ * SD + ih * SH + iw * SW) * PACK
                destination_offset = (
                    n * TN + c * TC + d * TD + h * TH + w * TW
                ) * PACK + offset % PACK
            source_offset += offset % PACK
        mask = offset < elements
        value = tl.load(source + source_offset, mask, other=0)
        if NEGATE or CONJUGATE:
            word = offset % PACK
            if FLOAT_SIGN:
                flip = word % COMPONENT_WORDS == COMPONENT_WORDS - 1
                if CONJUGATE:
                    flip &= (word >= COMPONENT_WORDS) != NEGATE
                value ^= tl.where(flip, FLOAT_SIGN, 0).to(value.dtype)
            elif PACK == 2:
                # A two-word integer negation carries into the high word if
                # its low word is zero.
                low = tl.load(source + source_offset - word, mask, other=0)
                value = tl.where(word == 0, -value, ~value + (low == 0).to(value.dtype))
            else:
                value = -value
        tl.store(destination + destination_offset, value, mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "D",
        "H",
        "W",
        "OD",
        "OH",
        "OW",
        "FRONT",
        "TOP",
        "LEFT",
        "OW_RECIPROCAL",
        "TILES",
        "TILES_RECIPROCAL",
        "OD_RECIPROCAL",
    ]
)
def _reflection_pad3d_slab(
    source,
    destination,
    D,
    H,
    W,
    OD,
    OH,
    OW,
    FRONT,
    TOP,
    LEFT,
    OW_RECIPROCAL,
    RECIP_SHIFT: tl.constexpr,
    GRID_SHIFT: tl.constexpr,
    ROWS: tl.constexpr,
    TILES,
    TILES_RECIPROCAL,
    OD_RECIPROCAL,
    IN_W: tl.constexpr,
    OUT_W: tl.constexpr,
    FULL_IN_WIDTH: tl.constexpr,
    ONE_HEIGHT_TILE: tl.constexpr,
    PACKED: tl.constexpr,
):
    program = tl.program_id(0)
    if ONE_HEIGHT_TILE:
        plane = program
        h_start = 0
    else:
        plane = _slab_quotient(program, TILES, TILES_RECIPROCAL, GRID_SHIFT)
        h_start = (program - plane * TILES) * ROWS
    h_end = tl.minimum(h_start + ROWS, OH)
    nc = _slab_quotient(plane, OD, OD_RECIPROCAL, GRID_SHIFT)
    d = plane - nc * OD
    id_ = _reflect(d, FRONT, D)
    # A reflected interval of ROWS spans at most ROWS source rows.
    h_first = _reflect(h_start, TOP, H)
    h_last = _reflect(h_end - 1, TOP, H)
    start = tl.minimum(h_first, h_last)
    start = tl.where((h_start <= TOP) & (TOP < h_end), 0, start)

    row_stride = IN_W if FULL_IN_WIDTH else W
    src = tl.make_block_ptr(
        base=source + (nc * D + id_) * H * row_stride,
        shape=(H, row_stride),
        strides=(row_stride, 1),
        offsets=(start, 0),
        block_shape=(ROWS, IN_W),
        order=(1, 0),
    )
    if FULL_IN_WIDTH:
        value = tl.load(src, boundary_check=(0,), padding_option="zero")
    else:
        value = tl.load(src, boundary_check=(0, 1), padding_option="zero")
    if value.dtype == tl.int16:
        # A3 gather accepts FP16 payloads. Bitcasting keeps the raw BF16 words
        # while giving gather a supported type.
        value = value.to(tl.float16, bitcast=True)
    if PACKED:
        # Flatten the valid slab at runtime so different widths in the same
        # tile share one binary and still write a contiguous output span.
        position = tl.arange(0, ROWS * OUT_W)
        local_row = (position * OW_RECIPROCAL) >> RECIP_SHIFT
        row = h_start + local_row
        column = position - local_row * OW
        valid = row < h_end
        ir = tl.where(valid, _reflect(row, TOP, H) - start, 0)
        iw = tl.where(valid, _reflect(column, LEFT, row_stride), 0)
        data = tl.gather(value.reshape(ROWS * IN_W), ir * IN_W + iw, 0)
        dst = tl.make_block_ptr(
            base=destination + (plane * OH + h_start) * OW,
            shape=((h_end - h_start) * OW,),
            strides=(1,),
            offsets=(0,),
            block_shape=(ROWS * OUT_W,),
            order=(0,),
        )
        tl.store(
            dst,
            data.to(destination.dtype.element_ty, bitcast=True),
            boundary_check=(0,),
        )
    else:
        r = tl.arange(0, ROWS)
        ow = tl.arange(0, OUT_W)
        valid_r = r + h_start < OH
        valid_w = ow < OW
        ir = tl.where(valid_r, _reflect(r + h_start, TOP, H) - start, 0)
        iw = tl.where(valid_w, _reflect(ow, LEFT, row_stride), 0)
        offsets = ir[:, None] * IN_W + iw[None, :]
        data = tl.gather(value.reshape(ROWS * IN_W), offsets.reshape(ROWS * OUT_W), 0)
        dst = tl.make_block_ptr(
            base=destination + plane * OH * OW,
            shape=(OH, OW),
            strides=(OW, 1),
            offsets=(h_start, 0),
            block_shape=(ROWS, OUT_W),
            order=(1, 0),
        )
        data = data.to(destination.dtype.element_ty, bitcast=True)
        tl.store(dst, data.reshape(ROWS, OUT_W), boundary_check=(0, 1))


def _strides5(tensor):
    strides = tensor.stride()
    return (0, *strides) if tensor.ndim == 4 else strides


def _launch(input, out, front, top, left):
    # Wider elements are moved as adjacent 32-bit words. This also covers complex
    # storage without performing any floating-point or complex arithmetic.
    pack = max(1, input.element_size() // 4)
    negate = input.is_neg() != out.is_neg()
    conjugate = input.is_conj() != out.is_conj()
    has_view_bits = negate or conjugate
    word_bytes = input.element_size() // pack
    component_words = pack // (2 if input.is_complex() else 1)
    float_sign = (
        1 << (8 * word_bytes - 1)
        if has_view_bits and (input.is_floating_point() or input.is_complex())
        else 0
    )
    storage_type = None
    if pack > 1:
        storage_type = tl.uint32
    elif float_sign:
        storage_type = {1: tl.uint8, 2: tl.uint16, 4: tl.uint32}[word_bytes]
    elif input.dtype == torch.bfloat16:
        # Some Ascend lowering paths promote BF16 gathers to FP32 and back.
        # Move the original storage words to preserve NaN payloads as well.
        storage_type = tl.int16
    elif input.dtype == torch.bool:
        storage_type = tl.uint8
    source = triton.reinterpret(input, storage_type) if storage_type else input
    destination = triton.reinterpret(out, storage_type) if storage_type else out

    channels, depth, height, width = input.shape[-4:]
    out_depth, out_height, out_width = out.shape[-3:]
    elements = out.numel() * pack
    block = min(2048, max(128, triton.next_power_of_2(triton.cdiv(elements, 80))))
    dense = input.is_contiguous() and out.is_contiguous()
    copy = front == top == left == 0 and (depth, height, width) == (
        out_depth,
        out_height,
        out_width,
    )
    wide = (
        elements + block - 1 >= 2**31
        or not can_use_int32_index(input)
        or not can_use_int32_index(out)
        or (
            pack > 1
            and not dense
            and any(
                sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
                * pack
                >= 2**31 - pack
                for t in (input, out)
            )
        )
    )

    in_width_tile = triton.next_power_of_2(width)
    out_width_tile = triton.next_power_of_2(out_width)
    slab_width = max(in_width_tile, out_width_tile)
    can_tile_slab = (
        dense
        and not copy
        and not wide
        and not has_view_bits
        and slab_width <= 256
        and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    if can_tile_slab:
        slab_rows = min(triton.next_power_of_2(out_height), 64, 8192 // slab_width)
        height_tiles = triton.cdiv(out_height, slab_rows)
        depth_planes = out.numel() // (out_height * out_width)
        slab_grid = depth_planes * height_tiles
    else:
        slab_grid = 0
    # Ascend's launcher encodes the number of programs in a uint16.
    if 0 < slab_grid <= 65535:
        with torch_device_fn.device(input.device):
            _reflection_pad3d_slab[(slab_grid,)](
                source,
                destination,
                depth,
                height,
                width,
                out_depth,
                out_height,
                out_width,
                front,
                top,
                left,
                # Rounded-up reciprocal is exact over the padded slab:
                # position < 8192, width <= 256, and the error is < 1/width.
                triton.cdiv(1 << _SLAB_WIDTH_SHIFT, out_width),
                _SLAB_WIDTH_SHIFT,
                _SLAB_GRID_SHIFT,
                slab_rows,
                height_tiles,
                triton.cdiv(1 << _SLAB_GRID_SHIFT, height_tiles),
                triton.cdiv(1 << _SLAB_GRID_SHIFT, out_depth),
                in_width_tile,
                out_width_tile,
                width == in_width_tile,
                height_tiles == 1,
                out_width != out_width_tile and slab_rows * out_width >= 1024,
                multibuffer=slab_rows * slab_width > 4096,
            )
        return

    with torch_device_fn.device(input.device):
        _reflection_pad3d_flat[(min(65535, triton.cdiv(elements, block)),)](
            source,
            destination,
            elements,
            channels,
            depth,
            height,
            width,
            out_depth,
            out_height,
            out_width,
            front,
            top,
            left,
            *(_strides5(input) if not dense else (0,) * 5),
            *(_strides5(out) if not dense else (0,) * 5),
            pack,
            dense,
            copy,
            wide,
            negate,
            conjugate,
            component_words,
            float_sign,
            block,
        )


def _storage_ranges_overlap(input, out):
    if not input.numel() or not out.numel():
        return False
    first, second = sorted((input, out), key=lambda tensor: tensor.storage_offset())
    upper = first.storage_offset() + sum(
        (size - 1) * stride for size, stride in zip(first.shape, first.stride())
    )
    return upper >= second.storage_offset()


def _pad_volume(input, padding, out):
    if input.ndim not in (4, 5) or any(size == 0 for size in input.shape[-4:]):
        raise RuntimeError(
            "reflection_pad3d expects a 4D or 5D input with nonempty channel "
            "and spatial dimensions"
        )
    if len(padding) != 6:
        raise ValueError("reflection_pad3d expects six padding values")
    left, right, top, bottom, front, back = map(operator.index, padding)
    depth, height, width = input.shape[-3:]
    if (
        max(left, right) >= width
        or max(top, bottom) >= height
        or max(front, back) >= depth
    ):
        raise RuntimeError(
            "Padding size must be less than the corresponding input dimension"
        )
    spatial = (depth + front + back, height + top + bottom, width + left + right)
    if min(spatial) < 0 or not any(spatial):
        raise RuntimeError(f"Invalid reflection_pad3d output spatial shape: {spatial}")

    shape = (*input.shape[:-3], *spatial)
    if out is None:
        if (
            input.ndim == 5
            and not input.is_contiguous()
            and input.is_contiguous(memory_format=torch.channels_last_3d)
        ):
            n, c, od, oh, ow = shape
            strides = (od * oh * ow * c, 1, oh * ow * c, ow * c, c)
            out = torch.empty_strided(
                shape, strides, dtype=input.dtype, device=input.device
            )
        else:
            out = torch.empty(shape, dtype=input.dtype, device=input.device)
    else:
        if out.device != input.device or out.dtype != input.dtype:
            raise RuntimeError("out must have the same device and dtype as input")
        needs_resize = tuple(out.shape) != shape
        if torch._C._overlaps(input, out):
            if needs_resize:
                raise RuntimeError(
                    "Cannot resize out when it shares storage with input"
                )
            if _storage_ranges_overlap(input, out):
                if (
                    not any(padding)
                    and input.data_ptr() == out.data_ptr()
                    and input.stride() == out.stride()
                    and input.is_neg() == out.is_neg()
                    and input.is_conj() == out.is_conj()
                ):
                    return out
                raise RuntimeError("Input and output memory ranges must not overlap")
        if needs_resize:
            out.resize_(shape)
        if any(size > 1 and stride == 0 for size, stride in zip(shape, out.stride())):
            raise RuntimeError(
                "Multiple elements of out refer to the same memory location"
            )

    if out.numel():
        _launch(input, out, front, top, left)
    return out


def reflection_pad3d(input, padding, *, out=None):
    logger.debug("GEMS_ASCEND REFLECTION_PAD3D")
    return _pad_volume(input, padding, out)


def reflection_pad3d_out(input, padding, out):
    logger.debug("GEMS_ASCEND REFLECTION_PAD3D_OUT")
    return _pad_volume(input, padding, out)
