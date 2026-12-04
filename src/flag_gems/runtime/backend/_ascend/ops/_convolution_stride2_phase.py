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

"""Phase-packed contraction for short, dense three-by-three convolutions."""

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry


@libentry()
@triton.jit
def _pack_stride2_phases(
    X,
    Phases,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    PITCH: tl.constexpr,
    HP: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    COMPACT: tl.constexpr,
):
    batch_parity = tl.program_id(2)
    batch, parity = batch_parity // 2, batch_parity % 2
    channels = tl.program_id(1) * BC + tl.arange(0, BC)
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    columns = tl.arange(0, 2 * PITCH)
    source = X + ((batch * C + channels[:, None, None]) * H + parity) * W
    source += (rows[None, :, None] - 2) * (2 * W)
    valid_rows = (rows >= 2) & (rows < H // 2 + 2)
    tile = tl.load(
        source + columns[None, None, :],
        valid_rows[None, :, None] & (columns[None, None, :] < W),
        other=0,
    )
    even, odd = tl.split(tile.reshape((BC, BR, PITCH, 2)))
    even_phase = tl.where(parity == 0, 3, 0)
    odd_phase = tl.where(parity == 0, 2, 1)
    phase_count: tl.constexpr = 6 if COMPACT else 4
    dst = Phases + (batch * phase_count * C + channels[:, None, None]) * HP * PITCH
    dst += rows[None, :, None] * PITCH + tl.arange(0, PITCH)[None, None, :]
    mask = rows[None, :, None] < HP
    tl.store(dst + even_phase * C * HP * PITCH, even, mask)
    tl.store(dst + odd_phase * C * HP * PITCH, odd, mask)
    if COMPACT:
        # Pre-shift the two odd-column inputs so every output row can keep
        # its natural pitch. A one-column shift starts with an explicit zero.
        shifted_tile = tl.load(
            source + columns[None, None, :] - 2,
            valid_rows[None, :, None] & (columns[None, None, :] >= 2),
            other=0,
        )
        _, shifted = tl.split(shifted_tile.reshape((BC, BR, PITCH, 2)))
        shifted_phase = tl.where(parity == 0, 5, 4)
        tl.store(dst + shifted_phase * C * HP * PITCH, shifted, mask)


@libentry()
@triton.jit
def _pack_stride2_phase_filters(
    W,
    Packed,
    C: tl.constexpr,
    O: tl.constexpr,
    BO: tl.constexpr,
    BCT: tl.constexpr,
):
    ct = tl.program_id(0) * BCT + tl.arange(0, BCT)
    oc = tl.arange(0, BO)
    channel = ct // 9
    tap = ct % 9
    value = tl.load(
        W + oc[:, None] * C * 9 + ct[None, :],
        (oc[:, None] < O) & (ct[None, :] < C * 9),
        other=0,
    )
    # Map the original row-major tap order to the four contraction groups.
    mapping: tl.constexpr = (0, 1, 2, 4, 8, 7, 3, 5, 6)
    group_tap = tl.full((BCT,), 0, tl.int32)
    for i in tl.static_range(9):
        group_tap = tl.where(tap == i, mapping[i], group_tap)
    dst = Packed + (group_tap[:, None] * C + channel[:, None]) * BO + oc[None, :]
    tl.store(dst, tl.trans(value), ct[:, None] < C * 9)


@libentry()
@triton.jit
def _stride2_phase_dot(
    Phases,
    Weight,
    Y,
    C: tl.constexpr,
    O: tl.constexpr,
    BO: tl.constexpr,
    PITCH: tl.constexpr,
    PLANE: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BM: tl.constexpr,
    COMPACT: tl.constexpr,
):
    batch = tl.program_id(1)
    pos = tl.program_id(0) * BM
    phase_count: tl.constexpr = 6 if COMPACT else 4
    phase_input = Phases + batch * phase_count * C * PLANE
    # Group taps by their displacement in the downsampled input. The input
    # phase order keeps both two-phase groups contiguous along the contraction.
    phase_starts: tl.constexpr = (4, 0, 4, 0) if COMPACT else (1, 0, 1, 0)
    group_sizes: tl.constexpr = (1, 2, 2, 4)
    filter_starts: tl.constexpr = (0, 1, 3, 5)
    spatial_starts: tl.constexpr = (
        (PITCH, PITCH, 2 * PITCH, 2 * PITCH)
        if COMPACT
        else (PITCH - 1, PITCH, 2 * PITCH - 1, 2 * PITCH)
    )
    acc = tl.full((BO, BM), 0, tl.float32)
    for group in tl.static_range(4):
        x = tl.make_block_ptr(
            phase_input,
            (phase_count * C, PLANE),
            (PLANE, 1),
            (phase_starts[group] * C, pos + spatial_starts[group]),
            (group_sizes[group] * C, BM),
            (1, 0),
        )
        w = tl.make_block_ptr(
            Weight,
            (BO, 9 * C),
            (1, BO),
            (0, filter_starts[group] * C),
            (BO, group_sizes[group] * C),
            (0, 1),
        )
        acc = tl.dot(tl.load(w), tl.load(x), acc, input_precision="ieee")
    if COMPACT:
        oc = tl.arange(0, BO)[:, None]
        cols = pos + tl.arange(0, BM)[None, :]
        size: tl.constexpr = OH * OW
        tl.store(Y + (batch * O + oc) * size + cols, acc, (oc < O) & (cols < size))
    else:
        rows_per_tile: tl.constexpr = BM // PITCH
        dst = tl.make_block_ptr(
            Y + batch * O * OH * OW,
            (O, OH, OW),
            (OH * OW, OW, 1),
            (0, pos // PITCH, 0),
            (BO, rows_per_tile, PITCH),
            (2, 1, 0),
        )
        padded = acc.reshape((BO, rows_per_tile, PITCH)).to(Y.dtype.element_ty)
        tl.store(dst, padded, boundary_check=(0, 1, 2))


def _conv2d_stride2_phase(input, weight):
    """Evaluate a contiguous, unbiased 3x3 stride-two convolution with unit padding."""
    n, ci, ih, iw = input.shape
    co = weight.shape[0]
    oh = triton.cdiv(ih, 2)
    ow = triton.cdiv(iw, 2)
    compact = ow == 16
    pitch = ow if compact else triton.next_power_of_2(ow + 1)
    block_m = 64 if compact and oh == 12 else 128
    block_rows = 4
    block_channels = 32
    block_filter = 16
    block_oc = triton.next_power_of_2(co)

    # The pack kernel writes the halo and the full footprint of the final
    # Cube tile, including the maximum two-row displacement.
    positions = oh * pitch
    spatial_tiles = triton.cdiv(positions, block_m)
    plane_rows = spatial_tiles * block_m // pitch + 2
    plane = plane_rows * pitch
    phase_count = 6 if compact else 4
    phases = torch.empty(
        (n, phase_count * ci, plane), dtype=input.dtype, device=input.device
    )
    filters = torch.empty((9 * ci, block_oc), dtype=input.dtype, device=input.device)
    output = torch.empty((n, co, oh, ow), dtype=input.dtype, device=input.device)

    pack_tiles = triton.cdiv(plane_rows, block_rows)
    _pack_stride2_phases[(pack_tiles, ci // block_channels, 2 * n)](
        input,
        phases,
        ci,
        ih,
        iw,
        pitch,
        plane_rows,
        block_rows,
        block_channels,
        compact,
        num_warps=4,
    )
    _pack_stride2_phase_filters[(triton.cdiv(9 * ci, block_filter),)](
        weight,
        filters,
        ci,
        co,
        block_oc,
        block_filter,
        num_warps=4,
    )
    _stride2_phase_dot[(spatial_tiles, n)](
        phases,
        filters,
        output,
        ci,
        co,
        block_oc,
        pitch,
        plane,
        oh,
        ow,
        block_m,
        compact,
        num_warps=4,
    )
    return output
