# Copyright 2026 FlagOS Contributors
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

from flag_gems.ops.max_pool3d_with_indices_backward import pool3d_output_size
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ._pool3d_col2img import col2img_layout, col2img_pool_grad

try:
    from triton.experimental.tle.language import dsa
except (ImportError, RuntimeError):
    dsa = None

logger = logging.getLogger(__name__)

_MAX_GRID = 65535


@triton.jit
def _output_offset(
    linear,
    plane,
    spatial,
    CHANNELS,
    OUT_H,
    OUT_W,
    STRIDES,
    CONTIGUOUS: tl.constexpr,
):
    if CONTIGUOUS:
        return linear
    batch = plane // CHANNELS
    channel = plane % CHANNELS
    depth = spatial // (OUT_H * OUT_W)
    height = spatial // OUT_W % OUT_H
    width = spatial % OUT_W
    return (
        batch * STRIDES[0]
        + channel * STRIDES[1]
        + depth * STRIDES[2]
        + height * STRIDES[3]
        + width * STRIDES[4]
    )


@libentry()
@triton.jit(
    do_not_specialize=[
        "N_OUTPUTS",
        "CHANNELS",
        "IN_VOLUME",
        "OUT_VOLUME",
        "OUT_H",
        "OUT_W",
        "grad_n",
        "grad_c",
        "grad_d",
        "grad_h",
        "grad_w",
        "index_n",
        "index_c",
        "index_d",
        "index_h",
        "index_w",
    ]
)
def _scatter_grad(
    grad_output,
    indices,
    acc,
    N_OUTPUTS,
    CHANNELS,
    IN_VOLUME,
    OUT_VOLUME,
    OUT_H,
    OUT_W,
    grad_n,
    grad_c,
    grad_d,
    grad_h,
    grad_w,
    index_n,
    index_c,
    index_d,
    index_h,
    index_w,
    GRAD_CONTIGUOUS: tl.constexpr,
    INDEX_CONTIGUOUS: tl.constexpr,
    CHANNELS_LAST: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID_LIMIT: tl.constexpr,
    COALESCE: tl.constexpr,
):
    GRAD_STRIDES = (grad_n, grad_c, grad_d, grad_h, grad_w)
    INDEX_STRIDES = (index_n, index_c, index_d, index_h, index_w)
    offset_type: tl.constexpr = tl.int64 if WIDE else tl.int32
    plane_tiles = (OUT_VOLUME + BLOCK - 1) // BLOCK
    if COALESCE:
        num_tiles = (N_OUTPUTS // OUT_VOLUME) * plane_tiles
    else:
        num_tiles = (N_OUTPUTS + BLOCK - 1) // BLOCK
    pid = tl.program_id(0)
    end = num_tiles if num_tiles > GRID_LIMIT else pid + 1
    step = tl.num_programs(0) if num_tiles > GRID_LIMIT else 1
    for tile in range(pid, end, step):
        tile = tile.to(offset_type)
        lanes = tl.arange(0, BLOCK)
        if COALESCE:
            plane = tile // plane_tiles
            spatial = tile % plane_tiles * BLOCK + lanes
            linear = plane * OUT_VOLUME + spatial
            valid = spatial < OUT_VOLUME
        else:
            linear = tile.to(offset_type) * BLOCK + lanes
            plane = linear // OUT_VOLUME
            spatial = linear % OUT_VOLUME
            valid = linear < N_OUTPUTS
        grad_offset = _output_offset(
            linear,
            plane,
            spatial,
            CHANNELS,
            OUT_H,
            OUT_W,
            GRAD_STRIDES,
            GRAD_CONTIGUOUS,
        )
        index_offset = _output_offset(
            linear,
            plane,
            spatial,
            CHANNELS,
            OUT_H,
            OUT_W,
            INDEX_STRIDES,
            INDEX_CONTIGUOUS,
        )
        index = tl.load(indices + index_offset, valid, other=-1)
        value = tl.load(grad_output + grad_offset, valid, other=0).to(tl.float32)
        valid = valid & (index >= 0) & (index < IN_VOLUME)
        index = index.to(offset_type)
        if CHANNELS_LAST:
            batch = plane // CHANNELS
            channel = plane % CHANNELS
            dest = (batch * IN_VOLUME + index) * CHANNELS + channel
        else:
            dest = plane * IN_VOLUME + index
        if COALESCE:
            # One pairwise sum is more accurate than hundreds of ordered atomics
            # when every live lane contributes to the same voxel.
            first = tl.min(tl.where(valid, index, IN_VOLUME), axis=0)
            last = tl.max(tl.where(valid, index, -1), axis=0)
            if first == last:
                total = tl.sum(tl.where(valid, value, 0.0), axis=0)
                tl.atomic_add(acc + plane * IN_VOLUME + first, total, sem="relaxed")
            else:
                tl.atomic_add(acc + dest, value, mask=valid, sem="relaxed")
        else:
            tl.atomic_add(acc + dest, value, mask=valid, sem="relaxed")


@libentry()
@triton.jit(do_not_specialize=["N"])
def _convert_grad(
    acc,
    grad_input,
    N,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID_LIMIT: tl.constexpr,
):
    offset_type: tl.constexpr = tl.int64 if WIDE else tl.int32
    num_tiles = (N + BLOCK - 1) // BLOCK
    pid = tl.program_id(0)
    end = num_tiles if num_tiles > GRID_LIMIT else pid + 1
    step = tl.num_programs(0) if num_tiles > GRID_LIMIT else 1
    for tile in range(pid, end, step):
        offset = tile.to(offset_type) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(acc + offset, offset < N, other=0)
        tl.store(grad_input + offset, value, offset < N)


@libentry()
@triton.jit(do_not_specialize=["PLANES", "IN_VOLUME", "OUT_VOLUME"])
def _small_pool_grad(
    grad_output,
    indices,
    grad_input,
    PLANES,
    IN_VOLUME,
    OUT_VOLUME,
    PLANE_BLOCK: tl.constexpr,
    IN_BLOCK: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
):
    plane = tl.program_id(0) * PLANE_BLOCK + tl.arange(0, PLANE_BLOCK)
    source = tl.arange(0, OUT_BLOCK)
    target = tl.arange(0, IN_BLOCK)
    offsets = plane[:, None] * OUT_VOLUME + source[None, :]
    mask = (plane[:, None] < PLANES) & (source[None, :] < OUT_VOLUME)
    index = tl.load(indices + offsets, mask, other=-1)
    value = tl.load(grad_output + offsets, mask, other=0).to(tl.float32)
    acc = tl.sum(
        tl.where(index[:, :, None] == target[None, None, :], value[:, :, None], 0.0),
        axis=1,
    )
    dest = plane[:, None] * IN_VOLUME + target[None, :]
    tl.store(
        grad_input + dest,
        acc,
        (plane[:, None] < PLANES) & (target[None, :] < IN_VOLUME),
    )


@libentry()
@triton.jit(do_not_specialize=["PLANES", "IN_VOLUME", "OUT_VOLUME", "GROUPS"])
def _chunked_small_grad(
    grad_output,
    indices,
    grad_input,
    PLANES,
    IN_VOLUME,
    OUT_VOLUME,
    PLANE_BLOCK: tl.constexpr,
    GROUPS,
    TARGET_BLOCK: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
):
    first = tl.program_id(0) * GROUPS
    source = tl.arange(0, OUT_BLOCK)
    lane = tl.arange(0, TARGET_BLOCK)
    for tile in range(first, first + GROUPS):
        plane = tile * PLANE_BLOCK + tl.arange(0, PLANE_BLOCK)
        live = plane[:, None] < PLANES
        offsets = plane[:, None] * OUT_VOLUME + source[None, :]
        mask = live & (source[None, :] < OUT_VOLUME)
        index = tl.load(indices + offsets, mask, other=-1)
        # Small spatial indices and the sentinel are exactly representable in fp16.
        index = tl.where((index >= 0) & (index < IN_VOLUME), index, -1).to(tl.float16)
        value = tl.load(grad_output + offsets, mask, other=0).to(tl.float32)
        for start in range(0, IN_VOLUME, TARGET_BLOCK):
            target = lane + start
            accumulator = tl.sum(
                tl.where(
                    index[:, :, None] == target[None, None, :].to(tl.float16),
                    value[:, :, None],
                    0.0,
                ),
                axis=1,
            )
            dest = plane[:, None] * IN_VOLUME + target[None, :]
            tl.store(
                grad_input + dest, accumulator, live & (target[None, :] < IN_VOLUME)
            )


@libentry()
@triton.jit(do_not_specialize=["IN_VOLUME", "OUT_VOLUME"])
def _plane_local_grad(
    grad_output,
    indices,
    grad_input,
    IN_VOLUME,
    OUT_VOLUME,
    IN_BLOCK: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
):
    plane = tl.program_id(0)
    positions = tl.arange(0, OUT_BLOCK)
    offset = plane * OUT_VOLUME + positions
    index = tl.load(indices + offset, positions < OUT_VOLUME, other=-1)
    valid = (index >= 0) & (index < IN_VOLUME)
    # Reserve one extra local slot for out-of-range indices.
    index = tl.where(valid, index, IN_VOLUME).to(tl.int32)
    value = tl.load(grad_output + offset, positions < OUT_VOLUME, other=0).to(
        tl.float32
    )
    value = tl.where(valid, value, 0.0)
    accum = dsa.to_buffer(tl.zeros((IN_BLOCK,), tl.float32), dsa.ascend.UB)
    for source in tl.range(OUT_VOLUME, loop_unroll_factor=4):
        target = dsa.extract_element(index, [source])
        delta = dsa.extract_element(value, [source])
        slot = dsa.subview(accum, [target], [1], [1])
        current = dsa.to_tensor(slot, writable=False)
        dsa.to_buffer(current + delta, bind_buffer=slot)
    target = tl.arange(0, IN_BLOCK)
    output = dsa.to_tensor(accum, writable=False)
    tl.store(grad_input + plane * IN_VOLUME + target, output, target < IN_VOLUME)


def _pool_parameter(value, name, default=None):
    if value is None or isinstance(value, (tuple, list)) and len(value) == 0:
        if default is not None:
            return default
    if isinstance(value, int):
        return (value,) * 3
    if isinstance(value, (tuple, list)):
        if len(value) == 1:
            return (value[0],) * 3
        if len(value) == 3:
            return tuple(value)
    raise ValueError(f"Invalid max_pool3d {name}: {value}")


def _strides_5d(tensor):
    strides = tensor.stride()
    return (0, *strides) if tensor.ndim == 4 else strides


def _max_offset(tensor):
    return sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )


def _new_grad_input(inp, dtype, channels_last, zero=False):
    # torch_npu cannot allocate channels_last_3d via a memory_format argument.
    # Create the physical NDHWC allocation and return an NCDHW metadata view.
    allocate = torch.zeros if zero else torch.empty
    if channels_last:
        n, c, d, h, w = inp.shape
        return allocate((n, d, h, w, c), dtype=dtype, device=inp.device).permute(
            0, 4, 1, 2, 3
        )
    return allocate(inp.shape, dtype=dtype, device=inp.device)


def max_pool3d_with_indices_backward(
    grad_output, self, kernel_size, stride, padding, dilation, ceil_mode, indices
):
    logger.debug("GEMS_ASCEND MAX_POOL3D_WITH_INDICES_BACKWARD")
    kernel = _pool_parameter(kernel_size, "kernel_size")
    stride = _pool_parameter(stride, "stride", kernel)
    padding = _pool_parameter(padding, "padding", (0, 0, 0))
    dilation = _pool_parameter(dilation, "dilation", (1, 1, 1))
    if min(*kernel, *stride, *dilation) <= 0:
        raise ValueError(
            "max_pool3d kernel_size, stride, and dilation must be positive"
        )
    if any(pad < 0 or pad > size // 2 for pad, size in zip(padding, kernel)):
        raise ValueError(
            "max_pool3d padding must be between zero and half the kernel size"
        )
    if self.ndim not in (4, 5) or min(self.shape[-4:]) <= 0:
        raise ValueError("max_pool3d expects a non-empty 4D or batched 5D input")

    in_spatial = self.shape[-3:]
    out_spatial = tuple(
        pool3d_output_size(*dim, ceil_mode)
        for dim in zip(in_spatial, kernel, stride, padding, dilation)
    )
    expected_shape = (*self.shape[:-3], *out_spatial)
    if (
        min(out_spatial) <= 0
        or grad_output.shape != expected_shape
        or indices.shape != expected_shape
    ):
        raise ValueError(
            "max_pool3d grad_output and indices must match the pooling output shape"
        )
    if grad_output.device != self.device or indices.device != self.device:
        raise ValueError("max_pool3d inputs must be on the same device")
    if grad_output.dtype != self.dtype or indices.dtype not in (
        torch.int64,
        torch.int32,
    ):
        raise ValueError(
            "max_pool3d expects matching input and gradient dtypes and integer indices"
        )

    channels_last = self.ndim == 5 and self.is_contiguous(
        memory_format=torch.channels_last_3d
    )
    if self.numel() == 0:
        return _new_grad_input(self, self.dtype, channels_last)

    in_volume = math.prod(in_spatial)
    out_volume = math.prod(out_spatial)
    planes = self.numel() // in_volume
    with torch_device_fn.device(self.device):
        plane_block = 4
        if (
            not channels_last
            and grad_output.is_contiguous()
            and indices.is_contiguous()
            and self.numel() < 2**31
            and in_volume <= 128
            and out_volume <= 16
            and triton.cdiv(planes, plane_block) <= _MAX_GRID
        ):
            grad_input = _new_grad_input(self, self.dtype, channels_last)
            if planes >= 4096 and in_volume > 64 and out_volume > 8:
                chunk_plane_block = 16
                groups = 2
                grid = (triton.cdiv(planes, chunk_plane_block * groups),)
                _chunked_small_grad[grid](
                    grad_output,
                    indices,
                    grad_input,
                    planes,
                    in_volume,
                    out_volume,
                    chunk_plane_block,
                    groups,
                    64,
                    triton.next_power_of_2(out_volume),
                )
                return grad_input
            _small_pool_grad[(triton.cdiv(planes, plane_block),)](
                grad_output,
                indices,
                grad_input,
                planes,
                in_volume,
                out_volume,
                plane_block,
                triton.next_power_of_2(in_volume),
                triton.next_power_of_2(out_volume),
            )
            return grad_input
        layout = None
        depth_stride_one = False
        if dilation == (1, 1, 1) and not ceil_mode:
            geometry = (kernel, stride, padding)
            spatial_stride_two = geometry == ((3, 3, 3), (2, 2, 2), (1, 1, 1))
            depth_stride_one = geometry == ((2, 3, 3), (1, 2, 2), (0, 1, 1))
            if spatial_stride_two or depth_stride_one:
                layout = col2img_layout(
                    planes, in_spatial, out_spatial, depth_stride_one=depth_stride_one
                )
        plane_local = (
            512 <= planes <= _MAX_GRID
            and 512 <= in_volume < 8192
            and out_volume <= 1024
            and 8 * out_volume <= in_volume <= 10 * out_volume
        )
        if (
            (layout is not None or plane_local)
            and dsa is not None
            and hasattr(dsa, "subview")
            and not channels_last
            and grad_output.is_contiguous()
            and indices.is_contiguous()
            and self.numel() < 2**31
            and torch_device_fn.get_device_name(self.device).startswith("Ascend910B")
        ):
            grad_input = _new_grad_input(self, self.dtype, channels_last)
            if layout is not None:
                return col2img_pool_grad(
                    grad_output,
                    indices,
                    grad_input,
                    layout,
                    depth_stride_one=depth_stride_one,
                )
            _plane_local_grad[(planes,)](
                grad_output,
                indices,
                grad_input,
                in_volume,
                out_volume,
                triton.next_power_of_2(in_volume + 1),
                triton.next_power_of_2(out_volume),
            )
            return grad_input

        acc = _new_grad_input(self, torch.float32, channels_last, zero=True)
        count = grad_output.numel()
        wide_offsets = (
            max(self.numel(), count, _max_offset(grad_output), _max_offset(indices))
            >= 2**31
        )
        coalesce_block = 256
        # Long planes can have thousands of contributions to one voxel.
        # Tile within each plane so uniform-index runs can be reduced before
        # issuing atomics. Leave shorter planes to the wider scatter.
        coalesce = (
            self.dtype == torch.float32
            and not channels_last
            and not wide_offsets
            and grad_output.is_contiguous()
            and indices.is_contiguous()
            and out_volume >= 16 * coalesce_block
        )
        scatter_block = coalesce_block if coalesce else 1024
        tiles = (
            planes * triton.cdiv(out_volume, scatter_block)
            if coalesce
            else triton.cdiv(count, scatter_block)
        )
        _scatter_grad[(min(tiles, _MAX_GRID),)](
            grad_output,
            indices,
            acc,
            count,
            self.shape[-4],
            in_volume,
            out_volume,
            out_spatial[-2],
            out_spatial[-1],
            *_strides_5d(grad_output),
            *_strides_5d(indices),
            grad_output.is_contiguous(),
            indices.is_contiguous(),
            channels_last,
            wide_offsets,
            scatter_block,
            _MAX_GRID,
            coalesce,
        )
        if self.dtype == torch.float32:
            return acc

        grad_input = _new_grad_input(self, self.dtype, channels_last)
        convert_block = 4096
        _convert_grad[(min(triton.cdiv(self.numel(), convert_block), _MAX_GRID),)](
            acc, grad_input, self.numel(), wide_offsets, convert_block, _MAX_GRID
        )
        return grad_input
