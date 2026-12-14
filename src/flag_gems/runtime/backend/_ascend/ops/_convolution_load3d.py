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

"""Packed, runtime-tiled Load3D for dense Ascend910B4-1 convolution."""

import functools
import hashlib
import subprocess
import tempfile
import threading
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.compiler.compiler import make_backend
from triton.language.extra.cann import extension as al

from flag_gems.utils import libentry
from flag_gems.utils.code_cache import code_cache_dir

_FILTER_TILE = 32
_L1_BYTES = 512 * 1024
_HALF_L0A_BYTES = 32 * 1024
_LAUNCHERS = {}
_LAUNCH_LOCK = threading.Lock()


def _register(suffix):
    name = f"{__name__.replace('.', '_')}_{suffix}"
    return al.register_custom_op(
        type(
            name,
            (),
            {
                "name": name,
                "symbol": f"convolution_load3d_{suffix}",
                "core": al.CORE.CUBE,
                "pipe": al.PIPE.PIPE_ALL,
                "mode": al.MODE.SIMD,
            },
        )
    )


_OPERATORS = {
    torch.float16: _register("f16"),
    torch.bfloat16: _register("bf16"),
    torch.float32: _register("f32"),
}


@libentry()
@triton.jit(
    do_not_specialize=["batches", "channels", "filters", "plane", "taps", "step"]
)
def _pack(
    X,
    W,
    PackedX,
    PackedW,
    batches,
    channels,
    filters,
    plane,
    taps,
    step,
    PADDED_TAPS: tl.constexpr,
    C0: tl.constexpr,
    FILTER_TILE: tl.constexpr,
    BLOCK: tl.constexpr,
    SPAN: tl.constexpr,
    GATHER_ROWS: tl.constexpr,
):
    positions = tl.cdiv(plane, BLOCK)
    channel_groups = tl.cdiv(channels, C0)
    input_tiles = batches.to(tl.int64) * channel_groups * positions
    weight_tiles = (
        channel_groups * tl.cdiv(filters, FILTER_TILE) * (FILTER_TILE // GATHER_ROWS)
    )
    for program in range(
        tl.program_id(0).to(tl.int64), input_tiles + weight_tiles, tl.num_programs(0)
    ):
        if program < input_tiles:
            group = program // positions
            batch = group // channel_groups
            first_channel = (group % channel_groups).to(tl.int32) * C0
            count = tl.minimum(C0, channels - first_channel)
            pos = (program % positions).to(tl.int32) * BLOCK
            src = tl.make_block_ptr(
                X + (batch * channels + first_channel) * plane * step,
                (count, (plane - 1) * step + 1),
                (plane * step, 1),
                (0, pos * step),
                (C0, SPAN),
                (1, 0),
            )
            input_dst = tl.make_block_ptr(
                PackedX + group * C0 * plane,
                (plane, C0),
                (C0, 1),
                (pos, 0),
                (BLOCK, C0),
                (1, 0),
            )
            input_values = tl.load(src, boundary_check=(0, 1), padding_option="zero")
            if SPAN > BLOCK:
                pick = tl.broadcast_to(
                    (tl.arange(0, BLOCK) * step)[None, :], (C0, BLOCK)
                )
                input_values = tl.gather(input_values, pick, axis=1)
            tl.store(input_dst, tl.trans(input_values), boundary_check=(0,))
        else:
            index = (program - input_tiles).to(tl.int32)
            # Padding the output dimension to a Cube tile also reserves whole
            # groups of GATHER_ROWS for the last physical filter block.
            channel_group = index % channel_groups
            weight_channels = tl.minimum(C0, channels - channel_group * C0)
            filter_group = index // channel_groups
            first_filter = filter_group * GATHER_ROWS
            lane = tl.arange(0, PADDED_TAPS * C0)
            weight_ptr = tl.make_block_ptr(
                W + channel_group * C0 * taps,
                (filters, weight_channels * taps),
                (channels * taps, 1),
                (first_filter, 0),
                (GATHER_ROWS, PADDED_TAPS * C0),
                (1, 0),
            )
            values = tl.load(weight_ptr, boundary_check=(0, 1), padding_option="zero")
            indices = tl.broadcast_to(
                (lane % C0 * taps + tl.minimum(lane // C0, taps - 1))[None, :],
                (GATHER_ROWS, PADDED_TAPS * C0),
            )
            packed = tl.gather(values, indices, axis=1).reshape(
                (GATHER_ROWS, PADDED_TAPS, C0)
            )
            block = first_filter // FILTER_TILE * channel_groups + channel_group
            weight_dst = tl.make_block_ptr(
                PackedW + block.to(tl.int64) * taps * FILTER_TILE * C0,
                (taps, FILTER_TILE * C0),
                (FILTER_TILE * C0, 1),
                (0, first_filter % FILTER_TILE * C0),
                (PADDED_TAPS, GATHER_ROWS * C0),
                (1, 0),
            )
            rows = packed.permute((1, 0, 2)).reshape((PADDED_TAPS, GATHER_ROWS * C0))
            tl.store(weight_dst, rows, boundary_check=(0,))


@triton.jit(
    do_not_specialize="tiles height width out_h out_w channels filters size stride padding rows bias_stride".split()
)
def _convolve(
    X,
    W,
    Tiled,
    Output,
    Bias,
    bias_stride,
    tiles,
    height,
    width,
    out_h,
    out_w,
    channels,
    filters,
    size,
    stride,
    padding,
    rows,
    FILTER_TILE: tl.constexpr,
    POINTS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    OP: tl.constexpr,
    BITCODE_ID: tl.constexpr,
):
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    with al.scope(core_mode="cube"):
        al.custom(
            OP,
            X,
            W,
            Tiled,
            program,
            programs,
            tiles.to(tl.int64),
            height,
            width,
            out_h,
            out_w,
            channels,
            filters,
            size,
            stride,
            padding,
            rows,
            POINTS,
            bias_stride,
        )
    with al.scope(core_mode="vector"):
        row_blocks = tl.cdiv(out_h, rows)
        filter_groups = tl.cdiv(filters, FILTER_TILE)
        for tile in range(program.to(tl.int64), tiles.to(tl.int64), programs):
            al.sync_block_wait("cube", "vector", 5)
            first_row = (tile % row_blocks).to(tl.int32) * rows
            first_filter = (tile // row_blocks % filter_groups).to(
                tl.int32
            ) * FILTER_TILE
            batch = tile // row_blocks // filter_groups
            positions = tl.minimum(rows, out_h - first_row) * out_w
            count = tl.minimum(FILTER_TILE, filters - first_filter)
            src = tl.make_block_ptr(
                Tiled + tile * POINTS * FILTER_TILE,
                (positions, FILTER_TILE),
                (FILTER_TILE, 1),
                (0, 0),
                (POINTS, FILTER_TILE),
                (1, 0),
            )
            plane = out_h * out_w
            dest = Output + (batch * filters + first_filter) * plane + first_row * out_w
            dst = tl.make_block_ptr(
                dest,
                (count, positions),
                (plane, 1),
                (0, 0),
                (FILTER_TILE, POINTS),
                (1, 0),
            )
            result = tl.load(src, boundary_check=(0,), padding_option="zero")
            values = tl.trans(result)
            if HAS_BIAS:
                oc = first_filter + tl.arange(0, FILTER_TILE)
                extra = tl.load(Bias + oc.to(tl.int64) * bias_stride, oc < filters, 0)
                values = (values + extra[:, None].to(tl.float32)).to(
                    Output.dtype.element_ty
                )
            tl.store(dst, values, boundary_check=(0, 1))


@functools.lru_cache(maxsize=1)
def _bitcode():
    """Build the packaged Cube entry with the active CANN compiler."""
    source = Path(__file__).with_suffix(".cpp")
    flags = [
        "-O2",
        "-x",
        "cce",
        "-emit-llvm",
        "-c",
        "--cce-auto-sync=off",
        "--cce-aicore-only",
        "--cce-generic-addrspace=off",
        "-mllvm",
        "-disable-llvm-optzns",
        "--cce-aicore-arch=dav-c220-cube",
        "-std=c++17",
    ]
    version = subprocess.check_output(["bisheng", "--version"])
    key = hashlib.sha256(
        source.read_bytes() + version + repr(flags).encode()
    ).hexdigest()
    path = code_cache_dir().resolve() / f"convolution-{key}.aic.bc"
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            artifact = Path(tmp) / path.name
            subprocess.run(
                ["bisheng", *flags, source.name, "-o", artifact],
                cwd=source.parent,
                check=True,
            )
            artifact.replace(path)
    return path, key


def _compiled(path, op, args, programs):
    key = (args[0].device, *args[-4:])
    with _LAUNCH_LOCK:
        if key in _LAUNCHERS:
            return _LAUNCHERS[key]
        op.bitcode = str(path)
        kernel = _convolve.warmup(
            *args,
            grid=(programs,),
            num_warps=4,
            enable_auto_blockify=False,
            mix_mode="mix",
        )
        if (
            kernel.metadata.bs_task_type != 32
            or kernel.module is not None
            or kernel.function is not None
        ):
            raise RuntimeError("Load3D requires a mixed Cube/Vector binary")
        # The compiler emits a mixed binary but its launcher defaults to Vector.
        kernel.metadata = kernel.metadata._replace(mix_mode="mix")
        kernel.packed_metadata = make_backend(kernel.metadata.target).pack_metadata(
            kernel.metadata
        )
        _LAUNCHERS[key] = kernel
        return kernel


def convolution_load3d(input, weight, stride, shape, properties, bias, out):
    """Try the mixed execution path when the L0 and L1 tiles fit."""
    n, channels, h, w = input.shape
    filters, _, size, _ = weight.shape
    _, _, out_h, out_w = shape
    bytes_per_value = input.element_size()
    c0 = 32 // bytes_per_value
    # 16-bit spatial extents, 6-bit stride, and 16 KiB for each gathered value tile.
    step = input.stride(-1)
    if step > c0 or (h * w * step) > 0x7FFF_FFFF:
        return None
    padded_taps = triton.next_power_of_2(size * size)
    # Leave room for the int32 gather indices and transposed buffers in UB.
    gather_rows = 8
    if max(h, w) > 65535 or gather_rows * padded_taps * 32 > 16 * 1024 or stride > 63:
        return None
    filter_groups = triton.cdiv(filters, _FILTER_TILE)
    channel_groups = triton.cdiv(channels, c0)
    packed_channels = channel_groups * c0
    weight_tile = packed_channels * _FILTER_TILE * size * size
    weight_bytes = weight_tile * bytes_per_value
    rows_with_halo = (_L1_BYTES - weight_bytes) // (
        2 * packed_channels * w * bytes_per_value
    )
    # Half of L0A limits the tile to <= 1024 points, below L0C's 2048.
    points = _HALF_L0A_BYTES // (16 * bytes_per_value)
    if bias is not None:
        # Keep at most 64 KiB of FP32 results for the Vector bias epilogue.
        points = min(points, (64 * 1024) // (_FILTER_TILE * 4))
    rows_limit = min((rows_with_halo - size) // stride + 1, points // out_w)
    if rows_limit < 1 or out_h * out_w > 0x7FFF_FFFF:
        return None
    rows = out_h if out_h <= rows_limit else 1 << (rows_limit.bit_length() - 1)
    tile_capacity = max(16, triton.next_power_of_2(rows * out_w))
    output_tiles = n * filter_groups * triton.cdiv(out_h, rows)
    path, identity = _bitcode()
    op = _OPERATORS[input.dtype]
    programs = min(output_tiles, properties.cube_core_num)
    # Packing reads both operands before any direct store, even for aliased out.
    direct = (
        out is not None
        and bias is None
        and out.shape == shape
        and out.device == input.device
        and out.dtype == input.dtype
        and out.is_contiguous()
    )
    output = out if direct else input.new_empty(shape)
    packed_input = input.new_empty((n * packed_channels * h * w,))
    packed_weight = input.new_empty((filter_groups * weight_tile,))
    tiled = input.new_empty(
        (output_tiles * tile_capacity * _FILTER_TILE,),
        dtype=torch.float32 if bias is not None else input.dtype,
    )
    args = (
        packed_input,
        packed_weight,
        tiled,
        output,
        input if bias is None else bias,
        -1 if bias is None else bias.stride(0),
        output_tiles,
        h,
        w,
        out_h,
        out_w,
        packed_channels,
        filters,
        size,
        stride,
        size // 2,
        rows,
        _FILTER_TILE,
        tile_capacity,
        bias is not None,
        op.name,
        identity,
    )
    kernel = _compiled(path, op, args, programs)
    # Small C0 planes use 16 KiB tiles to expose more parallel packing.
    # A strided span needs scratch for gather indices as well as the values.
    span = 512 if h * w * 32 <= 32 * 1024 else (1024 if bytes_per_value == 4 else 2048)
    if step > 1:
        span = 1024
    input_block = span // triton.next_power_of_2(step)
    pack_tiles = n * channel_groups * triton.cdiv(h * w, input_block)
    pack_tiles += channel_groups * filter_groups * (_FILTER_TILE // gather_rows)
    _pack[(min(pack_tiles, properties.vector_core_num),)](
        input,
        weight,
        packed_input,
        packed_weight,
        n,
        channels,
        filters,
        h * w,
        size * size,
        step,
        padded_taps,
        c0,
        _FILTER_TILE,
        input_block,
        span,
        gather_rows,
        num_warps=4,
    )
    kernel[(programs, 1, 1)](*args)
    return output
