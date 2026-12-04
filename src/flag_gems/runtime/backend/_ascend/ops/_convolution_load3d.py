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

"""Optional dense convolution Load3D kernels for Ascend 910B4-1."""

import logging
import stat
import threading
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.compiler.compiler import make_backend
from triton.compiler.errors import CompilationError, MLIRCompilationError
from triton.language.extra.cann import extension as al

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
_launchers = {}
_launcher_lock = threading.Lock()
# N, C, H, W, output channels, kernel width, stride
_LAYOUTS = {
    (16, 32, 24, 24, 24, 3, 1): "small_s1",
    (32, 64, 64, 64, 32, 3, 1): "conv_case1",
    (32, 64, 128, 128, 32, 3, 1): "conv_case2",
    (16, 32, 24, 24, 24, 3, 2): "small_s2",
    (32, 64, 64, 64, 32, 5, 1): "conv_case4",
}


def _register_load3d_op(layout, suffix, symbol):
    name = f"{__name__.replace('.', '_')}_{layout}_{suffix}"
    return al.register_custom_op(
        type(
            name,
            (),
            {
                "name": name,
                "symbol": symbol,
                "core": al.CORE.CUBE,
                "pipe": al.PIPE.PIPE_ALL,
                "mode": al.MODE.SIMD,
            },
        )
    )


_OPERATORS = {}
_MIXED_OPERATORS = {}
for layout in _LAYOUTS.values():
    for dtype, suffix in (
        (torch.float16, "f16"),
        (torch.float32, "f32"),
        (torch.bfloat16, "bf16"),
    ):
        symbol = f"task003_{layout}_{suffix}"
        if layout == "conv_case2" and dtype != torch.bfloat16:
            symbol = f"task003_public_conv_{suffix}"
        _OPERATORS[layout, dtype] = _register_load3d_op(layout, suffix, symbol)
        if layout.startswith("conv_case"):
            _MIXED_OPERATORS[layout, dtype] = _register_load3d_op(
                f"mix_{layout}", suffix, f"task003_mix_{layout}_{suffix}"
            )


@libentry()
@triton.jit
def _pack_input_and_filters(
    X,
    W,
    PackedX,
    PackedW,
    N: tl.constexpr,
    C: tl.constexpr,
    OUT_CHANNELS: tl.constexpr,
    PLANE: tl.constexpr,
    TAPS: tl.constexpr,
    C0: tl.constexpr,
    OC_TILE: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
):
    program = tl.program_id(0)
    positions: tl.constexpr = tl.cdiv(PLANE, BM)
    input_tiles: tl.constexpr = N * (C // (C0 * GROUP)) * positions
    if program < input_tiles:
        plane = program // positions * GROUP
        pos = program % positions * BM
        if GROUP == 1:
            input_src = tl.make_block_ptr(
                X + plane * C0 * PLANE,
                (C0, PLANE),
                (PLANE, 1),
                (0, pos),
                (C0, BM),
                (1, 0),
            )
            input_dst = tl.make_block_ptr(
                PackedX + plane * PLANE * C0,
                (PLANE, C0),
                (C0, 1),
                (pos, 0),
                (BM, C0),
                (1, 0),
            )
            if PLANE % BM:
                values = tl.load(input_src, boundary_check=(1,), padding_option="zero")
                tl.store(input_dst, tl.trans(values), boundary_check=(0,))
            else:
                tl.store(input_dst, tl.trans(tl.load(input_src)))
        else:
            grouped_src = tl.make_block_ptr(
                X + plane * C0 * PLANE,
                (GROUP, C0, PLANE),
                (C0 * PLANE, PLANE, 1),
                (0, 0, pos),
                (GROUP, C0, BM),
                (2, 1, 0),
            )
            grouped_dst = tl.make_block_ptr(
                PackedX + plane * PLANE * C0,
                (GROUP, PLANE, C0),
                (PLANE * C0, C0, 1),
                (0, pos, 0),
                (GROUP, BM, C0),
                (2, 1, 0),
            )
            if PLANE % BM:
                grouped_values = tl.load(
                    grouped_src, boundary_check=(2,), padding_option="zero"
                )
                tl.store(
                    grouped_dst, grouped_values.permute((0, 2, 1)), boundary_check=(1,)
                )
            else:
                tl.store(grouped_dst, tl.load(grouped_src).permute((0, 2, 1)))
    else:
        output_tiles: tl.constexpr = 32 // OC_TILE
        channel_group = (program - input_tiles) // output_tiles
        first_oc = (program - input_tiles) % output_tiles * OC_TILE
        padded_taps: tl.constexpr = 16 if TAPS == 9 else 32
        lane = tl.arange(0, padded_taps * C0)
        oc = first_oc + tl.arange(0, OC_TILE)
        coefficients = tl.load(
            W + (oc[:, None] * C + channel_group * C0) * TAPS + lane[None, :],
            (oc[:, None] < OUT_CHANNELS) & (lane[None, :] < C0 * TAPS),
            0,
        )
        indices = tl.broadcast_to(
            (lane % C0 * TAPS + lane // C0)[None, :], (OC_TILE, padded_taps * C0)
        )
        packed = tl.gather(coefficients, indices, axis=1).reshape(
            (OC_TILE, padded_taps, C0)
        )
        taps = tl.arange(0, padded_taps)
        weight_dst = (
            PackedW
            + ((channel_group * TAPS + taps[:, None, None]) * 32 + oc[None, :, None])
            * C0
        )
        tl.store(
            weight_dst + tl.arange(0, C0)[None, None, :],
            packed.permute((1, 0, 2)),
            taps[:, None, None] < TAPS,
        )


@triton.jit
def _load3d_cube(
    X,
    W,
    Y,
    OP: tl.constexpr,
    PROGRAMS: tl.constexpr,
    BATCHES: tl.constexpr,
    SMALL_IMAGE: tl.constexpr,
    BITCODE_ID: tl.constexpr,
):
    if SMALL_IMAGE:
        al.custom(OP, X, W, Y, tl.program_id(0), PROGRAMS, BATCHES)
    else:
        al.custom(OP, X, W, Y, tl.program_id(0), PROGRAMS, BATCHES, True, True)


@triton.jit
def _load3d_mixed_output(
    X,
    W,
    Tiled,
    Output,
    OP: tl.constexpr,
    PROGRAMS: tl.constexpr,
    BATCHES: tl.constexpr,
    PLANE: tl.constexpr,
    POINTS: tl.constexpr,
    BITCODE_ID: tl.constexpr,
):
    program = tl.program_id(0)
    tiles_per_image: tl.constexpr = PLANE // POINTS
    with al.scope(core_mode="cube"):
        al.custom(OP, X, W, Tiled, program, PROGRAMS, BATCHES)
    with al.scope(core_mode="vector"):
        for tile in range(program, BATCHES * tiles_per_image, PROGRAMS):
            # The Cube helper signals on Fixpipe after writing this tile.
            al.sync_block_wait("cube", "vector", 5)
            pos = tile % tiles_per_image * POINTS
            batch = tile // tiles_per_image
            src = tl.make_block_ptr(
                Tiled + tile * POINTS * 32,
                (POINTS, 32),
                (32, 1),
                (0, 0),
                (POINTS, 32),
                (1, 0),
            )
            dst = tl.make_block_ptr(
                Output + batch * PLANE * 32,
                (32, PLANE),
                (PLANE, 1),
                (0, pos),
                (32, POINTS),
                (1, 0),
            )
            tl.store(dst, tl.trans(tl.load(src)))


@libentry()
@triton.jit
def _unpack_output(
    Tiled,
    Output,
    PLANE: tl.constexpr,
    OUT_CHANNELS: tl.constexpr,
    BM: tl.constexpr,
):
    pos = tl.program_id(0) * BM
    batch = tl.program_id(1)
    src = tl.make_block_ptr(
        Tiled + batch * PLANE * 32,
        (PLANE, 32),
        (32, 1),
        (pos, 0),
        (BM, 32),
        (1, 0),
    )
    dst = tl.make_block_ptr(
        Output + batch * OUT_CHANNELS * PLANE,
        (OUT_CHANNELS, PLANE),
        (PLANE, 1),
        (0, pos),
        (32, BM),
        (1, 0),
    )
    if OUT_CHANNELS == 32 and PLANE % BM == 0:
        tl.store(dst, tl.trans(tl.load(src)))
    else:
        tile = tl.load(src, boundary_check=(0,), padding_option="zero")
        tl.store(dst, tl.trans(tile), boundary_check=(0, 1))


def _cube_launcher(path, op, arguments, programs, kernel_fn, mode, task_type):
    device = arguments[0].device
    key = (device, op.name, arguments[-1])
    with _launcher_lock:
        if key in _launchers:
            return _launchers[key]
        op.bitcode = str(path)
        try:
            kernel = kernel_fn.warmup(
                *arguments,
                grid=(programs,),
                num_warps=4,
                enable_auto_blockify=False,
                mix_mode=mode,
            )
            if (
                kernel.metadata.bs_task_type != task_type
                or kernel.module is not None
                or kernel.function is not None
            ):
                return None
            # This FlagTree version marks a custom-op-only entry as AIV.
            # BiSheng identifies the body as AIC or MIX_AIC by its task type.
            kernel.metadata = kernel.metadata._replace(mix_mode=mode)
            kernel.packed_metadata = make_backend(kernel.metadata.target).pack_metadata(
                kernel.metadata
            )
            launcher = kernel[(programs, 1, 1)]
        except (CompilationError, MLIRCompilationError, OSError, RuntimeError) as error:
            logger.debug("Load3D Cube kernel unavailable: %s", error)
            launcher = None
        _launchers[key] = launcher
        return launcher


def convolution_load3d(input, weight, stride, bitcode_path):
    """Evaluate a validated layout when the device helper is available."""
    n, c, h, w = input.shape
    o, _, kh, kw = weight.shape
    layout = _LAYOUTS.get((n, c, h, w, o, kh, stride))
    if layout is None or kh != kw or torch.npu.current_device() != input.device.index:
        return None
    if torch.npu.get_device_name(input.device) != "Ascend910B4-1":
        return None
    path = Path(bitcode_path).absolute()
    try:
        artifact = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(artifact.st_mode):
        return None
    # The bitcode is attached by the custom-op registry. Include its identity
    # in the JIT inputs so a cached launcher cannot silently reuse another body.
    bitcode_id = f"{path}:{artifact.st_ino}:{artifact.st_mtime_ns}:{artifact.st_size}"
    small = h == 24
    programs = 16 if small else 20
    input_block = 1024 if small or input.dtype == torch.float32 else 2048
    input_group = 2 if input.dtype == torch.float32 else 1
    if layout == "conv_case1":
        if input.dtype == torch.float32:
            input_block, input_group = 512, 4
        else:
            input_block, input_group = 1024, 2
    weight_oc_tile = 16 if kh == 5 and input.dtype != torch.float32 else 32
    output_block = 256 if small else 512
    if h == 64 and input.dtype != torch.float32:
        output_block = 1024
    plane = h * w
    oh, ow = h // stride, w // stride
    output_plane = oh * ow
    c0 = 32 // input.element_size()
    packed_input = torch.empty(input.numel(), device=input.device, dtype=input.dtype)
    packed_weight = torch.empty(
        32 * c * kh * kw, device=weight.device, dtype=weight.dtype
    )
    tiled_output = torch.empty(
        (n, output_plane, 32), device=input.device, dtype=input.dtype
    )
    output = torch.empty((n, o, oh, ow), device=input.device, dtype=input.dtype)
    buffers = (packed_input, packed_weight, tiled_output)
    mixed = _MIXED_OPERATORS.get((layout, input.dtype))
    mixed_launch = None
    if mixed is not None:
        if input.dtype == torch.float32:
            rows = 8 if layout == "conv_case1" else 4
        else:
            rows = 8 if layout == "conv_case2" else 16
        args = (
            *buffers,
            output,
            mixed.name,
            programs,
            n,
            plane,
            rows * w,
            bitcode_id,
        )
        mixed_launch = _cube_launcher(
            path, mixed, args, programs, _load3d_mixed_output, "mix", 32
        )
    if mixed_launch is None:
        op = _OPERATORS[layout, input.dtype]
        args = (*buffers, op.name, programs, n, small, bitcode_id)
        launcher = _cube_launcher(path, op, args, programs, _load3d_cube, "aic", 20)
        if launcher is None:
            return None
    tiles = n * (c // (c0 * input_group)) * triton.cdiv(plane, input_block)
    tiles += (c // c0) * (32 // weight_oc_tile)
    _pack_input_and_filters[(tiles,)](
        input,
        weight,
        packed_input,
        packed_weight,
        n,
        c,
        o,
        plane,
        kh * kw,
        c0,
        weight_oc_tile,
        input_group,
        input_block,
        num_warps=4,
    )
    if mixed_launch is not None:
        mixed_launch(*args)
        return output
    launcher(*args)
    _unpack_output[(triton.cdiv(output_plane, output_block), n)](
        tiled_output,
        output,
        output_plane,
        o,
        output_block,
        num_warps=4,
    )
    return output
