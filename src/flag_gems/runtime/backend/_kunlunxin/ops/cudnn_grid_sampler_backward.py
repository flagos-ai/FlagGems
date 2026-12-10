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

# Kunlunxin (XPU) specialization of aten::cudnn_grid_sampler_backward(.out).
#
# The generic implementation (src/flag_gems/ops/cudnn_grid_sampler_backward.py)
# cannot run on this backend:
#
# 1. Its fused kernel reduces a 2-D [BLOCK_C, BLOCK_P] tile with
#    `tl.sum(..., axis=0)` inside the channel loop.  The XPU compiler crashes in
#    `TritonXPUUnrollControl` with
#    "'triton_xpu.reduce' op inferred type(s) tensor<2xf32, ...> are
#    incompatible with return type(s) tensor<4xf32, ...>" once the tile is
#    split across cores (`sizePerCore = [1, 2]`), i.e. the op never compiles.
# 2. Even if it compiled, the shared XPU traps documented for
#    `grid_sampler_2d_backward.py` in this directory apply: a data-dependent
#    `tl.atomic_add` mask does not gate the update, and `tl.load(..., other=0)`
#    does not honour `other` for out-of-bounds corners; concurrent programs
#    atomically updating the same address lose updates.
#
# This override therefore follows the validated 1-D layout of
# `_kunlunxin/ops/grid_sampler_2d_backward.py`:
#   * grad_input: one program owns one grad_input[n, c] plane and walks the
#     output points in tiles, atomically scattering the four bilinear corners.
#     Corner addresses are clamped and the payload is zeroed with `tl.where`,
#     so only the tail mask reaches the atomic.
#   * grad_grid: one program owns one output point and reduces over a vector of
#     channels with a plain 1-D `tl.sum`; large C is split into several host
#     loop rounds that accumulate.
#
# Both gradients are accumulated in float32 (`torch.zeros` scratch) and cast to
# the requested dtype once at the end, exactly like the generic kernel does
# with its float32/float64 accumulation dtype.  The device has no fp64, so
# float64 inputs also accumulate in float32 here.
#
# cuDNN semantics (fixed bilinear + zeros padding + align_corners=True) and the
# NaN propagation rule (a non-finite grid coordinate reaches only the
# grad_grid component its weight multiplies; grad_input stays finite) are
# identical to the generic implementation.

import logging
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Verified-safe channel tile widths on this backend are 64 and 128 (same
# finding as grid_sampler_2d_backward.py); wider widths are not validated, so
# large C is handled by looping the launch on the host.
_MAX_BLOCK_C = 128
_MIN_BLOCK_C = 64

# Output-point tile of the grad_input scatter.  64/256 are the widths the
# grad_input kernel of grid_sampler_2d_backward.py validates on this backend.
_SMALL_BLOCK_P = 64
_LARGE_BLOCK_P = 256

# Flat element offsets are computed in int32 unless a tensor can exceed 2**31.
_INT32_MAX = 2**31

_OUT_RESIZED_WARNING = (
    "An output with one or more elements was resized since it had shape "
    "{old_shape}, which does not match the required output shape {new_shape}. "
    "This behavior is deprecated, and in a future PyTorch release outputs will "
    "not be resized unless they have zero elements. You can explicitly reuse an "
    "out tensor t by resizing it, inplace, to zero elements with t.resize_(0)."
)


def _dtype_name(dtype):
    return str(dtype).removeprefix("torch.")


@triton.jit
def _cudnn_gsb_grad_input_kernel(
    go_ptr,
    grid_ptr,
    gi_ptr,
    C,
    num_out,
    H_in,
    W_in,
    n_tiles,
    USE_INT64_INDEX: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Scatter the four bilinear corners of every output point into grad_input.

    One program owns the ``(n, c)`` plane in ``gi_ptr`` (exclusive ownership, so
    no two programs race on the same address) and walks the output points in
    ``BLOCK_P`` tiles.
    """
    index_dtype = tl.int64 if USE_INT64_INDEX else tl.int32
    pid = tl.program_id(0)
    n = tl.cast(pid // C, index_dtype)
    c = tl.cast(pid % C, index_dtype)
    hw = tl.cast(H_in, index_dtype) * tl.cast(W_in, index_dtype)
    go_base = (n * C + c) * num_out
    gi_base = (n * C + c) * hw
    W_f = tl.cast(W_in, tl.float32)
    H_f = tl.cast(H_in, tl.float32)
    W_i = tl.cast(W_in, index_dtype)
    H_i = tl.cast(H_in, index_dtype)
    zero = tl.zeros([BLOCK_P], dtype=tl.float32)

    for t in range(n_tiles):
        pos = tl.cast(t, index_dtype) * BLOCK_P + tl.arange(0, BLOCK_P).to(index_dtype)
        pm = pos < num_out
        gb = (n * num_out + pos) * 2
        gx = tl.where(pm, tl.load(grid_ptr + gb, mask=pm), 0.0).to(tl.float32)
        gy = tl.where(pm, tl.load(grid_ptr + gb + 1, mask=pm), 0.0).to(tl.float32)

        # align_corners=True denormalization.
        px = (gx + 1.0) * (W_f - 1.0) * 0.5
        py = (gy + 1.0) * (H_f - 1.0) * 0.5

        x0f = tl.floor(px)
        y0f = tl.floor(py)
        wx = px - x0f
        wy = py - y0f

        # Bounds are tested in floating point before the cast so NaN / Inf
        # never reach an undefined float -> int conversion.
        x0_ok = (x0f >= 0.0) & (x0f < W_f)
        x1_ok = (x0f + 1.0 >= 0.0) & (x0f + 1.0 < W_f)
        y0_ok = (y0f >= 0.0) & (y0f < H_f)
        y1_ok = (y0f + 1.0 >= 0.0) & (y0f + 1.0 < H_f)

        x0 = tl.cast(tl.where(x0_ok, x0f, 0.0), index_dtype)
        x1 = tl.cast(tl.where(x1_ok, x0f + 1.0, 0.0), index_dtype)
        y0 = tl.cast(tl.where(y0_ok, y0f, 0.0), index_dtype)
        y1 = tl.cast(tl.where(y1_ok, y0f + 1.0, 0.0), index_dtype)

        # Clamp every address into the plane: out-of-bounds corners still issue
        # their atomic, but with a zero payload, because a data-dependent
        # atomic mask is not honoured on this backend.
        x0s = tl.maximum(tl.minimum(x0, W_i - 1), 0)
        x1s = tl.maximum(tl.minimum(x1, W_i - 1), 0)
        y0s = tl.maximum(tl.minimum(y0, H_i - 1), 0)
        y1s = tl.maximum(tl.minimum(y1, H_i - 1), 0)

        g = tl.where(pm, tl.load(go_ptr + go_base + pos, mask=pm).to(tl.float32), 0.0)
        one_minus_wx = 1.0 - wx
        one_minus_wy = 1.0 - wy

        gi = gi_ptr + gi_base
        tl.atomic_add(
            gi + y0s * W_i + x0s,
            tl.where(x0_ok & y0_ok, g * one_minus_wx * one_minus_wy, zero),
            mask=pm,
        )
        tl.atomic_add(
            gi + y0s * W_i + x1s,
            tl.where(x1_ok & y0_ok, g * wx * one_minus_wy, zero),
            mask=pm,
        )
        tl.atomic_add(
            gi + y1s * W_i + x0s,
            tl.where(x0_ok & y1_ok, g * one_minus_wx * wy, zero),
            mask=pm,
        )
        tl.atomic_add(
            gi + y1s * W_i + x1s,
            tl.where(x1_ok & y1_ok, g * wx * wy, zero),
            mask=pm,
        )


@triton.jit
def _cudnn_gsb_grad_grid_kernel(
    go_ptr,
    inp_ptr,
    grid_ptr,
    gg_ptr,
    C,
    c_begin,
    c_end,
    num_out,
    H_in,
    W_in,
    ACCUMULATE: tl.constexpr,
    USE_INT64_INDEX: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Reduce the channel gradient of one output point into grad_grid.

    One program owns one output point; the channel dimension is a 1-D vector so
    the reduction is a plain ``tl.sum`` (a 2-D ``axis=0`` reduce crashes the XPU
    compiler).  ``C`` larger than ``BLOCK_C`` is accumulated over several
    launches driven by the host.
    """
    index_dtype = tl.int64 if USE_INT64_INDEX else tl.int32
    pid = tl.program_id(0)
    n = pid // num_out
    p = pid % num_out
    W_f = tl.cast(W_in, tl.float32)
    H_f = tl.cast(H_in, tl.float32)
    W_i = tl.cast(W_in, index_dtype)
    H_i = tl.cast(H_in, index_dtype)

    gb = (tl.cast(n, index_dtype) * num_out + tl.cast(p, index_dtype)) * 2
    gx = tl.load(grid_ptr + gb).to(tl.float32)
    gy = tl.load(grid_ptr + gb + 1).to(tl.float32)

    px = (gx + 1.0) * (W_f - 1.0) * 0.5
    py = (gy + 1.0) * (H_f - 1.0) * 0.5

    x0f = tl.floor(px)
    y0f = tl.floor(py)
    wx = px - x0f
    wy = py - y0f

    x0_ok = (x0f >= 0.0) & (x0f < W_f)
    x1_ok = (x0f + 1.0 >= 0.0) & (x0f + 1.0 < W_f)
    y0_ok = (y0f >= 0.0) & (y0f < H_f)
    y1_ok = (y0f + 1.0 >= 0.0) & (y0f + 1.0 < H_f)

    x0 = tl.cast(tl.where(x0_ok, x0f, 0.0), index_dtype)
    x1 = tl.cast(tl.where(x1_ok, x0f + 1.0, 0.0), index_dtype)
    y0 = tl.cast(tl.where(y0_ok, y0f, 0.0), index_dtype)
    y1 = tl.cast(tl.where(y1_ok, y0f + 1.0, 0.0), index_dtype)

    x0s = tl.maximum(tl.minimum(x0, W_i - 1), 0)
    x1s = tl.maximum(tl.minimum(x1, W_i - 1), 0)
    y0s = tl.maximum(tl.minimum(y0, H_i - 1), 0)
    y1s = tl.maximum(tl.minimum(y1, H_i - 1), 0)
    q00 = y0s * W_i + x0s
    q01 = y0s * W_i + x1s
    q10 = y1s * W_i + x0s
    q11 = y1s * W_i + x1s

    cs = c_begin + tl.arange(0, BLOCK_C)
    cm = cs < c_end
    csf = tl.where(cm, cs, 0)
    hw = tl.cast(H_in, index_dtype) * tl.cast(W_in, index_dtype)
    ib = (tl.cast(n, index_dtype) * C + tl.cast(csf, index_dtype)) * hw
    g = tl.load(go_ptr + (tl.cast(n, index_dtype) * C + csf) * num_out + p).to(
        tl.float32
    )
    g = tl.where(cm, g, 0.0)

    i00 = tl.load(inp_ptr + ib + q00).to(tl.float32)
    i01 = tl.load(inp_ptr + ib + q01).to(tl.float32)
    i10 = tl.load(inp_ptr + ib + q10).to(tl.float32)
    i11 = tl.load(inp_ptr + ib + q11).to(tl.float32)
    zero = tl.zeros([BLOCK_C], dtype=tl.float32)
    # Clamped loads + tl.where keeps out-of-bounds corners at zero without the
    # (unhonoured) ``other=`` of a masked load; a NaN weight still multiplies
    # the zeroed value, so the reference NaN propagation is preserved.
    i00 = tl.where(cm & x0_ok & y0_ok, i00, zero)
    i01 = tl.where(cm & x1_ok & y0_ok, i01, zero)
    i10 = tl.where(cm & x0_ok & y1_ok, i10, zero)
    i11 = tl.where(cm & x1_ok & y1_ok, i11, zero)

    # cuDNN drops sample points that miss the image entirely.
    touched = x0_ok | x1_ok | y0_ok | y1_ok
    g = tl.where(touched, g, 0.0)

    one_minus_wx = 1.0 - wx
    one_minus_wy = 1.0 - wy
    ax = ((i01 - i00) * one_minus_wy + (i11 - i10) * wy) * g
    ay = ((i10 - i00) * one_minus_wx + (i11 - i01) * wx) * g
    sx = tl.sum(ax) * ((W_f - 1.0) * 0.5)
    sy = tl.sum(ay) * ((H_f - 1.0) * 0.5)

    gg = gg_ptr + pid * 2
    if ACCUMULATE:
        sx = sx + tl.load(gg)
        sy = sy + tl.load(gg + 1)
    tl.store(gg, sx)
    tl.store(gg + 1, sy)


def _check_inputs(input, grid, grad_output):
    if input.dim() != 4:
        raise ValueError(
            "cudnn_grid_sampler_backward: expected 4D input, "
            f"but got {input.dim()}D input"
        )
    if grid.dim() != 4 or grid.size(-1) != 2:
        raise ValueError(
            "cudnn_grid_sampler_backward: expected grid of shape "
            f"(N, H_out, W_out, 2), but got {tuple(grid.shape)}"
        )
    if input.size(0) != grid.size(0):
        raise ValueError(
            "cudnn_grid_sampler_backward: input and grid must have the same "
            f"batch size, but got {input.size(0)} and {grid.size(0)}"
        )
    expected = (input.size(0), input.size(1), grid.size(1), grid.size(2))
    if tuple(grad_output.shape) != expected:
        raise ValueError(
            "cudnn_grid_sampler_backward: expected grad_output of shape "
            f"{expected}, but got {tuple(grad_output.shape)}"
        )
    if grad_output.dtype != input.dtype:
        raise ValueError(
            "cudnn_grid_sampler_backward: expected grad_output to have the same "
            f"dtype as input, but got {_dtype_name(grad_output.dtype)} and "
            f"{_dtype_name(input.dtype)}"
        )
    for name, tensor in (("grid", grid), ("grad_output", grad_output)):
        if tensor.device != input.device:
            raise ValueError(
                f"cudnn_grid_sampler_backward: expected {name} to be on "
                f"{input.device}, but got {tensor.device}"
            )


def _prepare_out(out, expected_shape, dtype, device, name):
    """Resize ``out`` the way ATen's ``resize_output`` does, then check it."""
    if tuple(out.shape) != expected_shape:
        if out.numel() != 0:
            warnings.warn(
                _OUT_RESIZED_WARNING.format(
                    old_shape=list(out.shape), new_shape=list(expected_shape)
                ),
                UserWarning,
                stacklevel=3,
            )
        out.resize_(expected_shape)
    if out.dtype != dtype:
        raise ValueError(
            f"Expected {name} to have dtype {_dtype_name(dtype)}, "
            f"but got {_dtype_name(out.dtype)} instead"
        )
    if out.device != device:
        raise ValueError(
            f"Expected {name} to have device {device}, but got {out.device}"
        )
    return out


def _block_p(total_out):
    return _SMALL_BLOCK_P if total_out <= _SMALL_BLOCK_P else _LARGE_BLOCK_P


def _needs_int64_index(N, C, H_in, W_in, total_out):
    """True when any flat element offset of the kernels can exceed int32."""
    largest = max(
        N * C * H_in * W_in,  # input / grad_input
        N * C * total_out,  # grad_output
        N * total_out * 2,  # grid / grad_grid
    )
    return largest >= _INT32_MAX


def _run(input, grid, grad_output, out0=None, out1=None):
    """Shared driver for the base and ``.out`` variants."""
    _check_inputs(input, grid, grad_output)

    inp = input.contiguous()
    grd = grid.contiguous()
    go = grad_output.contiguous()

    N, C, H_in, W_in = inp.shape
    H_out, W_out = grd.shape[1], grd.shape[2]
    total_out = H_out * W_out

    input_shape = (N, C, H_in, W_in)
    grid_shape = (N, H_out, W_out, 2)
    device = inp.device

    if out0 is not None:
        out0 = _prepare_out(out0, input_shape, inp.dtype, device, "out0")
    if out1 is not None:
        out1 = _prepare_out(out1, grid_shape, grd.dtype, device, "out1")

    if N == 0 or C == 0 or H_in == 0 or W_in == 0 or total_out == 0:
        # No sample point can touch the input: every gradient is zero.
        grad_input = (
            out0
            if out0 is not None
            else torch.empty(input_shape, dtype=inp.dtype, device=device)
        )
        grad_input.zero_()
        grad_grid = (
            out1
            if out1 is not None
            else torch.empty(grid_shape, dtype=grd.dtype, device=device)
        )
        grad_grid.zero_()
        return grad_input, grad_grid

    use_int64 = _needs_int64_index(N, C, H_in, W_in, total_out)

    # grad_input is accumulated with atomics, so it needs a zero-filled float32
    # buffer.  A float32 destination with the right layout can be used directly
    # instead of allocating a scratch and converting afterwards.
    if out0 is not None and out0.dtype == torch.float32 and out0.is_contiguous():
        grad_input = out0
        acc_input = grad_input
        acc_input.zero_()
    else:
        acc_input = torch.zeros(input_shape, dtype=torch.float32, device=device)
        grad_input = out0

    block_p = _block_p(total_out)
    n_tiles = triton.cdiv(total_out, block_p)
    with torch_device_fn.device(device):
        _cudnn_gsb_grad_input_kernel[(N * C,)](
            go,
            grd,
            acc_input,
            C,
            total_out,
            H_in,
            W_in,
            n_tiles,
            USE_INT64_INDEX=use_int64,
            BLOCK_P=block_p,
        )

    if grad_input is None:
        if inp.dtype == torch.float32:
            grad_input = acc_input
        else:
            grad_input = torch.empty(input_shape, dtype=inp.dtype, device=device)
    if grad_input is not acc_input:
        grad_input.copy_(acc_input)

    # grad_grid is produced by a plain reduction; the float32 scratch is cast to
    # the destination dtype once at the end.
    if out1 is not None and out1.dtype == torch.float32 and out1.is_contiguous():
        grad_grid = out1
        acc_grid = grad_grid
        acc_grid.zero_()
    else:
        acc_grid = torch.zeros(grid_shape, dtype=torch.float32, device=device)
        grad_grid = out1

    block_c = max(_MIN_BLOCK_C, min(_MAX_BLOCK_C, triton.next_power_of_2(C)))
    with torch_device_fn.device(device):
        for c_begin in range(0, C, block_c):
            _cudnn_gsb_grad_grid_kernel[(N * total_out,)](
                go,
                inp,
                grd,
                acc_grid,
                C,
                c_begin,
                min(c_begin + block_c, C),
                total_out,
                H_in,
                W_in,
                ACCUMULATE=(c_begin > 0),
                USE_INT64_INDEX=use_int64,
                BLOCK_C=block_c,
            )

    if grad_grid is None:
        if grd.dtype == torch.float32:
            grad_grid = acc_grid
        else:
            grad_grid = torch.empty(grid_shape, dtype=grd.dtype, device=device)
    if grad_grid is not acc_grid:
        grad_grid.copy_(acc_grid)

    return grad_input, grad_grid


def cudnn_grid_sampler_backward(input, grid, grad_output):
    logger.debug("GEMS_KUNLUNXIN CUDNN_GRID_SAMPLER_BACKWARD")
    return _run(input, grid, grad_output)


def cudnn_grid_sampler_backward_out(input, grid, grad_output, out0, out1):
    logger.debug("GEMS_KUNLUNXIN CUDNN_GRID_SAMPLER_BACKWARD_OUT")
    return _run(input, grid, grad_output, out0=out0, out1=out1)
