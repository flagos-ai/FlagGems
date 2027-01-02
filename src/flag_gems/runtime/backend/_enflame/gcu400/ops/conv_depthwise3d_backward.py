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

"""GCU400-specific backward kernels for ``conv_depthwise3d``.

Three gradients are produced, matching ATen's ``ConvolutionBackward`` for a
depthwise 3D convolution whose ``weight`` has shape ``(C, 1, kD, kH, kW)``:

``grad_input[n, c, i, j, k]``
    gather over the kernel taps: ``sum weight[c, kd, kh, kw] *
    grad_output[n, c, od, oh, ow]`` over the taps whose aligned output cell is
    inside the output volume.

``grad_weight[c, 0, kd, kh, kw]``
    reduction over the whole ``(n, od, oh, ow)`` window:
    ``sum grad_output[n, c, od, oh, ow] * input[n, c, i, j, k]`` with
    ``i = od*sD - pD + kd*dD`` and likewise for the other two axes.

``grad_bias[c]``
    reduction of ``grad_output`` over ``(n, od, oh, ow)``.

The grad_input tile is launched with a fixed ``(ROWS, num_warps)`` instead of
an autotune search: every (shape, dtype, conv parameter) combination is a new
constexpr specialization, so a multi-config autotune multiplies the compile
count and exhausts the stage time budget on this backend.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["conv_depthwise3d_backward"]

# Fixed grad_input tile: rows of the input height processed per program.
_GI_ROWS = 2
_GI_NUM_WARPS = 1

# Elements of the flattened ``(n, od, oh, ow)`` window summed per program in
# the ``grad_weight`` / ``grad_bias`` reductions.
_RED_BLOCK = 512

# Upper bound on a ``grad_input`` program's tile (elements). Above this the
# kernel splits the width as well, so a very wide input plane (e.g. 64-wide
# ``iW`` already needs ``BW == 64``) still maps many programs onto the plane.
_MAX_TILE_ELEMS = 4096


# Ascend caps the total number of programs, even for a one-dimensional grid.
_MAX_GRID_X = 65535


def _grid(work_items):
    return (min(work_items, _MAX_GRID_X),)


@triton.jit
def _dw3d_gi_kernel(
    pid,
    go_ptr,
    w_ptr,
    gi_ptr,
    iD,
    iH,
    iW,
    NC,
    oD,
    oH,
    oW,
    go_sn,
    go_sc,
    go_sd,
    go_sh,
    go_sw,
    w_sc,
    w_sd,
    w_sh,
    w_sw,
    gi_sn,
    gi_sc,
    gi_sd,
    gi_sh,
    gi_sw,
    sD: tl.constexpr,
    sH: tl.constexpr,
    sW: tl.constexpr,
    pD: tl.constexpr,
    pH: tl.constexpr,
    pW: tl.constexpr,
    dD: tl.constexpr,
    dH: tl.constexpr,
    dW: tl.constexpr,
    kD: tl.constexpr,
    kH: tl.constexpr,
    kW: tl.constexpr,
    BW: tl.constexpr,
    ROWS: tl.constexpr,
    NCB: tl.constexpr,
    ACC_F64: tl.constexpr,
):
    """Compute one (ROWS, BW) input-gradient tile from its flattened index."""
    tiles_per_plane = tl.cdiv(iH, ROWS) * NCB
    plane = pid // tiles_per_plane
    hwb = pid % tiles_per_plane
    nc = plane // iD
    d = plane % iD
    n = nc // NC
    c = nc - n * NC
    hb = hwb // NCB
    cb = hwb - hb * NCB

    rows = hb * ROWS + tl.arange(0, ROWS)
    cols = cb * BW + tl.arange(0, BW)
    mrow = rows < iH
    mcol = cols < iW
    tile_mask = mrow[:, None] & mcol[None, :]

    go_base = n * go_sn + c * go_sc
    acc_dtype: tl.constexpr = tl.float64 if ACC_F64 else tl.float32
    acc = tl.zeros((ROWS, BW), dtype=acc_dtype)

    for kd in tl.static_range(kD):
        td = d + (pD - kd * dD)
        od = td // sD
        vd = (td >= 0) & (td < oD * sD) & (od * sD == td)
        p_d = go_base + od * go_sd
        wv_d = w_ptr + c * w_sc + kd * w_sd
        for kh in tl.static_range(kH):
            th = rows + (pH - kh * dH)
            oh = th // sH
            mh = mrow & (th >= 0) & (th < oH * sH) & (oh * sH == th) & vd
            p_h = p_d + (oh * go_sh)[:, None]
            wv_h = wv_d + kh * w_sh
            for kw in tl.static_range(kW):
                tw = cols + (pW - kw * dW)
                ow = tw // sW
                mw = mcol & (tw >= 0) & (tw < oW * sW) & (ow * sW == tw)
                g = tl.load(
                    go_ptr + p_h + (ow * go_sw)[None, :],
                    mask=mh[:, None] & mw[None, :],
                    other=0.0,
                )
                wv = tl.load(wv_h + kw * w_sw)
                acc += g.to(acc_dtype) * wv.to(acc_dtype)

    base = n * gi_sn + c * gi_sc + gi_sd * d
    tl.store(
        gi_ptr + base + rows[:, None] * gi_sh + cols[None, :] * gi_sw,
        acc.to(gi_ptr.dtype.element_ty),
        mask=tile_mask,
    )


@libentry()
@triton.jit
def _dw3d_gi_launcher(
    num_planes,
    go_ptr,
    w_ptr,
    gi_ptr,
    iD,
    iH,
    iW,
    NC,
    oD,
    oH,
    oW,
    go_sn,
    go_sc,
    go_sd,
    go_sh,
    go_sw,
    w_sc,
    w_sd,
    w_sh,
    w_sw,
    gi_sn,
    gi_sc,
    gi_sd,
    gi_sh,
    gi_sw,
    sD: tl.constexpr,
    sH: tl.constexpr,
    sW: tl.constexpr,
    pD: tl.constexpr,
    pH: tl.constexpr,
    pW: tl.constexpr,
    dD: tl.constexpr,
    dH: tl.constexpr,
    dW: tl.constexpr,
    kD: tl.constexpr,
    kH: tl.constexpr,
    kW: tl.constexpr,
    BW: tl.constexpr,
    ROWS: tl.constexpr,
    NCB: tl.constexpr,
    ACC_F64: tl.constexpr,
):
    num_tiles = num_planes * tl.cdiv(iH, ROWS) * NCB
    for pid in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        _dw3d_gi_kernel(
            pid,
            go_ptr,
            w_ptr,
            gi_ptr,
            iD,
            iH,
            iW,
            NC,
            oD,
            oH,
            oW,
            go_sn,
            go_sc,
            go_sd,
            go_sh,
            go_sw,
            w_sc,
            w_sd,
            w_sh,
            w_sw,
            gi_sn,
            gi_sc,
            gi_sd,
            gi_sh,
            gi_sw,
            sD,
            sH,
            sW,
            pD,
            pH,
            pW,
            dD,
            dH,
            dW,
            kD,
            kH,
            kW,
            BW,
            ROWS,
            NCB,
            ACC_F64,
        )


@libentry()
@triton.jit
def _dw3d_gw_kernel(
    go_ptr,
    x_ptr,
    part_ptr,
    taps,
    total,
    nsplit,
    oD,
    oH,
    oW,
    iD,
    iH,
    iW,
    go_sn,
    go_sc,
    go_sd,
    go_sh,
    go_sw,
    x_sn,
    x_sc,
    x_sd,
    x_sh,
    x_sw,
    sD: tl.constexpr,
    sH: tl.constexpr,
    sW: tl.constexpr,
    pD: tl.constexpr,
    pH: tl.constexpr,
    pW: tl.constexpr,
    dD: tl.constexpr,
    dH: tl.constexpr,
    dW: tl.constexpr,
    kD: tl.constexpr,
    kH: tl.constexpr,
    kW: tl.constexpr,
    BLOCK: tl.constexpr,
    ACC_F64: tl.constexpr,
):
    """Write one partial sum per flattened (tap, split) pair."""
    for pid in range(tl.program_id(0), taps * nsplit, tl.num_programs(0)):
        tap = pid // nsplit
        split = pid % nsplit
        taps_k = kD * kH * kW
        c = tap // taps_k
        rem = tap - c * taps_k
        kd = rem // (kH * kW)
        kh = (rem // kW) - kd * kH
        kw = rem - (kd * kH + kh) * kW

        idx = split * BLOCK + tl.arange(0, BLOCK)
        ok = idx < total
        ow = idx % oW
        t1 = idx // oW
        oh = t1 % oH
        t2 = t1 // oH
        od = t2 % oD
        n = t2 // oD

        id_ = od * sD - pD + kd * dD
        ih = oh * sH - pH + kh * dH
        iw = ow * sW - pW + kw * dW
        ok = (
            ok & (id_ >= 0) & (id_ < iD) & (ih >= 0) & (ih < iH) & (iw >= 0) & (iw < iW)
        )
        acc_dtype: tl.constexpr = tl.float64 if ACC_F64 else tl.float32
        g = tl.load(
            go_ptr + n * go_sn + c * go_sc + od * go_sd + oh * go_sh + ow * go_sw,
            mask=ok,
            other=0.0,
        ).to(acc_dtype)
        xv = tl.load(
            x_ptr + n * x_sn + c * x_sc + id_ * x_sd + ih * x_sh + iw * x_sw,
            mask=ok,
            other=0.0,
        ).to(acc_dtype)
        acc = tl.sum(tl.where(ok, g * xv, 0.0), axis=0)
        tl.store(part_ptr + pid, acc)


@triton.jit
def _sum_splits(row_ptr, nsplit, SPLIT_BLOCK: tl.constexpr):
    offsets = tl.arange(0, SPLIT_BLOCK)
    acc = tl.zeros((SPLIT_BLOCK,), dtype=row_ptr.dtype.element_ty)
    for start in range(0, nsplit, SPLIT_BLOCK):
        cols = start + offsets
        acc += tl.load(row_ptr + cols, mask=cols < nsplit, other=0.0)
    return tl.sum(acc, axis=0)


@libentry()
@triton.jit
def _dw3d_gw_reduce_kernel(
    part_ptr,
    gw_ptr,
    nsplit,
    taps,
    gw_sc,
    gw_sd,
    gw_sh,
    gw_sw,
    kD: tl.constexpr,
    kH: tl.constexpr,
    kW: tl.constexpr,
    SPLIT_BLOCK: tl.constexpr,
):
    """Reduce ``partial[tap, :]`` onto ``grad_weight`` at the tap's own offsets."""
    for tap in range(tl.program_id(0), taps, tl.num_programs(0)):
        taps_k = kD * kH * kW
        c = tap // taps_k
        rem = tap - c * taps_k
        kd = rem // (kH * kW)
        kh = (rem // kW) - kd * kH
        kw = rem - (kd * kH + kh) * kW

        total = _sum_splits(part_ptr + tap * nsplit, nsplit, SPLIT_BLOCK)
        tl.store(
            gw_ptr + c * gw_sc + kd * gw_sd + kh * gw_sh + kw * gw_sw,
            total.to(gw_ptr.dtype.element_ty),
        )


@libentry()
@triton.jit
def _dw3d_gb_kernel(
    go_ptr,
    part_ptr,
    total,
    nsplit,
    oD,
    oH,
    oW,
    NC,
    go_sn,
    go_sc,
    go_sd,
    go_sh,
    go_sw,
    BLOCK: tl.constexpr,
    ACC_F64: tl.constexpr,
):
    """Write one partial sum per flattened (channel, split) pair."""
    for pid in range(tl.program_id(0), NC * nsplit, tl.num_programs(0)):
        c = pid // nsplit
        split = pid % nsplit
        idx = split * BLOCK + tl.arange(0, BLOCK)
        ok = idx < total
        ow = idx % oW
        t1 = idx // oW
        oh = t1 % oH
        t2 = t1 // oH
        od = t2 % oD
        n = t2 // oD
        acc_dtype: tl.constexpr = tl.float64 if ACC_F64 else tl.float32
        g = tl.load(
            go_ptr + n * go_sn + c * go_sc + od * go_sd + oh * go_sh + ow * go_sw,
            mask=ok,
            other=0.0,
        ).to(acc_dtype)
        tl.store(part_ptr + pid, tl.sum(tl.where(ok, g, 0.0), axis=0))


@libentry()
@triton.jit
def _dw3d_gb_reduce_kernel(
    part_ptr,
    gb_ptr,
    nsplit,
    NC,
    gb_sc,
    SPLIT_BLOCK: tl.constexpr,
):
    """Reduce ``partial[c, :]`` onto ``grad_bias[c]``."""
    for c in range(tl.program_id(0), NC, tl.num_programs(0)):
        total = _sum_splits(part_ptr + c * nsplit, nsplit, SPLIT_BLOCK)
        tl.store(gb_ptr + c * gb_sc, total.to(gb_ptr.dtype.element_ty))


def _as_int_triple(value, name):
    """Normalise an ``int | [int] | [int, int, int]`` conv parameter to a triple."""
    if isinstance(value, (list, tuple)):
        if len(value) == 3:
            return tuple(int(v) for v in value)
        raise ValueError(f"{name} must have 3 elements, got {len(value)}")
    return (int(value),) * 3


def _run_split_reduce(partial, nsplit, out, reduce_kernel, taps, reduce_args):
    """Launch the per-tap reduction of ``partial`` (shape ``(taps, nsplit)``)."""
    # A single tl.arange over all splits can exceed Triton's tensor size limit.
    split_block = min(triton.next_power_of_2(nsplit), 4096)
    reduce_kernel[_grid(taps)](
        partial, out, nsplit, taps, *reduce_args, SPLIT_BLOCK=split_block
    )


def conv_depthwise3d_backward(
    grad_output, input, weight, kernel_size, stride, padding, dilation, bias=None
):
    """Gradients of the depthwise 3D convolution.

    Args:
        grad_output: upstream gradient, ``(N, C, oD, oH, oW)``.
        input: convolution input, ``(N, C, iD, iH, iW)``.
        weight: depthwise filter, ``(C, 1, kD, kH, kW)``.
        kernel_size: as in the forward; ``weight.shape[2:]`` is authoritative.
        stride / padding / dilation: as accepted by the forward.
        bias: original bias tensor ``(C,)``. When given ``grad_bias`` is
            returned, otherwise it is ``None``.

    Returns:
        ``(grad_input, grad_weight, grad_bias)``; ``grad_bias`` is ``None``
        iff ``bias`` is ``None``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 CONV_DEPTHWISE3D_BACKWARD")

    if input.ndim != 5 or weight.ndim != 5:
        raise ValueError("conv_depthwise3d_backward expects 5-D input and weight")
    if weight.shape[1] != 1:
        raise ValueError(
            "conv_depthwise3d_backward expects a depthwise weight of shape "
            f"(C, 1, kD, kH, kW), got {tuple(weight.shape)}"
        )
    if weight.shape[0] != input.shape[1]:
        raise ValueError(
            "conv_depthwise3d_backward requires out channels == in channels, "
            f"got weight {tuple(weight.shape)} and input {tuple(input.shape)}"
        )

    sD, sH, sW = _as_int_triple(stride, "stride")
    pD, pH, pW = _as_int_triple(padding, "padding")
    dD, dH, dW = _as_int_triple(dilation, "dilation")
    del kernel_size  # weight.shape[2:] is authoritative, as in ATen

    kD, kH, kW = (int(v) for v in weight.shape[2:])
    N, n_c, iD, iH, iW = (int(v) for v in input.shape)
    oD, oH, oW = (int(v) for v in grad_output.shape[2:])

    grad_input = torch.empty(
        input.shape,
        dtype=input.dtype,
        device=input.device,
        memory_format=torch.contiguous_format,
    )
    # ``grad_input`` is empty when ``N == 0`` or a spatial extent is zero, and
    # no kernel launch would fill the other two. Every reduction window is then
    # empty, so both gradients are exactly zero: allocate them zeroed rather
    # than returning ``torch.empty`` buffers nobody ever writes.
    grad_slots_empty = grad_input.numel() == 0
    if grad_slots_empty:
        # ``zeros_like`` keeps the weight/bias dtype, device and layout.
        grad_weight = torch.zeros_like(weight, memory_format=torch.contiguous_format)
        grad_bias = (
            None
            if bias is None
            else torch.zeros_like(bias, memory_format=torch.contiguous_format)
        )
        return grad_input, grad_weight, grad_bias
    grad_weight = torch.empty(
        weight.shape,
        dtype=weight.dtype,
        device=weight.device,
        memory_format=torch.contiguous_format,
    )
    grad_bias = (
        None
        if bias is None
        else torch.empty(
            bias.shape,
            dtype=bias.dtype,
            device=bias.device,
            memory_format=torch.contiguous_format,
        )
    )

    go = grad_output.contiguous()
    x = input.contiguous()
    w = weight.contiguous()
    gs, xs, ws = go.stride(), x.stride(), w.stride()
    # fp64 accumulates in fp64 throughout, matching ATen's fp64 precision floor.
    acc_f64 = input.dtype == torch.float64
    part_dtype = torch.float64 if acc_f64 else torch.float32

    # Tile the input plane: ``BW`` columns per block, capped so one program
    # never covers more than ``_MAX_TILE_ELEMS`` elements. A plane wider than
    # the cap is split into ``NCB`` column blocks, which keeps the program
    # count (and therefore the parallelism) proportional to the plane size.
    iW_pow2 = max(triton.next_power_of_2(iW), 16)
    BW = min(iW_pow2, _MAX_TILE_ELEMS)
    NCB = triton.cdiv(iW_pow2, BW)
    num_planes = N * n_c * iD
    gi_grid = _grid(num_planes * triton.cdiv(iH, _GI_ROWS) * NCB)
    _dw3d_gi_launcher[gi_grid](
        num_planes,
        go,
        w,
        grad_input,
        iD,
        iH,
        iW,
        n_c,
        oD,
        oH,
        oW,
        gs[0],
        gs[1],
        gs[2],
        gs[3],
        gs[4],
        ws[1],
        ws[2],
        ws[3],
        ws[4],
        grad_input.stride(0),
        grad_input.stride(1),
        grad_input.stride(2),
        grad_input.stride(3),
        grad_input.stride(4),
        sD,
        sH,
        sW,
        pD,
        pH,
        pW,
        dD,
        dH,
        dW,
        kD,
        kH,
        kW,
        BW,
        ROWS=_GI_ROWS,
        NCB=NCB,
        ACC_F64=acc_f64,
        num_warps=_GI_NUM_WARPS,
    )

    # Flatten (tap or channel, split) onto grid.x. A 2 x 256^3 window
    # already needs 65,536 splits, one more than CUDA permits on grid.y.
    window = N * oD * oH * oW
    nsplit = max(1, triton.cdiv(window, _RED_BLOCK))
    taps = n_c * kD * kH * kW

    gw_partial = torch.empty((taps, nsplit), dtype=part_dtype, device=go.device)
    _dw3d_gw_kernel[_grid(taps * nsplit)](
        go,
        x,
        gw_partial,
        taps,
        window,
        nsplit,
        oD,
        oH,
        oW,
        iD,
        iH,
        iW,
        gs[0],
        gs[1],
        gs[2],
        gs[3],
        gs[4],
        xs[0],
        xs[1],
        xs[2],
        xs[3],
        xs[4],
        sD,
        sH,
        sW,
        pD,
        pH,
        pW,
        dD,
        dH,
        dW,
        kD,
        kH,
        kW,
        BLOCK=_RED_BLOCK,
        num_warps=4,
        ACC_F64=acc_f64,
    )
    gw_s = grad_weight.stride()
    _run_split_reduce(
        gw_partial,
        nsplit,
        grad_weight,
        _dw3d_gw_reduce_kernel,
        taps,
        (gw_s[1], gw_s[2], gw_s[3], gw_s[4], kD, kH, kW),
    )

    if grad_bias is not None:
        gb_partial = torch.empty((n_c, nsplit), dtype=part_dtype, device=go.device)
        _dw3d_gb_kernel[_grid(n_c * nsplit)](
            go,
            gb_partial,
            window,
            nsplit,
            oD,
            oH,
            oW,
            n_c,
            gs[0],
            gs[1],
            gs[2],
            gs[3],
            gs[4],
            BLOCK=_RED_BLOCK,
            num_warps=4,
            ACC_F64=acc_f64,
        )
        _run_split_reduce(
            gb_partial,
            nsplit,
            grad_bias,
            _dw3d_gb_reduce_kernel,
            n_c,
            (grad_bias.stride(0),),
        )

    return grad_input, grad_weight, grad_bias
