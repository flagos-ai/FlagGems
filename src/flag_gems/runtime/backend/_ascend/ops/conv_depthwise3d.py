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

"""Ascend implementation of ``conv_depthwise3d``.

The generic kernel maps the flattened output index to ``(n, c, od, oh, ow)``
with runtime integer division and reloads every weight element per output
element.  On Ascend bisheng lowers that to a scalarized loop: the 1x32x16x32x32
benchmark shape takes 20ms against 0.2ms for the native op.

This override keeps the same autograd contract (forward through
``ConvDepthwise3DFunction`` / the generic backward kernels) but runs a 2-D
spatial tile per output plane: the tile index is decomposed once per program,
depth is the program's inner loop, and each weight is loaded once per tap and
reused across the whole tile.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.conv3d import conv3d_output_size
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _conv_depthwise3d_tiled_kernel(
    in_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    N,
    C,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    IS0,
    IS1,
    IS2,
    IS3,
    IS4,
    OS0,
    OS1,
    OS2,
    OS3,
    OS4,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SD: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PD: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    DD: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    T_OH: tl.constexpr,
    T_OW: tl.constexpr,
):
    # One program per tile: avoids a runtime scf.for whose cann900 lowering
    # produces NaN output for some constexpr tile-size specialisations
    # (the same miscompile that affects scf.if, documented in
    # linalg_matrix_norm.py).  grid == total_tiles so tl.program_id(0) is
    # always a valid index with no guard needed.
    n_ow = tl.cdiv(OW, T_OW)
    n_oh = tl.cdiv(OH, T_OH)
    tiles_per_plane = n_oh * n_ow
    tile = tl.program_id(0)
    nc = tile // tiles_per_plane
    rem = tile - nc * tiles_per_plane
    th = rem // n_ow
    tw = rem - th * n_ow
    od = nc % OD
    nc2 = nc // OD
    c = nc2 % C
    n = nc2 // C

    oh = th * T_OH + tl.arange(0, T_OH)[:, None]
    ow = tw * T_OW + tl.arange(0, T_OW)[None, :]
    mask = (oh < OH) & (ow < OW)
    acc = tl.zeros((T_OH, T_OW), dtype=tl.float32)

    in_base = n * IS0 + c * IS1
    w_base = c * (KD * KH * KW)
    # Depth bounds are folded into the load mask (not an ``if``) to avoid
    # the cann900 scf.if miscompile on loop-carried tiles.
    for kd in tl.static_range(KD):
        idd = od * SD - PD + kd * DD
        d_valid = (idd >= 0) & (idd < ID)
        for kh in tl.static_range(KH):
            ihh = oh * SH - PH + kh * DH
            h_valid = (ihh >= 0) & (ihh < IH)
            for kw in tl.static_range(KW):
                iww = ow * SW - PW + kw * DW
                w_valid = (iww >= 0) & (iww < IW)
                valid = mask & d_valid & h_valid & w_valid
                offset = in_base + idd * IS2 + ihh * IS3 + iww * IS4
                value = tl.load(in_ptr + offset, mask=valid, other=0.0).to(tl.float32)
                wgt = tl.load(w_ptr + w_base + (kd * KH + kh) * KW + kw).to(tl.float32)
                acc += value * wgt

    if HAS_BIAS:
        acc += tl.load(b_ptr + c).to(tl.float32)

    out_offset = n * OS0 + c * OS1 + od * OS2 + oh * OS3 + ow * OS4
    tl.store(out_ptr + out_offset, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _triple(x):
    if isinstance(x, (list, tuple)):
        return int(x[0]), int(x[1]), int(x[2])
    x = int(x)
    return x, x, x


def _conv_depthwise3d_forward(
    input, weight, kernel_size, bias, stride, padding, dilation
):
    assert (
        input.ndim == 5
    ), "Invalid input tensor must be 5D, received shape {input.shape}"
    assert weight.ndim == 5, "Weights must be 5D, received shape {weight.shape}"
    assert (
        weight.shape[1] == 1
    ), "Input channels per group must be 1, received {weight.shape[1]}"
    assert weight.shape[0] == input.shape[1], (
        "Depthwise conv requires out channels == in channels, "
        "received weight {weight.shape[0]}, input {input.shape[1]}"
    )

    stride_depth, stride_height, stride_width = _triple(stride)
    padding_depth, padding_height, padding_width = _triple(padding)
    dilation_depth, dilation_height, dilation_width = _triple(dilation)

    in_n, in_c, input_depth, input_height, input_width = input.shape
    weight_depth, weight_height, weight_width = weight.shape[2:]

    out_depth = conv3d_output_size(
        input_depth, weight_depth, stride_depth, padding_depth, dilation_depth
    )
    out_height = conv3d_output_size(
        input_height, weight_height, stride_height, padding_height, dilation_height
    )
    out_width = conv3d_output_size(
        input_width, weight_width, stride_width, padding_width, dilation_width
    )

    input = input.contiguous()
    weight = weight.contiguous()
    output = torch.empty(
        (in_n, in_c, out_depth, out_height, out_width),
        device=input.device,
        dtype=input.dtype,
    )
    if output.numel() == 0:
        return output

    has_bias = bias is not None
    if has_bias:
        bias = bias.contiguous()
        bias_pointer = bias
    else:
        bias_pointer = input  # unused placeholder

    # cann900 (flagtree 0.7.1a1+ascend3.5) miscompiles constexpr tile sizes
    # below 8: clamp to 8 so small output dimensions reuse the same 8×N
    # specialisation that the larger dimensions already exercise correctly.
    t_oh = min(32, max(8, triton.next_power_of_2(out_height)))
    t_ow = min(64, max(8, triton.next_power_of_2(out_width)))
    total_tiles = (
        in_n
        * in_c
        * out_depth
        * triton.cdiv(out_height, t_oh)
        * triton.cdiv(out_width, t_ow)
    )
    grid = (total_tiles,)
    with torch_device_fn.device(input.device):
        _conv_depthwise3d_tiled_kernel[grid](
            input,
            weight,
            bias_pointer,
            output,
            in_n,
            in_c,
            input_depth,
            input_height,
            input_width,
            out_depth,
            out_height,
            out_width,
            *input.stride(),
            *output.stride(),
            KD=weight_depth,
            KH=weight_height,
            KW=weight_width,
            SD=stride_depth,
            SH=stride_height,
            SW=stride_width,
            PD=padding_depth,
            PH=padding_height,
            PW=padding_width,
            DD=dilation_depth,
            DH=dilation_height,
            DW=dilation_width,
            HAS_BIAS=has_bias,
            T_OH=t_oh,
            T_OW=t_ow,
            num_warps=4,
        )
    return output


class _AscendDepthwise3DFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, kernel_size, bias, stride, padding, dilation):
        ctx.save_for_backward(input, weight, bias)
        ctx.kernel_size = kernel_size
        ctx.stride = stride
        ctx.padding = padding
        ctx.dilation = dilation
        return _conv_depthwise3d_forward(
            input, weight, kernel_size, bias, stride, padding, dilation
        )

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        from flag_gems.ops.conv_depthwise3d_backward import conv_depthwise3d_backward

        needs_input, needs_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        needs_bias = bias is not None and ctx.needs_input_grad[3]
        grad_input = grad_weight = grad_bias = None
        if needs_input or needs_weight or needs_bias:
            gi, gw, gb = conv_depthwise3d_backward(
                grad_output,
                input,
                weight,
                ctx.kernel_size,
                ctx.stride,
                ctx.padding,
                ctx.dilation,
                bias=bias if needs_bias else None,
            )
            if needs_input:
                grad_input = gi
            if needs_weight:
                grad_weight = gw
            if needs_bias:
                grad_bias = gb
        return grad_input, grad_weight, None, grad_bias, None, None, None


def conv_depthwise3d(input, weight, kernel_size, bias, stride, padding, dilation):
    logger.debug("GEMS_ASCEND CONV_DEPTHWISE3D")
    if bias is not None and bias.shape != (weight.shape[0],):
        raise RuntimeError(
            "conv_depthwise3d: bias must have one element per output channel, "
            f"got shape {tuple(bias.shape)} for {weight.shape[0]} channels"
        )
    needs_grad = (
        input.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    )
    if torch.is_grad_enabled() and needs_grad:
        return _AscendDepthwise3DFunction.apply(
            input, weight, kernel_size, bias, stride, padding, dilation
        )
    return _conv_depthwise3d_forward(
        input, weight, kernel_size, bias, stride, padding, dilation
    )
