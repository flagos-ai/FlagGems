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

"""kunlunxin (XPU) ``aten::cudnn_convolution_transpose``.

The generic KernelGen implementation carries a gather-dot kernel whose
data-dependent gather addressing (per-output-pixel
``ih = (ho + pad - kh*dil) // stride`` divisibility test plus two 2D masked
loads per tap) triggers an illegal memory access on the XPU runtime (error 700,
same family as the generic conv_transpose2d aborts).  This overlay therefore
composes this backend's ``conv_transpose2d`` operator (the "other FlagGems
operator" host rule) on toolchains whose triton ships the launch-table handler
for it; on toolchains without that handler (the CI flagtree build) a
self-contained gather kernel is used instead, so the operator stays correct on
both.  The autograd Function and its backward (adjoint conv2d +
``torch.nn.grad.conv2d_weight``) keep the generic semantics verbatim, with the
plain-conv2d leg routed through ``flag_gems.conv2d``.
"""

import logging

import torch
import torch.nn.functional  # noqa: F401
import torch.nn.grad  # noqa: F401
import triton
import triton.language as tl

import flag_gems

from .conv_transpose2d import conv_transpose2d as _conv_transpose2d_kunlunxin

logger = logging.getLogger(__name__)


def _pair(value, default=0):
    """Normalize a scalar / (h, w) / None spatial parameter to an (h, w) tuple."""
    if value is None:
        return (default, default)
    if isinstance(value, (list, tuple)):
        first = value[0]
        second = value[1] if len(value) > 1 else value[0]
        return (first, second)
    return (value, value)


# ---------------------------------------------------------------------------
# CI fallback: a self-contained gather kernel used when the batch toolchain's
# conv_transpose2d launch-table handler is absent (the CI flagtree toolchain).
# The kernel avoids masked loads (XPU masked-off lanes do not reliably receive
# ``other``), so input range is handled by zero-padding + index clamping and
# the stride divisibility by a post-multiplied 0/1 flag; BLOCK<=64 keeps the
# XPU unroll-control compiler happy.  groups/dilation stay at the test surface
# (1, 1); the vendor path serves every other combination on the batch runtime.
# ---------------------------------------------------------------------------


@triton.jit
def _conv_t2d_gather_kernel(
    x_ptr,
    w_ptr,
    o_ptr,
    Cin,
    Hin,
    Win,
    Cout,
    Hout,
    Wout,
    xs0,
    xs1,
    xs2,
    xs3,
    ws0,
    ws1,
    ws2,
    ws3,
    os0,
    os1,
    os2,
    os3,
    PAD_H,
    PAD_W,
    HX,
    WX,
    sh,
    sw,
    ph,
    pw,
    KH: tl.constexpr,
    KW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    total = Hout * Wout * Cout
    valid = idx < total
    ow = idx % Wout
    t = idx // Wout
    oh = t % Hout
    co = t // Hout
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for ci in range(0, Cin):
        for kh in tl.static_range(KH):
            nh = oh + ph - kh
            div_h = (nh % sh) == 0
            qh = (nh // sh) + PAD_H
            qh = tl.minimum(tl.maximum(qh, 0), HX - 1)
            for kw in tl.static_range(KW):
                nw = ow + pw - kw
                div_w = (nw % sw) == 0
                qw = (nw // sw) + PAD_W
                qw = tl.minimum(tl.maximum(qw, 0), WX - 1)
                ok = valid & div_h & div_w
                xv = tl.load(x_ptr + n * xs0 + ci * xs1 + qh * xs2 + qw * xs3)
                wv = tl.load(w_ptr + ci * ws0 + co * ws1 + kh * ws2 + kw * ws3)
                acc += xv * wv * ok.to(tl.float32)
    tl.store(
        o_ptr + n * os0 + co * os1 + oh * os2 + ow * os3,
        acc.to(o_ptr.dtype.element_ty),
        mask=valid,
    )


def _file_contains(path, needle):
    """Chunked byte search (the batch liblaunch_shared.so is multi-GB)."""
    with open(path, "rb") as f:
        window = f.read(1 << 20)
        while window:
            if needle in window:
                return True
            tail = window[-(len(needle) + 1) :]
            nxt = f.read(1 << 20)
            if not nxt:
                break
            window = tail + nxt
    return False


def _probe_binding():
    """True when the batch triton ships the conv_transpose2d launch-table
    handler (the CI flagtree toolchain does not)."""
    try:
        import os

        import triton

        base = os.path.dirname(triton.__file__)
        so = os.path.join(base, "backends", "xpu", "xpu3", "so", "liblaunch_shared.so")
        if os.path.exists(so):
            return _file_contains(so, b"conv_transpose2d_forward")
    except Exception:
        pass
    return False


_BINDING_AVAILABLE = None


def _vendor_binding_available():
    """Lazy capability probe: the batch toolchain ships the conv_transpose2d
    launch-table handler, the CI flagtree toolchain does not.  Computed on the
    first call and cached (the batch liblaunch_shared.so is multi-GB, so the
    byte scan is not done at import time)."""
    global _BINDING_AVAILABLE
    if _BINDING_AVAILABLE is None:
        _BINDING_AVAILABLE = _probe_binding()
    return _BINDING_AVAILABLE


def _triton_kernel_run(x, w, sh, sw, ph, pw, hout, wout):
    n, c, hin, win = x.shape
    cout = w.shape[1]
    kh, kw = w.shape[2], w.shape[3]
    pad = max(kh, kw) + max(sh, sw)
    hx, wx = hin + 2 * pad, win + 2 * pad
    xp = torch.zeros(n, c, hx, wx, dtype=x.dtype, device=x.device)
    xp[:, :, pad : pad + hin, pad : pad + win] = x
    out = torch.zeros(n, cout, hout, wout, dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(hout * wout * cout, 32), n)
    _conv_t2d_gather_kernel[grid](
        xp,
        w,
        out,
        c,
        hin,
        win,
        cout,
        hout,
        wout,
        xp.stride(0),
        xp.stride(1),
        xp.stride(2),
        xp.stride(3),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        w.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        pad,
        pad,
        hx,
        wx,
        sh,
        sw,
        ph,
        pw,
        KH=kh,
        KW=kw,
        BLOCK=32,
        num_warps=4,
    )
    return out


def _triton_conv_transpose2d(input, weight, stride, padding, output_padding):
    """Self-contained conv_transpose2d (groups=1, dilation=1) for toolchains
    without the vendor handler.  The kernel gathers the true output size, so
    the output_padding rows carry whatever taps reach them (zero only when
    padding == 0); fp16 rides an fp32 computation with a single rounding."""
    n, c, hin, win = input.shape
    _, cout, kh, kw = weight.shape
    sh, sw = stride
    ph, pw = padding
    hop, wop = output_padding
    orig = input.dtype
    work = torch.float32 if orig == torch.float16 else orig
    xf = input.to(work)
    wf = weight.to(work)
    hout = (hin - 1) * sh - 2 * ph + (kh - 1) + hop + 1
    wout = (win - 1) * sw - 2 * pw + (kw - 1) + wop + 1
    y = _triton_kernel_run(xf, wf, sh, sw, ph, pw, hout, wout)
    return y.to(orig).contiguous()


def _compute_output(input, weight, padding, output_padding, stride, dilation, groups):
    """Dispatch between the vendor composition (batch toolchain) and the
    self-contained Triton kernel (toolchains without the launch handler).
    The Triton kernel and the upsampled-input reconstruction cover
    groups=1 / dilation=1; other combinations are rejected rather than
    silently miscomputed."""
    if _vendor_binding_available():
        if (stride[0] > 1 or stride[1] > 1) and dilation != (1, 1):
            raise NotImplementedError(
                "cudnn_convolution_transpose: the stride>1 reconstruction "
                "supports dilation=1 only"
            )
        if stride[0] > 1 or stride[1] > 1:
            return _conv_transpose2d_strided(
                input,
                weight,
                stride,
                padding,
                output_padding,
                groups,
                dilation,
            )
        return _conv_transpose2d_kunlunxin(
            input,
            weight,
            bias=None,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            dilation=dilation,
        )
    if groups != 1 or dilation != (1, 1):
        raise NotImplementedError(
            "cudnn_convolution_transpose: the self-contained Triton kernel "
            "supports groups=1 / dilation=1 only"
        )
    return _triton_conv_transpose2d(input, weight, stride, padding, output_padding)


def _conv_transpose2d_strided(
    input,
    weight,
    stride,
    padding,
    output_padding,
    groups,
    dilation,
):
    """Transposed conv with stride > 1 via an upsampled input + the vendor's
    reliable stride-1 binding (batch toolchain only).

    The vendor ``conv2d_transpose_fusion_v2`` binding is unreliable for
    stride > 1 on this backend (fp16 GEMM rounding exceeds the accuracy
    tolerance, and some shapes crash the launch with status 719), so the
    stride-2 output is reconstructed exactly: inserting (stride-1) zero rows
    and columns between the input samples turns the stride-2 transpose conv
    into a stride-1 transpose conv on the upsampled tensor, and the
    output_padding rows are handled by the borrow identity
    ``conv_transpose(s, p, op) == conv_transpose(s, p-op, 0)[op:]`` when
    ``p >= op`` (the op rows carry real gradient there), or by zero-fill when
    ``p < op`` (no tap reaches the op rows).  fp16 rides an fp32 computation
    (host cast, single rounding on the way out) so the result stays within
    the accuracy tolerance.
    """
    n, c, hin, win = input.shape
    _, cout, kh, kw = weight.shape
    sh, sw = stride
    ph, pw = padding
    hop, wop = output_padding
    if hop == 0 and wop == 0:
        # No output_padding: the vendor stride-2 binding is exact for fp32 and
        # only the fp16 GEMM accumulation needs widening; take the direct
        # vendor call (fp16 rides a host fp32 computation, single rounding on
        # the way out) instead of the upsampled-input reconstruction, which is
        # several times slower on these small shapes.
        orig_dtype = input.dtype
        if orig_dtype == torch.float16:
            out = _conv_transpose2d_kunlunxin(
                input.float(),
                weight.float(),
                None,
                stride=stride,
                padding=padding,
                output_padding=(0, 0),
                groups=groups,
                dilation=dilation,
            )
            return out.to(orig_dtype).contiguous()
        return _conv_transpose2d_kunlunxin(
            input,
            weight,
            None,
            stride=stride,
            padding=padding,
            output_padding=(0, 0),
            groups=groups,
            dilation=dilation,
        )
    hup = (hin - 1) * sh + 1
    wup = (win - 1) * sw + 1
    x_up = torch.zeros(n, c, hup, wup, dtype=input.dtype, device=input.device)
    x_up[:, :, ::sh, ::sw] = input
    hout = (hin - 1) * sh - 2 * ph + (kh - 1) + hop + 1
    wout = (win - 1) * sw - 2 * pw + (kw - 1) + wop + 1

    orig_dtype = input.dtype
    work = torch.float32 if orig_dtype == torch.float16 else orig_dtype
    xw = x_up.to(work)
    ww = weight.to(work)

    if ph >= hop and pw >= wop:
        y = _conv_transpose2d_kunlunxin(
            xw,
            ww,
            None,
            stride=1,
            padding=(ph - hop, pw - wop),
            output_padding=0,
            groups=groups,
            dilation=dilation,
        )
        y = y[..., hop : hop + hout, wop : wop + wout]
    elif ph == 0 and pw == 0:
        # padding == 0: the output_padding strip carries no taps and is zero.
        y = _conv_transpose2d_kunlunxin(
            xw,
            ww,
            None,
            stride=1,
            padding=(ph, pw),
            output_padding=0,
            groups=groups,
            dilation=dilation,
        )
        out = torch.zeros(n, cout, hout, wout, dtype=work, device=input.device)
        out[..., : hout - hop, : wout - wop] = y
        y = out
    else:
        # padding > 0 with padding < output_padding: the strip carries real
        # taps, which the upsampled-input reconstruction cannot produce (the
        # borrow identity needs p >= op); fall back to the self-contained
        # Triton kernel, correct on this toolchain too.
        return _triton_conv_transpose2d(input, weight, stride, padding, output_padding)
    return y.to(orig_dtype).contiguous()


class CudnnConvolutionTranspose(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input,
        weight,
        padding,
        output_padding,
        stride,
        dilation,
        groups,
        benchmark,
        deterministic,
        allow_tf32,
    ):
        logger.debug("GEMS_KUNLUNXIN CUDNN_CONV_TRANSPOSE")
        assert weight.ndim == 4, "Weights must be 4D for conv_transpose2d"
        assert input.ndim == 4, "Input must be 4D for conv_transpose2d"

        stride_h, stride_w = _pair(stride)
        padding_h, padding_w = _pair(padding)
        output_padding_h, output_padding_w = _pair(output_padding)
        dilation_h, dilation_w = _pair(dilation)

        in_n, in_c, input_height, input_width = input.shape
        # Transpose-conv weight layout is (in_c, out_c/groups, kH, kW).
        w_in_c, out_c_per_group, weight_height, weight_width = weight.shape
        assert (
            w_in_c == in_c
        ), f"Incompatible input channels {in_c} and weight in-channels {w_in_c}"
        assert (
            in_c % groups == 0
        ), f"Input channels {in_c} not divisible by groups {groups}"

        # Composed reuse of this backend's conv_transpose2d on the batch
        # toolchain, or the self-contained Triton kernel on the CI toolchain.
        output = _compute_output(
            input,
            weight,
            (padding_h, padding_w),
            (output_padding_h, output_padding_w),
            (stride_h, stride_w),
            (dilation_h, dilation_w),
            groups,
        )

        ctx.save_for_backward(input, weight)
        ctx.stride = (stride_h, stride_w)
        ctx.padding = (padding_h, padding_w)
        ctx.output_padding = (output_padding_h, output_padding_w)
        ctx.dilation = (dilation_h, dilation_w)
        ctx.groups = groups

        return output

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_KUNLUNXIN CUDNN_CONV_TRANSPOSE_VJP")
        input, weight = ctx.saved_tensors

        stride = ctx.stride
        padding = ctx.padding
        output_padding = ctx.output_padding
        dilation = ctx.dilation
        groups = ctx.groups

        # Transpose convolution is the adjoint of a plain convolution that uses
        # the same weight W (layout (in_c, out_c/groups, kH, kW)):
        #     conv_transpose2d(x, W) == conv2d^T(x, W)
        # so its input-grad is a plain conv2d and its weight-grad is torch's own
        # conv2d weight-grad with input and grad_output swapped.
        #
        # output_padding extends the output by a strip on the bottom/right. When
        # output_padding < stride the conv2d below already absorbs it (its stride
        # floor maps the extended output back to the input size), and the strip
        # carries real gradient, so it must NOT be cropped. When
        # output_padding >= stride (only reachable when dilation > stride, e.g.
        # stride=1/dilation=2/output_padding=1) the strip falls outside every
        # input position, carries no gradient, and would otherwise cause a size
        # mismatch, so crop it off grad_output before the adjoint.
        op_h, op_w = output_padding
        stride_h, stride_w = stride
        crop_h = op_h if op_h >= stride_h else 0
        crop_w = op_w if op_w >= stride_w else 0
        if crop_h:
            grad_output = grad_output[..., : grad_output.shape[-2] - crop_h, :]
        if crop_w:
            grad_output = grad_output[..., : grad_output.shape[-1] - crop_w]

        grad_input = flag_gems.conv2d(
            grad_output,
            weight,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )

        grad_weight = torch.nn.grad.conv2d_weight(
            grad_output,
            weight.shape,
            input,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )

        return (
            grad_input,
            grad_weight,
            None,  # padding
            None,  # output_padding
            None,  # stride
            None,  # dilation
            None,  # groups
            None,  # benchmark
            None,  # deterministic
            None,  # allow_tf32
        )


def cudnn_convolution_transpose(
    input: torch.Tensor,
    weight: torch.Tensor,
    padding=None,
    output_padding=None,
    stride=1,
    dilation=1,
    groups=1,
    benchmark=False,
    deterministic=False,
    allow_tf32=True,
):
    # Handle default values
    logger.debug("GEMS_KUNLUNXIN CUDNN_CONVOLUTION_TRANSPOSE")
    padding = _pair(padding)
    output_padding = _pair(output_padding)
    stride = _pair(stride)
    dilation = _pair(dilation)

    # Inference fast path: when no gradient can flow, skip the autograd
    # Function bookkeeping and dispatch straight to the composed FlagGems
    # operator.  The apply() setup/teardown overhead is measurable at the
    # small conv sizes this op runs at.
    if not (torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad)):
        return _compute_output(
            input, weight, padding, output_padding, stride, dilation, groups
        )

    return CudnnConvolutionTranspose.apply(
        input,
        weight,
        padding,
        output_padding,
        stride,
        dilation,
        groups,
        benchmark,
        deterministic,
        allow_tf32,
    )
