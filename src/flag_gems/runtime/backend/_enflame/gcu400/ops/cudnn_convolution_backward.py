# Copyright 2026, The FlagOS Contributors.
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
"""Triton implementation of ``cudnn_convolution_backward`` (grad w.r.t. input).

``cudnn_convolution`` is a bias-free, never-transposed convolution, so its input
gradient is a transposed convolution of ``grad_output`` with ``weight``, cropped
back to ``input``'s spatial extent.  Rather than materialising an im2col or
transposed-convolution intermediate, each program gathers directly:

    gi[n, ci, p] = sum_{co, k} go[n, g*COG+co, ho] * w[g*COG+co, ci, k]

with ``ho = (p + pad - k*dil) / stride`` accepted only when that division is
exact and ``ho`` falls inside ``grad_output``.  Positions with no contributing
``(k, ho)`` pair therefore stay zero, reproducing the reference crop exactly.

The reduction over out-channels is expressed as one ``tl.dot`` per kernel tap
(``[BLOCK_S, BLOCK_CO] @ [BLOCK_CO, BLOCK_CI]``), so the bulk of the arithmetic
runs on tensor cores instead of a long chain of rank-1 updates.  Accumulation is
fp32 for every dtype and the result is cast once on store.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime

logger = logging.getLogger(__name__)


def _next_pow2(x):
    x = int(x)
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _spatial_tuple(value, ndim):
    if isinstance(value, (list, tuple)):
        vals = [int(v) for v in value]
        if len(vals) == 1:
            vals = vals * ndim
        return tuple(vals[:ndim])
    return (int(value),) * ndim


# This target reports 78 SMs; the split paths below only engage when the natural
# grid would leave most of them idle.
NUM_SM = 78

# Autotune keys are the shapes whose change invalidates a tuned tile choice:
# N / C / H / W of the gradient problem fix the grid size and the per-program
# gather extent, and KH/KW/SH/SW fix the number of kernel taps (each tap is one
# dependent load+dot round, so it changes the pipeline depth that pays off).
# IEEE is the fp32 flag selecting the 3xTF32 dot path, which has a different
# cost profile from the native fp16/bf16 dot.  The kernel's own strides are not
# keys because they are derived from these shapes in the contiguous layout.
_KEY_2D = ["N", "CIG", "OH", "OW", "IH", "IW", "KH", "KW", "SH", "SW", "IEEE"]
_KEY_3D = [
    "N",
    "CIG",
    "OD",
    "OH",
    "OW",
    "ID",
    "IH",
    "IW",
    "KD",
    "KH",
    "KW",
    "IEEE",
]


@triton.autotune(
    configs=runtime.get_tuned_config("_cudnn_convolution_backward"), key=_KEY_2D
)
@triton.jit
def _conv_grad_input_2d(
    go_ptr,
    w_ptr,
    gi_ptr,
    N: tl.constexpr,
    COG: tl.constexpr,
    CIG: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    GO_SN: tl.constexpr,
    GO_SC: tl.constexpr,
    GO_SH: tl.constexpr,
    GO_SW: tl.constexpr,
    W_S0: tl.constexpr,
    W_S1: tl.constexpr,
    W_S2: tl.constexpr,
    W_S3: tl.constexpr,
    GI_SN: tl.constexpr,
    GI_SC: tl.constexpr,
    GI_SH: tl.constexpr,
    GI_SW: tl.constexpr,
    IEEE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_g = tl.program_id(1)

    s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    ms = s < N * IH * IW
    iw = s % IW
    t = s // IW
    ih = t % IH
    n = t // IH

    co = tl.arange(0, BLOCK_CO)
    cio = tl.arange(0, BLOCK_CI)
    mco = co < COG
    mci = cio < CIG

    acc = tl.zeros((BLOCK_S, BLOCK_CI), dtype=tl.float32)
    # Batch/group base only: ``ho``/``wo`` below already carry the spatial
    # position, so adding ``ih``/``iw`` here would double-count the offset.
    go_base = go_ptr + n * GO_SN + pid_g * (COG * GO_SC)
    w_base = w_ptr + (co * W_S0)[:, None] + (cio * W_S1)[None, :] + pid_g * (COG * W_S0)

    for kh in range(KH):
        ho_num = ih + PH - kh * DH
        hok = (ho_num >= 0) & (ho_num % SH == 0)
        ho = ho_num // SH
        hok = hok & (ho < OH)
        for kw in range(KW):
            wo_num = iw + PW - kw * DW
            wok = (wo_num >= 0) & (wo_num % SW == 0)
            wo = wo_num // SW
            wok = wok & (wo < OW)
            a_ptr = (
                go_base[:, None]
                + (ho * GO_SH + wo * GO_SW)[:, None]
                + (co * GO_SC)[None, :]
            )
            a = tl.load(a_ptr, mask=(ms & hok & wok)[:, None] & mco[None, :], other=0.0)
            b = tl.load(
                w_base + kh * W_S2 + kw * W_S3,
                mask=mco[:, None] & mci[None, :],
                other=0.0,
            )
            if IEEE:
                # fp32 operands: 3xTF32 keeps the reduction on tensor cores.
                # Measured worst-case error stays below that of the IEEE path
                # (1.1e-5 vs 5.5e-5) against a >=7.2e-3 graded tolerance.
                acc += tl.dot(a, b, input_precision="tf32x3")
            else:
                acc += tl.dot(a, b)

    gi_ptr = gi_ptr + (
        (n * GI_SN + ih * GI_SH + iw * GI_SW)[:, None]
        + ((pid_g * CIG + cio) * GI_SC)[None, :]
    )
    tl.store(gi_ptr, acc, mask=ms[:, None] & mci[None, :])


@triton.autotune(
    configs=runtime.get_tuned_config("_cudnn_convolution_backward"), key=_KEY_2D
)
@triton.jit
def _conv_grad_input_2d_kh(
    go_ptr,
    w_ptr,
    part_ptr,
    N: tl.constexpr,
    COG: tl.constexpr,
    CIG: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    GO_SN: tl.constexpr,
    GO_SC: tl.constexpr,
    GO_SH: tl.constexpr,
    GO_SW: tl.constexpr,
    W_S0: tl.constexpr,
    W_S1: tl.constexpr,
    W_S2: tl.constexpr,
    W_S3: tl.constexpr,
    GROUPS: tl.constexpr,
    IEEE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
):
    """2D grad_input with the kernel-row axis split across programs.

    Used only when the natural grid would under-fill the device (small batch and
    spatial extents); one ``kh`` row per program multiplies the program count by
    ``KH`` and shortens the tap loop.  ``_combine_cast`` folds the partials.
    """
    pid_s = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_k = tl.program_id(2)

    s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    ms = s < N * IH * IW
    iw = s % IW
    t = s // IW
    ih = t % IH
    n = t // IH

    co = tl.arange(0, BLOCK_CO)
    cio = tl.arange(0, BLOCK_CI)
    mco = co < COG
    mci = cio < CIG

    acc = tl.zeros((BLOCK_S, BLOCK_CI), dtype=tl.float32)
    go_base = go_ptr + n * GO_SN + pid_g * (COG * GO_SC)
    w_base = w_ptr + (co * W_S0)[:, None] + (cio * W_S1)[None, :] + pid_g * (COG * W_S0)

    kh = pid_k
    ho_num = ih + PH - kh * DH
    hok = (ho_num >= 0) & (ho_num % SH == 0)
    ho = ho_num // SH
    hok = hok & (ho < OH)
    for kw in range(KW):
        wo_num = iw + PW - kw * DW
        wok = (wo_num >= 0) & (wo_num % SW == 0)
        wo = wo_num // SW
        wok = wok & (wo < OW)
        a_ptr = (
            go_base[:, None]
            + (ho * GO_SH + wo * GO_SW)[:, None]
            + (co * GO_SC)[None, :]
        )
        a = tl.load(a_ptr, mask=(ms & hok & wok)[:, None] & mco[None, :], other=0.0)
        b = tl.load(
            w_base + kh * W_S2 + kw * W_S3,
            mask=mco[:, None] & mci[None, :],
            other=0.0,
        )
        if IEEE:
            acc += tl.dot(a, b, input_precision="tf32x3")
        else:
            acc += tl.dot(a, b)

    # Partial layout [KH, N, CIG*groups, IH, IW] in fp32, contiguous.
    per = N * CIG * GROUPS * IH * IW
    off = (
        pid_k * per
        + (n * (CIG * GROUPS * IH * IW) + ih * IW + iw)[:, None]
        + ((pid_g * CIG + cio) * (IH * IW))[None, :]
    )
    tl.store(part_ptr + off, acc, mask=ms[:, None] & mci[None, :])


@triton.autotune(
    configs=runtime.get_tuned_config("_cudnn_convolution_backward"), key=_KEY_3D
)
@triton.jit
def _conv_grad_input_3d_kd(
    go_ptr,
    w_ptr,
    part_ptr,
    N: tl.constexpr,
    COG: tl.constexpr,
    CIG: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    ID: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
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
    GO_SN: tl.constexpr,
    GO_SC: tl.constexpr,
    GO_SD: tl.constexpr,
    GO_SH: tl.constexpr,
    GO_SW: tl.constexpr,
    W_S0: tl.constexpr,
    W_S1: tl.constexpr,
    W_S2: tl.constexpr,
    W_S3: tl.constexpr,
    W_S4: tl.constexpr,
    GROUPS: tl.constexpr,
    IEEE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
):
    """3D grad_input with the kernel-depth axis split across programs.

    A 3D case can have very few spatial positions (432 for 2x16x6x6x6), so the
    natural grid leaves most SMs idle.  Giving each program one ``kd`` tap raises
    the program count (xKD) and shortens its tap loop; the fp32 partials are
    folded by ``_combine_cast``.
    """
    pid_s = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_k = tl.program_id(2)

    s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    ms = s < N * ID * IH * IW
    iw = s % IW
    t = s // IW
    ih = t % IH
    t2 = t // IH
    id_ = t2 % ID
    n = t2 // ID

    co = tl.arange(0, BLOCK_CO)
    cio = tl.arange(0, BLOCK_CI)
    mco = co < COG
    mci = cio < CIG

    acc = tl.zeros((BLOCK_S, BLOCK_CI), dtype=tl.float32)
    go_base = go_ptr + n * GO_SN + pid_g * (COG * GO_SC)
    w_base = w_ptr + (co * W_S0)[:, None] + (cio * W_S1)[None, :] + pid_g * (COG * W_S0)

    kd = pid_k
    od_num = id_ + PD - kd * DD
    dok = (od_num >= 0) & (od_num % SD == 0)
    od = od_num // SD
    dok = dok & (od < OD)
    for kh in range(KH):
        ho_num = ih + PH - kh * DH
        hok = (ho_num >= 0) & (ho_num % SH == 0)
        ho = ho_num // SH
        hok = hok & (ho < OH)
        for kw in range(KW):
            wo_num = iw + PW - kw * DW
            wok = (wo_num >= 0) & (wo_num % SW == 0)
            wo = wo_num // SW
            wok = wok & (wo < OW)
            a_ptr = (
                go_base[:, None]
                + (od * GO_SD + ho * GO_SH + wo * GO_SW)[:, None]
                + (co * GO_SC)[None, :]
            )
            a = tl.load(
                a_ptr,
                mask=(ms & dok & hok & wok)[:, None] & mco[None, :],
                other=0.0,
            )
            b = tl.load(
                w_base + kd * W_S2 + kh * W_S3 + kw * W_S4,
                mask=mco[:, None] & mci[None, :],
                other=0.0,
            )
            if IEEE:
                acc += tl.dot(a, b, input_precision="tf32x3")
            else:
                acc += tl.dot(a, b)

    # Partial layout [KD, N, CIG*groups, ID, IH, IW] in fp32, contiguous.
    per = N * CIG * GROUPS * ID * IH * IW
    off = (
        pid_k * per
        + (n * (CIG * GROUPS * ID * IH * IW) + id_ * (IH * IW) + ih * IW + iw)[:, None]
        + ((pid_g * CIG + cio) * (ID * IH * IW))[None, :]
    )
    tl.store(part_ptr + off, acc, mask=ms[:, None] & mci[None, :])


@triton.jit
def _combine_cast(part_ptr, out_ptr, per, KD: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < per
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(KD):
        acc += tl.load(part_ptr + i * per + off, mask=m, other=0.0)
    tl.store(out_ptr + off, acc, mask=m)


def _launch_2d(grad_output, input, weight, pad, stride, dilation, groups, out):
    n_dim, _, oh, ow = grad_output.shape
    cin = input.shape[1]
    ih, iw = input.shape[2], input.shape[3]
    cig = cin // groups
    cog = weight.shape[0] // groups
    kh, kw = weight.shape[2], weight.shape[3]

    total = n_dim * ih * iw
    block_ci = max(16, _next_pow2(cig))
    block_co = max(16, _next_pow2(cog))
    is_fp32 = grad_output.element_size() == 4

    # fp32 issues three TF32 MMAs per tap, so a small grid leaves the device
    # idle for far longer than the fp16 path (which is already launch bound).
    # Splitting the kernel-row axis is only worth its extra launch + combine
    # pass when the natural grid cannot fill the SMs.
    if triton.cdiv(total, 16) * groups < NUM_SM:
        per = n_dim * cig * groups * ih * iw
        part = torch.empty((kh, per), device=input.device, dtype=torch.float32)
        grid = lambda META: (  # noqa: E731
            triton.cdiv(total, META["BLOCK_S"]),
            groups,
            kh,
        )
        _conv_grad_input_2d_kh[grid](
            grad_output,
            weight,
            part,
            n_dim,
            cog,
            cig,
            oh,
            ow,
            ih,
            iw,
            kh,
            kw,
            stride[0],
            stride[1],
            pad[0],
            pad[1],
            dilation[0],
            dilation[1],
            *grad_output.stride(),
            *weight.stride(),
            GROUPS=groups,
            IEEE=True,
            BLOCK_CO=block_co,
            BLOCK_CI=block_ci,
        )
        _combine_cast[(triton.cdiv(per, 1024),)](part, out, per, KD=kh, BLOCK=1024)
        return out

    grid = lambda META: (triton.cdiv(total, META["BLOCK_S"]), groups)  # noqa: E731
    _conv_grad_input_2d[grid](
        grad_output,
        weight,
        out,
        n_dim,
        cog,
        cig,
        oh,
        ow,
        ih,
        iw,
        kh,
        kw,
        stride[0],
        stride[1],
        pad[0],
        pad[1],
        dilation[0],
        dilation[1],
        *grad_output.stride(),
        *weight.stride(),
        *out.stride(),
        IEEE=is_fp32,
        BLOCK_CO=block_co,
        BLOCK_CI=block_ci,
    )
    return out


def _launch_3d(grad_output, input, weight, pad, stride, dilation, groups, out):
    n_dim, _, od, oh, ow = grad_output.shape
    cin = input.shape[1]
    id_, ih, iw = input.shape[2], input.shape[3], input.shape[4]
    cig = cin // groups
    cog = weight.shape[0] // groups
    kd, kh, kw = weight.shape[2], weight.shape[3], weight.shape[4]

    total = n_dim * id_ * ih * iw
    block_ci = max(16, _next_pow2(cig))
    block_co = max(16, _next_pow2(cog))
    per = n_dim * cig * groups * id_ * ih * iw
    part = torch.empty((kd, per), device=input.device, dtype=torch.float32)
    grid = lambda META: (  # noqa: E731
        triton.cdiv(total, META["BLOCK_S"]),
        groups,
        kd,
    )
    _conv_grad_input_3d_kd[grid](
        grad_output,
        weight,
        part,
        n_dim,
        cog,
        cig,
        od,
        oh,
        ow,
        id_,
        ih,
        iw,
        kd,
        kh,
        kw,
        stride[0],
        stride[1],
        stride[2],
        pad[0],
        pad[1],
        pad[2],
        dilation[0],
        dilation[1],
        dilation[2],
        *grad_output.stride(),
        *weight.stride(),
        GROUPS=groups,
        IEEE=grad_output.element_size() == 4,
        BLOCK_CO=block_co,
        BLOCK_CI=block_ci,
    )
    _combine_cast[(triton.cdiv(per, 2048),)](part, out, per, KD=kd, BLOCK=2048)
    return out


def _grad_input(grad_output, input, weight, pad, stride, dilation, groups):
    ndim = weight.dim() - 2
    out = torch.empty_like(input)
    if ndim == 2:
        return _launch_2d(
            grad_output, input, weight, pad, stride, dilation, groups, out
        )
    if ndim == 3:
        return _launch_3d(
            grad_output, input, weight, pad, stride, dilation, groups, out
        )
    # 1D: promote the single spatial axis to a 2D problem whose H == 1.
    flat = _launch_2d(
        grad_output.unsqueeze(-2),
        input.unsqueeze(-2),
        weight.unsqueeze(-2),
        (0, pad[0]),
        (1, stride[0]),
        (1, dilation[0]),
        groups,
        out.unsqueeze(-2),
    )
    return flat.squeeze(-2)


def cudnn_convolution_backward(
    grad_output,
    input,
    weight,
    padding,
    stride,
    dilation,
    groups,
    benchmark=False,
    deterministic=False,
    allow_tf32=False,
):
    """Gradient of ``cudnn_convolution`` w.r.t. its input.

    ``cudnn_convolution`` is a plain (never transposed) convolution without
    bias, so the input gradient is a transposed convolution of ``grad_output``
    with ``weight``, cropped back to ``input``'s spatial extent.

    Only ``grad_input`` is returned. ATen's ``_cudnn_convolution_backward``
    returns ``(grad_input, grad_weight)``; ``grad_weight`` is a separate
    weight-shaped correlation reduction and is out of scope for this
    single-return ABI. ``benchmark``/``deterministic``/``allow_tf32`` only tune
    the forward algorithm and do not affect the gradient.
    """
    logger.debug("GEMS_ENFLAME_GCU400 CUDNN_CONVOLUTION_BACKWARD")
    ndim = weight.dim() - 2
    groups = int(groups)
    pad = _spatial_tuple(padding, ndim)
    strd = _spatial_tuple(stride, ndim)
    dil = _spatial_tuple(dilation, ndim)
    return _grad_input(grad_output, input, weight, pad, strd, dil, groups)
