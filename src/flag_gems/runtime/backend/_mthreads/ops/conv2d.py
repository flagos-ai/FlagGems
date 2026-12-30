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
import os
import weakref

import torch
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except (ImportError, AttributeError):
    TensorDescriptor = None
from flag_gems import runtime
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
_HAS_STABLE_TENSOR_DESCRIPTOR = (
    TensorDescriptor is not None
    and hasattr(tl, "load_tensor_descriptor")
    and hasattr(tl, "store_tensor_descriptor")
)
_TME_3X3_BLOCK_M = 128
_TME_3X3_BLOCK_K = 64
_TME_3X3_BLOCK_N = 32
_TME_3X3_VALID_BLOCK_M64 = 64
_TME_3X3_VALID_BLOCK_M32 = 32
_TME_3X3_VALID_TME_WIDTH = 96
_WEIGHT_PREPACK_MIN_M = 32768
_INTERIOR_FASTPATH_MIN_FRACTION = 0.80
_CL_CONVERT_MIN_M = 262144
_CL_CONVERT_MIN_CI = 32
_CL_CONVERT_MIN_KERNEL_AREA = 25
_FUSED_PAD_CL_BLOCK_HW = 32
_FUSED_PAD_CL_BLOCK_C = 64
_POWER2_3X3_MIN_M = 262144
_3X3_FUSED_CL_MIN_M = 262144
_WEIGHT_PREPACK_CACHE = {}


# Experimental V2: default only for the large, still-slow 5x5 CI32/CO64
# half-precision family. Set to 0 before starting Python to run exact V1.
_FLATTEN_K_5X5_MIN_M = 262144
_FLATTEN_K_5X5_ENABLED = (
    os.environ.get("FLAG_GEMS_MTHREADS_CONV2D_FLATTEN_K", "1") != "0"
)

# V3 is independent of the large-shape V2 switch. Disable to recover V2.
_SMALL_5X5_ENABLED = os.environ.get("FLAG_GEMS_MTHREADS_CONV2D_SMALL_5X5", "1") != "0"


# V4 is independent of the V2/V3 switches. Disable to recover V3 dispatch.
_FLATTEN_K_4X4_ENABLED = (
    os.environ.get("FLAG_GEMS_MTHREADS_CONV2D_4X4_FLATTEN_K", "1") != "0"
)
# Larger operand tiles can stress the MUSA compiler; opt in separately.
_FLATTEN_K_4X4_EXPERIMENTAL_K256 = (
    os.environ.get("FLAG_GEMS_MTHREADS_CONV2D_4X4_K256", "0") == "1"
)


# V5: do not change the convolution dispatch or existing padding policy.
# Disable before importing flag_gems to recover the exact V4 conversion.
_FUSED_PAD_CL_V5_ENABLED = (
    os.environ.get("FLAG_GEMS_MTHREADS_CONV2D_LAYOUT_V5", "1") != "0"
)
_FUSED_PAD_CL_V5_TRANSPOSE = (
    os.environ.get("FLAG_GEMS_MTHREADS_CONV2D_LAYOUT_TRANSPOSE", "1") != "0"
)
_FUSED_PAD_CL_V5_EXPERIMENTAL = (
    os.environ.get("FLAG_GEMS_MTHREADS_CONV2D_LAYOUT_EXPERIMENTAL", "0") == "1"
)
_FUSED_PAD_CL_V5_MIN_HW = 262144

# V6 switches are independent; the profitable grouped s2 path stays on V5.
_SMALL_3X3_ENABLED = os.environ.get("FLAG_GEMS_MTHREADS_CONV2D_SMALL_3X3", "1") != "0"
_GROUP_3X3_ENABLED = os.environ.get("FLAG_GEMS_MTHREADS_CONV2D_GROUP_3X3", "1") != "0"


def conv2d_output_size(in_size, kernel_size, stride, padding, dilation):
    return (in_size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


@libentry()
@triton.jit
def _nchw_to_channels_last_pad_kernel(
    x_ptr,
    y_ptr,
    batch,
    channels,
    in_h,
    in_w,
    padded_h,
    padded_w,
    pad_h,
    pad_w,
    x_stride_n,
    x_stride_c,
    x_stride_h,
    x_stride_w,
    y_stride_n,
    y_stride_c,
    y_stride_h,
    y_stride_w,
    BLOCK_HW: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    flat_hw = tl.program_id(0) * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = flat_hw < batch * padded_h * padded_w
    hw_per_batch = padded_h * padded_w
    n = flat_hw // hw_per_batch
    rem = flat_hw - n * hw_per_batch
    ph = rem // padded_w
    pw = rem - ph * padded_w
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < channels
    ih = ph - pad_h
    iw = pw - pad_w
    inside = hw_mask & (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
    x_ptrs = (
        x_ptr
        + n[:, None] * x_stride_n
        + c[None, :] * x_stride_c
        + ih[:, None] * x_stride_h
        + iw[:, None] * x_stride_w
    )
    y_ptrs = (
        y_ptr
        + n[:, None] * y_stride_n
        + c[None, :] * y_stride_c
        + ph[:, None] * y_stride_h
        + pw[:, None] * y_stride_w
    )
    value = tl.load(x_ptrs, mask=inside[:, None] & c_mask[None, :], other=0.0)
    tl.store(y_ptrs, value, mask=hw_mask[:, None] & c_mask[None, :])


# MTHREADS_CONV2D_V5: no change to the original conversion kernel above.
# Include the original 32x64 tile as a control. The new kernel specializes
# geometry and assumes standard contiguous NCHW / physical NHWC buffers.
# LOAD_TRANSPOSE=True explicitly loads [C, HW] then transposes to [HW, C].
_FUSED_PAD_CL_V5_CONFIGS = [
    triton.Config(
        {"BLOCK_HW": hw, "BLOCK_C": bc, "LOAD_TRANSPOSE": False},
        num_warps=4,
        num_stages=1,
    )
    for hw, bc in [
        (32, 64),
        (32, 32),
        (64, 32),
        (128, 32),
        (64, 64),
        (64, 16),
        (128, 16),
    ]
]
if _FUSED_PAD_CL_V5_TRANSPOSE:
    _FUSED_PAD_CL_V5_CONFIGS.extend(
        triton.Config(
            {"BLOCK_HW": hw, "BLOCK_C": bc, "LOAD_TRANSPOSE": True},
            num_warps=4,
            num_stages=1,
        )
        for hw, bc in [(32, 32), (64, 32), (128, 32), (64, 64)]
    )
# Keep larger warp-count candidates opt-in until validated on MUSA.
if _FUSED_PAD_CL_V5_EXPERIMENTAL:
    _FUSED_PAD_CL_V5_CONFIGS.extend(
        triton.Config(
            {"BLOCK_HW": hw, "BLOCK_C": bc, "LOAD_TRANSPOSE": False},
            num_warps=8,
            num_stages=1,
        )
        for hw, bc in [(128, 32), (64, 64)]
    )


@libentry()
@triton.autotune(
    configs=_FUSED_PAD_CL_V5_CONFIGS,
    key=["B", "C", "IH", "IW", "PH", "PW", "PAD_H", "PAD_W"],
)
@triton.jit
def _nchw_to_channels_last_pad_v5_kernel(
    x_ptr,
    y_ptr,
    B: tl.constexpr,
    C: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    PAD_H: tl.constexpr,
    PAD_W: tl.constexpr,
    BLOCK_HW: tl.constexpr,
    BLOCK_C: tl.constexpr,
    LOAD_TRANSPOSE: tl.constexpr,
):
    # PH/PW denote the padded dimensions, not the padding amounts.
    # Flatten across batches; only the very last spatial tile can be short.
    TOTAL_HW: tl.constexpr = B * PH * PW
    EVEN_HW: tl.constexpr = TOTAL_HW % BLOCK_HW == 0
    EVEN_C: tl.constexpr = C % BLOCK_C == 0
    hw = tl.program_id(0) * BLOCK_HW + tl.arange(0, BLOCK_HW)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    n = hw // (PH * PW)
    rem = hw - n * (PH * PW)
    if PAD_H == 0 and PAD_W == 0:
        # Also valid for direct unpadded use of this helper; forward's
        # existing no-padding branch is intentionally unchanged in V5.
        spatial = rem
        inside = hw < TOTAL_HW
    else:
        ph = rem // PW
        pw = rem - ph * PW
        ih = ph - PAD_H
        iw = pw - PAD_W
        spatial = ih * IW + iw
        inside = (ih >= 0) & (ih < IH) & (iw >= 0) & (iw < IW)
        if not EVEN_HW:
            inside = inside & (hw < TOTAL_HW)

    x_base = n * (C * IH * IW) + spatial
    x_channel = c * (IH * IW)
    # In both variants, padded input positions are zero-filled by tl.load.
    # Do not mask those positions on the output store: every output must
    # be initialized, including the halo.
    if LOAD_TRANSPOSE:
        xp = x_ptr + x_channel[:, None] + x_base[None, :]
        if EVEN_C:
            if PAD_H == 0 and PAD_W == 0 and EVEN_HW:
                value_chw = tl.load(xp)
            else:
                value_chw = tl.load(xp, mask=inside[None, :], other=0.0)
        else:
            value_chw = tl.load(xp, mask=(c < C)[:, None] & inside[None, :], other=0.0)
        value = tl.trans(value_chw)
    else:
        xp = x_ptr + x_base[:, None] + x_channel[None, :]
        if EVEN_C:
            if PAD_H == 0 and PAD_W == 0 and EVEN_HW:
                value = tl.load(xp)
            else:
                value = tl.load(xp, mask=inside[:, None], other=0.0)
        else:
            value = tl.load(xp, mask=inside[:, None] & (c < C)[None, :], other=0.0)

    # Physical NHWC: hw already includes the batch index.
    yp = y_ptr + hw[:, None] * C + c[None, :]
    if EVEN_HW and EVEN_C:
        tl.store(yp, value)
    elif EVEN_HW:
        tl.store(yp, value, mask=(c < C)[None, :])
    elif EVEN_C:
        tl.store(yp, value, mask=(hw < TOTAL_HW)[:, None])
    else:
        tl.store(yp, value, mask=(hw < TOTAL_HW)[:, None] & (c < C)[None, :])


_FORWARD_AUTOTUNE_KEY = [
    "batch",
    "channels_per_group",
    "in_h",
    "in_w",
    "out_channels",
    "out_h",
    "out_w",
    "kernel_h",
    "kernel_w",
    "stride_h",
    "stride_w",
    "pad_h",
    "pad_w",
    "groups",
]
# MTHREADS_CONV2D_V1: retain upstream configs; add modest M*N tiles only.
_FORWARD_PACKED_AUTOTUNE_CONFIGS = list(runtime.get_tuned_config("conv2d_forward"))
for _bm, _bn, _bk in [
    (32, 64, 16),
    (32, 64, 32),
    (64, 16, 32),
    (64, 32, 32),
    (128, 16, 32),
    (32, 16, 64),
    (32, 32, 64),
    (64, 16, 64),
]:
    _kwargs = {"BLOCK_NI_HO_WO": _bm, "BLOCK_CO": _bn, "BLOCK_CI": _bk}
    if not any(
        c.kwargs == _kwargs and c.num_warps == 4 and c.num_stages == 1
        for c in _FORWARD_PACKED_AUTOTUNE_CONFIGS
    ):
        _FORWARD_PACKED_AUTOTUNE_CONFIGS.append(
            triton.Config(_kwargs, num_warps=4, num_stages=1)
        )
# Region shape and bias can affect the best configuration.
_FORWARD_PACKED_REGION_KEY = _FORWARD_AUTOTUNE_KEY + [
    "region_h",
    "region_w",
    "HAS_BIAS",
]


@triton.jit
def _conv2d_forward_impl(
    x_ptr,
    w_ptr,
    y_ptr,
    bias_ptr,
    batch,
    in_h,
    in_w,
    out_channels,
    out_h,
    out_w,
    x_stride_n,
    x_stride_c,
    x_stride_h,
    x_stride_w,
    w_stride_o,
    w_stride_i,
    w_stride_h,
    w_stride_w,
    y_stride_n,
    y_stride_c,
    y_stride_h,
    y_stride_w,
    channels_per_group: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    groups: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_g = tl.program_id(2)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    no = m // out_w
    n = no // out_h
    oh = no - n * out_h
    ow = m - no * out_w
    out_per_group = out_channels // groups
    co = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    global_co = pid_g * out_per_group + co
    x_base = x_ptr + (n * x_stride_n + pid_g * channels_per_group * x_stride_c)[:, None]
    w_base = w_ptr + (global_co * w_stride_o)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_blocks: tl.constexpr = (channels_per_group + BLOCK_K - 1) // BLOCK_K
    for r in range(kernel_h * kernel_w * k_blocks):
        kb = r % k_blocks
        hw = r // k_blocks
        kh = hw // kernel_w
        kw = hw - kh * kernel_w
        ci = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        ih = oh * stride_h + kh * dilation_h - pad_h
        iw = ow * stride_w + kw * dilation_w - pad_w
        x_tile_ptrs = (
            x_base
            + ci[None, :] * x_stride_c
            + ih[:, None] * x_stride_h
            + iw[:, None] * x_stride_w
        )
        w_tile_ptrs = (
            w_base + ci[:, None] * w_stride_i + kh * w_stride_h + kw * w_stride_w
        )
        spatial_mask = (n < batch) & (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
        x_tile = tl.load(
            x_tile_ptrs,
            mask=spatial_mask[:, None] & (ci < channels_per_group)[None, :],
            other=0.0,
        )
        w_tile = tl.load(
            w_tile_ptrs,
            mask=(ci < channels_per_group)[:, None] & (co < out_per_group)[None, :],
            other=0.0,
        )
        acc += tl.dot(x_tile, w_tile, allow_tf32=False)

    if HAS_BIAS:
        b = tl.load(bias_ptr + global_co, mask=co < out_per_group, other=0.0).to(
            tl.float32
        )
        acc += b[None, :]
    y_ptrs = (
        y_ptr
        + n[:, None] * y_stride_n
        + global_co[None, :] * y_stride_c
        + oh[:, None] * y_stride_h
        + ow[:, None] * y_stride_w
    )
    output_mask = n < batch
    tl.store(y_ptrs, acc, mask=output_mask[:, None] & (co < out_per_group)[None, :])


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("conv2d_forward"), key=_FORWARD_AUTOTUNE_KEY
)
@triton.jit
def conv2d_forward_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    bias_ptr,
    batch,
    in_h,
    in_w,
    out_channels,
    out_h,
    out_w,
    x_stride_n,
    x_stride_c,
    x_stride_h,
    x_stride_w,
    w_stride_o,
    w_stride_i,
    w_stride_h,
    w_stride_w,
    y_stride_n,
    y_stride_c,
    y_stride_h,
    y_stride_w,
    channels_per_group: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    groups: tl.constexpr,
    BLOCK_NI_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    _conv2d_forward_impl(
        x_ptr,
        w_ptr,
        y_ptr,
        bias_ptr,
        batch,
        in_h,
        in_w,
        out_channels,
        out_h,
        out_w,
        x_stride_n,
        x_stride_c,
        x_stride_h,
        x_stride_w,
        w_stride_o,
        w_stride_i,
        w_stride_h,
        w_stride_w,
        y_stride_n,
        y_stride_c,
        y_stride_h,
        y_stride_w,
        channels_per_group,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        groups,
        True,
        BLOCK_NI_HO_WO,
        BLOCK_CI,
        BLOCK_CO,
    )


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("conv2d_forward"), key=_FORWARD_AUTOTUNE_KEY
)
@triton.jit
def conv2d_forward_no_bias_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    batch,
    in_h,
    in_w,
    out_channels,
    out_h,
    out_w,
    x_stride_n,
    x_stride_c,
    x_stride_h,
    x_stride_w,
    w_stride_o,
    w_stride_i,
    w_stride_h,
    w_stride_w,
    y_stride_n,
    y_stride_c,
    y_stride_h,
    y_stride_w,
    channels_per_group: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    groups: tl.constexpr,
    BLOCK_NI_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    _conv2d_forward_impl(
        x_ptr,
        w_ptr,
        y_ptr,
        y_ptr,
        batch,
        in_h,
        in_w,
        out_channels,
        out_h,
        out_w,
        x_stride_n,
        x_stride_c,
        x_stride_h,
        x_stride_w,
        w_stride_o,
        w_stride_i,
        w_stride_h,
        w_stride_w,
        y_stride_n,
        y_stride_c,
        y_stride_h,
        y_stride_w,
        channels_per_group,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        groups,
        False,
        BLOCK_NI_HO_WO,
        BLOCK_CI,
        BLOCK_CO,
    )


# Reuse the unpacked kernels with separate launch caches so a patch width
# change doesn't trigger a five-configuration search or affect other shapes.
_patch_forward = libentry()(conv2d_forward_kernel.jit_function)
_patch_forward_no_bias = libentry()(conv2d_forward_no_bias_kernel.jit_function)
_PATCH_CONFIG = dict(
    BLOCK_NI_HO_WO=64, BLOCK_CO=32, BLOCK_CI=16, num_warps=4, num_stages=1
)


@triton.jit
def _conv2d_forward_packed_impl(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    bias_ptr,
    batch,
    in_h,
    in_w,
    out_channels: tl.constexpr,
    out_h,
    out_w,
    x_stride_n,
    x_stride_c,
    x_stride_h,
    x_stride_w,
    pw_stride_h,
    pw_stride_w,
    pw_stride_i,
    pw_stride_o,
    y_stride_n,
    y_stride_c,
    y_stride_h,
    y_stride_w,
    channels_per_group: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    groups: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_g = tl.program_id(2)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    no = m // out_w
    n = no // out_h
    oh = no - n * out_h
    ow = m - no * out_w
    out_per_group: tl.constexpr = out_channels // groups
    co = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    global_co = pid_g * out_per_group + co
    x_base = x_ptr + (n * x_stride_n + pid_g * channels_per_group * x_stride_c)[:, None]
    # Only omit channel predicates when every tile fits in its group.
    EVEN_CI: tl.constexpr = channels_per_group % BLOCK_K == 0
    EVEN_CO: tl.constexpr = out_per_group % BLOCK_N == 0
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_blocks: tl.constexpr = (channels_per_group + BLOCK_K - 1) // BLOCK_K
    for r in range(kernel_h * kernel_w * k_blocks):
        kb = r % k_blocks
        hw = r // k_blocks
        kh = hw // kernel_w
        kw = hw - kh * kernel_w
        ci = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        ih = oh * stride_h + kh * dilation_h - pad_h
        iw = ow * stride_w + kw * dilation_w - pad_w
        x_tile_ptrs = (
            x_base
            + ci[None, :] * x_stride_c
            + ih[:, None] * x_stride_h
            + iw[:, None] * x_stride_w
        )
        w_tile_ptrs = (
            packed_w_ptr
            + kh * pw_stride_h
            + kw * pw_stride_w
            + ci[:, None] * pw_stride_i
            + global_co[None, :] * pw_stride_o
        )
        spatial_mask = (n < batch) & (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
        if EVEN_CI:
            x_tile = tl.load(x_tile_ptrs, mask=spatial_mask[:, None], other=0.0)
        else:
            x_tile = tl.load(
                x_tile_ptrs,
                mask=spatial_mask[:, None] & (ci < channels_per_group)[None, :],
                other=0.0,
            )
        if EVEN_CI and EVEN_CO:
            w_tile = tl.load(w_tile_ptrs)
        elif EVEN_CI:
            w_tile = tl.load(w_tile_ptrs, mask=(co < out_per_group)[None, :], other=0.0)
        elif EVEN_CO:
            w_tile = tl.load(
                w_tile_ptrs, mask=(ci < channels_per_group)[:, None], other=0.0
            )
        else:
            w_tile = tl.load(
                w_tile_ptrs,
                mask=(ci < channels_per_group)[:, None] & (co < out_per_group)[None, :],
                other=0.0,
            )
        acc += tl.dot(x_tile, w_tile, allow_tf32=True)

    if HAS_BIAS:
        if EVEN_CO:
            b = tl.load(bias_ptr + global_co).to(tl.float32)
        else:
            b = tl.load(bias_ptr + global_co, mask=co < out_per_group, other=0.0).to(
                tl.float32
            )
        acc += b[None, :]
    y_ptrs = (
        y_ptr
        + n[:, None] * y_stride_n
        + global_co[None, :] * y_stride_c
        + oh[:, None] * y_stride_h
        + ow[:, None] * y_stride_w
    )
    output_mask = n < batch
    if EVEN_CO:
        tl.store(y_ptrs, acc, mask=output_mask[:, None])
    else:
        tl.store(y_ptrs, acc, mask=output_mask[:, None] & (co < out_per_group)[None, :])


@libentry()
@triton.autotune(configs=_FORWARD_PACKED_AUTOTUNE_CONFIGS, key=_FORWARD_AUTOTUNE_KEY)
@triton.jit
def conv2d_forward_packed_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    bias_ptr,
    batch,
    in_h,
    in_w,
    out_channels: tl.constexpr,
    out_h,
    out_w,
    x_stride_n,
    x_stride_c,
    x_stride_h,
    x_stride_w,
    pw_stride_h,
    pw_stride_w,
    pw_stride_i,
    pw_stride_o,
    y_stride_n,
    y_stride_c,
    y_stride_h,
    y_stride_w,
    channels_per_group: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    groups: tl.constexpr,
    BLOCK_NI_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    _conv2d_forward_packed_impl(
        x_ptr,
        packed_w_ptr,
        y_ptr,
        bias_ptr,
        batch,
        in_h,
        in_w,
        out_channels,
        out_h,
        out_w,
        x_stride_n,
        x_stride_c,
        x_stride_h,
        x_stride_w,
        pw_stride_h,
        pw_stride_w,
        pw_stride_i,
        pw_stride_o,
        y_stride_n,
        y_stride_c,
        y_stride_h,
        y_stride_w,
        channels_per_group,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        groups,
        True,
        BLOCK_NI_HO_WO,
        BLOCK_CI,
        BLOCK_CO,
    )


@libentry()
@triton.autotune(configs=_FORWARD_PACKED_AUTOTUNE_CONFIGS, key=_FORWARD_AUTOTUNE_KEY)
@triton.jit
def conv2d_forward_no_bias_packed_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    batch,
    in_h,
    in_w,
    out_channels: tl.constexpr,
    out_h,
    out_w,
    x_stride_n,
    x_stride_c,
    x_stride_h,
    x_stride_w,
    pw_stride_h,
    pw_stride_w,
    pw_stride_i,
    pw_stride_o,
    y_stride_n,
    y_stride_c,
    y_stride_h,
    y_stride_w,
    channels_per_group: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    groups: tl.constexpr,
    BLOCK_NI_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    _conv2d_forward_packed_impl(
        x_ptr,
        packed_w_ptr,
        y_ptr,
        y_ptr,
        batch,
        in_h,
        in_w,
        out_channels,
        out_h,
        out_w,
        x_stride_n,
        x_stride_c,
        x_stride_h,
        x_stride_w,
        pw_stride_h,
        pw_stride_w,
        pw_stride_i,
        pw_stride_o,
        y_stride_n,
        y_stride_c,
        y_stride_h,
        y_stride_w,
        channels_per_group,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        groups,
        False,
        BLOCK_NI_HO_WO,
        BLOCK_CI,
        BLOCK_CO,
    )


@triton.jit
def _conv2d_forward_packed_region_impl(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    bias_ptr,
    batch,
    in_h,
    in_w,
    out_channels: tl.constexpr,
    out_h,
    out_w,
    region_oh_start,
    region_ow_start,
    region_h,
    region_w,
    x_stride_n,
    x_stride_c,
    x_stride_h,
    x_stride_w,
    pw_stride_h,
    pw_stride_w,
    pw_stride_i,
    pw_stride_o,
    y_stride_n,
    y_stride_c,
    y_stride_h,
    y_stride_w,
    channels_per_group: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    groups: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    CHECK_SPATIAL_BOUNDS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_g = tl.program_id(2)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    no = m // region_w
    n = no // region_h
    oh = no - n * region_h
    ow = m - no * region_w
    oh = region_oh_start + oh
    ow = region_ow_start + ow
    out_per_group: tl.constexpr = out_channels // groups
    co = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    global_co = pid_g * out_per_group + co
    x_base = x_ptr + (n * x_stride_n + pid_g * channels_per_group * x_stride_c)[:, None]
    # Only omit channel predicates when every tile fits in its group.
    EVEN_CI: tl.constexpr = channels_per_group % BLOCK_K == 0
    EVEN_CO: tl.constexpr = out_per_group % BLOCK_N == 0
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_blocks: tl.constexpr = (channels_per_group + BLOCK_K - 1) // BLOCK_K
    for r in range(kernel_h * kernel_w * k_blocks):
        kb = r % k_blocks
        hw = r // k_blocks
        kh = hw // kernel_w
        kw = hw - kh * kernel_w
        ci = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        ih = oh * stride_h + kh * dilation_h - pad_h
        iw = ow * stride_w + kw * dilation_w - pad_w
        x_tile_ptrs = (
            x_base
            + ci[None, :] * x_stride_c
            + ih[:, None] * x_stride_h
            + iw[:, None] * x_stride_w
        )
        w_tile_ptrs = (
            packed_w_ptr
            + kh * pw_stride_h
            + kw * pw_stride_w
            + ci[:, None] * pw_stride_i
            + global_co[None, :] * pw_stride_o
        )
        if CHECK_SPATIAL_BOUNDS:
            spatial_mask = (
                (n < batch) & (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
            )
        else:
            spatial_mask = n < batch
        if EVEN_CI:
            x_tile = tl.load(x_tile_ptrs, mask=spatial_mask[:, None], other=0.0)
        else:
            x_tile = tl.load(
                x_tile_ptrs,
                mask=spatial_mask[:, None] & (ci < channels_per_group)[None, :],
                other=0.0,
            )
        if EVEN_CI and EVEN_CO:
            w_tile = tl.load(w_tile_ptrs)
        elif EVEN_CI:
            w_tile = tl.load(w_tile_ptrs, mask=(co < out_per_group)[None, :], other=0.0)
        elif EVEN_CO:
            w_tile = tl.load(
                w_tile_ptrs, mask=(ci < channels_per_group)[:, None], other=0.0
            )
        else:
            w_tile = tl.load(
                w_tile_ptrs,
                mask=(ci < channels_per_group)[:, None] & (co < out_per_group)[None, :],
                other=0.0,
            )
        acc += tl.dot(x_tile, w_tile, allow_tf32=True)

    if HAS_BIAS:
        if EVEN_CO:
            b = tl.load(bias_ptr + global_co).to(tl.float32)
        else:
            b = tl.load(bias_ptr + global_co, mask=co < out_per_group, other=0.0).to(
                tl.float32
            )
        acc += b[None, :]
    y_ptrs = (
        y_ptr
        + n[:, None] * y_stride_n
        + global_co[None, :] * y_stride_c
        + oh[:, None] * y_stride_h
        + ow[:, None] * y_stride_w
    )
    output_mask = n < batch
    if EVEN_CO:
        tl.store(y_ptrs, acc, mask=output_mask[:, None])
    else:
        tl.store(y_ptrs, acc, mask=output_mask[:, None] & (co < out_per_group)[None, :])


@libentry()
@triton.autotune(
    configs=_FORWARD_PACKED_AUTOTUNE_CONFIGS, key=_FORWARD_PACKED_REGION_KEY
)
@triton.jit
def conv2d_forward_packed_interior_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    bias_ptr,
    batch,
    in_h,
    in_w,
    out_channels: tl.constexpr,
    out_h,
    out_w,
    region_oh_start,
    region_ow_start,
    region_h,
    region_w,
    x_stride_n,
    x_stride_c,
    x_stride_h,
    x_stride_w,
    pw_stride_h,
    pw_stride_w,
    pw_stride_i,
    pw_stride_o,
    y_stride_n,
    y_stride_c,
    y_stride_h,
    y_stride_w,
    channels_per_group: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    groups: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_NI_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    pid_row = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_gc = tl.program_id(2)
    n = pid_row // region_h
    local_oh = pid_row - n * region_h
    oh = region_oh_start + local_oh
    local_ow = pid_w * BLOCK_NI_HO_WO + tl.arange(0, BLOCK_NI_HO_WO)
    ow = region_ow_start + local_ow
    ow_mask = local_ow < region_w
    out_per_group: tl.constexpr = out_channels // groups
    co_blocks = (out_per_group + BLOCK_CO - 1) // BLOCK_CO
    pid_g = pid_gc // co_blocks
    pid_co = pid_gc - pid_g * co_blocks
    co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    global_co = pid_g * out_per_group + co
    x_base = x_ptr + n * x_stride_n + pid_g * channels_per_group * x_stride_c
    # Only omit channel predicates when every tile fits in its group.
    EVEN_CI: tl.constexpr = channels_per_group % BLOCK_CI == 0
    EVEN_CO: tl.constexpr = out_per_group % BLOCK_CO == 0
    acc = tl.zeros((BLOCK_NI_HO_WO, BLOCK_CO), dtype=tl.float32)
    k_blocks: tl.constexpr = (channels_per_group + BLOCK_CI - 1) // BLOCK_CI
    for r in range(kernel_h * kernel_w * k_blocks):
        kb = r % k_blocks
        hw = r // k_blocks
        kh = hw // kernel_w
        kw = hw - kh * kernel_w
        ci = kb * BLOCK_CI + tl.arange(0, BLOCK_CI)
        ih = oh * stride_h + kh * dilation_h - pad_h
        iw = ow * stride_w + kw * dilation_w - pad_w
        x_tile_ptrs = (
            x_base
            + ci[None, :] * x_stride_c
            + ih * x_stride_h
            + iw[:, None] * x_stride_w
        )
        w_tile_ptrs = (
            packed_w_ptr
            + kh * pw_stride_h
            + kw * pw_stride_w
            + ci[:, None] * pw_stride_i
            + global_co[None, :] * pw_stride_o
        )
        spatial_mask = ow_mask
        if EVEN_CI:
            x_tile = tl.load(x_tile_ptrs, mask=spatial_mask[:, None], other=0.0)
        else:
            x_tile = tl.load(
                x_tile_ptrs,
                mask=spatial_mask[:, None] & (ci < channels_per_group)[None, :],
                other=0.0,
            )
        if EVEN_CI and EVEN_CO:
            w_tile = tl.load(w_tile_ptrs)
        elif EVEN_CI:
            w_tile = tl.load(w_tile_ptrs, mask=(co < out_per_group)[None, :], other=0.0)
        elif EVEN_CO:
            w_tile = tl.load(
                w_tile_ptrs, mask=(ci < channels_per_group)[:, None], other=0.0
            )
        else:
            w_tile = tl.load(
                w_tile_ptrs,
                mask=(ci < channels_per_group)[:, None] & (co < out_per_group)[None, :],
                other=0.0,
            )
        acc += tl.dot(x_tile, w_tile, allow_tf32=True)

    if HAS_BIAS:
        if EVEN_CO:
            b = tl.load(bias_ptr + global_co).to(tl.float32)
        else:
            b = tl.load(bias_ptr + global_co, mask=co < out_per_group, other=0.0).to(
                tl.float32
            )
        acc += b[None, :]
    y_ptrs = (
        y_ptr
        + n * y_stride_n
        + global_co[None, :] * y_stride_c
        + oh * y_stride_h
        + ow[:, None] * y_stride_w
    )
    output_mask = ow_mask
    if EVEN_CO:
        tl.store(y_ptrs, acc, mask=output_mask[:, None])
    else:
        tl.store(y_ptrs, acc, mask=output_mask[:, None] & (co < out_per_group)[None, :])


@libentry()
@triton.autotune(
    configs=_FORWARD_PACKED_AUTOTUNE_CONFIGS, key=_FORWARD_PACKED_REGION_KEY
)
@triton.jit
def conv2d_forward_packed_boundary_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    bias_ptr,
    batch,
    in_h,
    in_w,
    out_channels: tl.constexpr,
    out_h,
    out_w,
    region_oh_start,
    region_ow_start,
    region_h,
    region_w,
    x_stride_n,
    x_stride_c,
    x_stride_h,
    x_stride_w,
    pw_stride_h,
    pw_stride_w,
    pw_stride_i,
    pw_stride_o,
    y_stride_n,
    y_stride_c,
    y_stride_h,
    y_stride_w,
    channels_per_group: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    groups: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_NI_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    _conv2d_forward_packed_region_impl(
        x_ptr,
        packed_w_ptr,
        y_ptr,
        bias_ptr,
        batch,
        in_h,
        in_w,
        out_channels,
        out_h,
        out_w,
        region_oh_start,
        region_ow_start,
        region_h,
        region_w,
        x_stride_n,
        x_stride_c,
        x_stride_h,
        x_stride_w,
        pw_stride_h,
        pw_stride_w,
        pw_stride_i,
        pw_stride_o,
        y_stride_n,
        y_stride_c,
        y_stride_h,
        y_stride_w,
        channels_per_group,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        groups,
        HAS_BIAS,
        True,
        BLOCK_NI_HO_WO,
        BLOCK_CI,
        BLOCK_CO,
    )


# MTHREADS_CONV2D_V2: independent autotune; V1 config lists/keys unchanged.
# Keep M*N <= 2048 and limit operand tile sizes. K32 is a control
# candidate (one tap for CI32); K64/K128 cross 2/4 taps per iteration.
_FLATTEN_K_5X5_CONFIGS = [
    triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=4, num_stages=1)
    for bm, bn, bk in [
        (32, 64, 32),
        (64, 32, 32),
        (32, 32, 64),
        (64, 32, 64),
        (32, 64, 64),
        (32, 32, 128),
    ]
]


@triton.jit
def _conv2d_5x5_flatten_k_step(
    x_base,
    packed_w_ptr,
    acc,
    m,
    co,
    k,
    M: tl.constexpr,
    K: tl.constexpr,
    IW: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    EVEN_M: tl.constexpr,
    MASK_K: tl.constexpr,
):
    # k = (kh * 5 + kw) * CI + ci. Physical NHWC means
    # ((kh * IW + kw) * CI + ci) == k + kh * (IW - 5) * CI.
    # This requires dilation=1, no remaining logical padding, and a
    # contiguous HWIO weight. All are checked or established by dispatch.
    kh = k // (5 * CI)
    x_offset = k + kh * ((IW - 5) * CI)
    x_ptrs = x_base[:, None] + x_offset[None, :]
    w_ptrs = packed_w_ptr + k[:, None] * CO + co[None, :]

    # All CO tiles fit (CO64, BN32/64). Only the final K tile needs
    # K predicates; omit M predicates as well for exactly aligned M.
    if MASK_K:
        if EVEN_M:
            a = tl.load(x_ptrs, mask=(k < K)[None, :], other=0.0)
        else:
            a = tl.load(x_ptrs, mask=(m < M)[:, None] & (k < K)[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=(k < K)[:, None], other=0.0)
    else:
        if EVEN_M:
            a = tl.load(x_ptrs)
        else:
            a = tl.load(x_ptrs, mask=(m < M)[:, None], other=0.0)
        b = tl.load(w_ptrs)
    # Same FP32 accumulation / half-precision operands as the V1 path.
    return acc + tl.dot(a, b, allow_tf32=False)


@libentry()
@triton.autotune(
    configs=_FLATTEN_K_5X5_CONFIGS,
    key=["B", "IH", "IW", "CI", "CO", "OH", "OW", "SH", "SW"],
)
@triton.jit
def conv2d_forward_5x5_flatten_k_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    B: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Input/output physical NHWC, weight physical HWIO.
    # Flatten M across rows, so OW=104 has no per-row tail waste.
    M: tl.constexpr = B * OH * OW
    K: tl.constexpr = 25 * CI
    EVEN_M: tl.constexpr = M % BM == 0
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    co = tl.program_id(1) * BN + tl.arange(0, BN)
    no = m // OW
    n = no // OH
    oh = no - n * OH
    ow = m - no * OW
    x_base = x_ptr + ((n * IH + oh * SH) * IW + ow * SW) * CI
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    # Separate full K tiles from the one possible tail. Unlike the V1
    # tap-by-tap loop, full tiles can include multiple kernel positions.
    for block in range(K // BK):
        k = block * BK + rk
        acc = _conv2d_5x5_flatten_k_step(
            x_base, packed_w_ptr, acc, m, co, k, M, K, IW, CI, CO, EVEN_M, False
        )
    if K % BK != 0:
        k = (K // BK) * BK + rk
        acc = _conv2d_5x5_flatten_k_step(
            x_base, packed_w_ptr, acc, m, co, k, M, K, IW, CI, CO, EVEN_M, True
        )

    y_ptrs = y_ptr + m[:, None] * CO + co[None, :]
    if EVEN_M:
        tl.store(y_ptrs, acc)
    else:
        tl.store(y_ptrs, acc, mask=(m < M)[:, None])


# MTHREADS_CONV2D_V3: direct small 5x5, no prepack or input conversion.
# K_ORDER=0: native OIHW reduction order (CI, KH, KW), contiguous weight K.
# K_ORDER=1: tap-major reduction order (KH, KW, CI), a locality control.
# BM/BN/BK are tuned independently of V1/V2; M*N <= 2048.
_SMALL_5X5_CONFIGS = [
    triton.Config(
        {"BM": bm, "BN": bn, "BK": bk, "K_ORDER": order},
        num_warps=4,
        num_stages=1,
    )
    for bm, bn, bk, order in [
        (16, 16, 32, 0),
        (16, 32, 64, 0),
        (32, 16, 64, 0),
        (32, 32, 32, 0),
        (32, 32, 64, 0),
        (32, 32, 128, 0),
        (64, 32, 64, 0),
        (16, 32, 32, 1),
        (32, 32, 32, 1),
        (32, 32, 64, 1),
        (32, 16, 64, 1),
    ]
]


@triton.jit
def _small_5x5_step(
    x_base,
    w_ptr,
    acc,
    oh,
    ow,
    co,
    k,
    K_ORDER: tl.constexpr,
    MASK_K: tl.constexpr,
):
    # Specialization for IH=IW=18, CI=CO=32, OH=OW=8, s2/p1/d1.
    # OIHW weights: ((co * 32 + ci) * 5 + kh) * 5 + kw.
    if K_ORDER == 0:
        ci = k // 25
        tap = k % 25
        wk = k
    else:
        ci = k % 32
        tap = k // 32
        wk = ci * 25 + tap
    kh = tap // 5
    kw = tap % 5

    # Output (7, 7) has last input coordinate 2*7-1+4=17.
    # Thus the only spatial out-of-bounds positions are top/left, and
    # checking (oh,kh) and (ow,kw) suffices. Do not use for other geometry.
    valid_h = (oh[:, None] != 0) | (kh[None, :] != 0)
    valid_w = (ow[:, None] != 0) | (kw[None, :] != 0)
    x_ptrs = x_base[:, None] + (ci * 324 + kh * 18 + kw)[None, :]
    w_ptrs = w_ptr + wk[:, None] + co[None, :] * 800
    if MASK_K:
        a = tl.load(x_ptrs, mask=valid_h & valid_w & (k < 800)[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=(k < 800)[:, None], other=0.0)
    else:
        a = tl.load(x_ptrs, mask=valid_h & valid_w, other=0.0)
        b = tl.load(w_ptrs)
    return tl.dot(a, b, acc, allow_tf32=False)


@libentry()
@triton.autotune(configs=_SMALL_5X5_CONFIGS, key=["B"])
@triton.jit
def conv2d_forward_small_5x5_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    B: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K_ORDER: tl.constexpr,
):
    # Exactly 64 output positions per batch; BM divides 64 and BN divides
    # CO=32 for every candidate. No M or CO tail predicates are required.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    co = tl.program_id(1) * BN + tl.arange(0, BN)
    n = m // 64
    oh = (m % 64) // 8
    ow = m % 8
    # NCHW base at the top-left of the convolution window.
    # May be negative for top/left halo; masked before any load.
    x_base = x_ptr + n * (32 * 324) + (2 * oh - 1) * 18 + 2 * ow - 1
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(800 // BK):
        acc = _small_5x5_step(
            x_base, w_ptr, acc, oh, ow, co, block * BK + rk, K_ORDER, False
        )
    if 800 % BK != 0:
        acc = _small_5x5_step(
            x_base, w_ptr, acc, oh, ow, co, (800 // BK) * BK + rk, K_ORDER, True
        )
    # Match the V2 output memory format: physical NHWC.
    tl.store(y_ptr + m[:, None] * 32 + co[None, :], acc)


# MTHREADS_CONV2D_V4: 4x4 valid, CI16/CO32, direct contiguous NCHW input.
# K_ORDER=0: OIHW-native (ci,kh,kw), contiguous weight K.
# K_ORDER=1: cached HWIO (kh,kw,ci), contiguous weight CO.
# K_ORDER=2: tap-major reduction on original OIHW (locality control).
# The prepack is already part of the V3 path for this family; no additional
# input conversion is introduced. Every candidate has BM*BN <= 2048.
_FLATTEN_K_4X4_CONFIGS = [
    triton.Config(
        {"BM": bm, "BN": bn, "BK": bk, "K_ORDER": order},
        num_warps=4,
        num_stages=1,
    )
    for bm, bn, bk, order in [
        (32, 32, 32, 0),
        (32, 32, 64, 0),
        (64, 32, 64, 0),
        (32, 32, 128, 0),
        (32, 16, 128, 0),
        (32, 32, 32, 1),
        (32, 32, 64, 1),
        (64, 32, 64, 1),
        (32, 32, 128, 1),
        (32, 16, 128, 1),
        (32, 32, 64, 2),
    ]
]
if _FLATTEN_K_4X4_EXPERIMENTAL_K256:
    _FLATTEN_K_4X4_CONFIGS.extend(
        [
            triton.Config(
                {"BM": 16, "BN": 32, "BK": 256, "K_ORDER": order},
                num_warps=4,
                num_stages=1,
            )
            for order in (0, 1)
        ]
    )


@libentry()
@triton.autotune(configs=_FLATTEN_K_4X4_CONFIGS, key=["B", "IH", "IW", "OH", "OW"])
@triton.jit
def conv2d_forward_4x4_flatten_k_kernel(
    x_ptr,
    w_ptr,
    packed_w_ptr,
    y_ptr,
    B: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K_ORDER: tl.constexpr,
):
    # CI=16, CO=32, KH=KW=4, stride=1, pad=0, dilation=1.
    # Physical NCHW input, OIHW/HWIO weight, physical NHWC output.
    # Full spatial windows are valid; K=256 divides all BK and CO divides BN.
    # Only the final flattened M tile may require a mask.
    M: tl.constexpr = B * OH * OW
    EVEN_M: tl.constexpr = M % BM == 0
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    co = tl.program_id(1) * BN + tl.arange(0, BN)
    n = m // (OH * OW)
    rem = m % (OH * OW)
    oh = rem // OW
    ow = rem % OW
    x_base = x_ptr + n * (16 * IH * IW) + oh * IW + ow
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(256 // BK):
        k = block * BK + rk
        if K_ORDER == 0:
            ci = k // 16
            kh = (k // 4) % 4
            kw = k % 4
            w_ptrs = w_ptr + k[:, None] + co[None, :] * 256
        else:
            ci = k % 16
            kh = k // 64
            kw = (k // 16) % 4
            if K_ORDER == 1:
                w_ptrs = packed_w_ptr + k[:, None] * 32 + co[None, :]
            else:
                wk = ci * 16 + kh * 4 + kw
                w_ptrs = w_ptr + wk[:, None] + co[None, :] * 256
        x_ptrs = x_base[:, None] + (ci * IH * IW + kh * IW + kw)[None, :]
        if EVEN_M:
            a = tl.load(x_ptrs)
        else:
            a = tl.load(x_ptrs, mask=(m < M)[:, None], other=0.0)
        b = tl.load(w_ptrs)
        # Keep V2/V3's FP32 accumulator and half-precision operand semantics.
        acc += tl.dot(a, b, allow_tf32=False)
    y_ptrs = y_ptr + m[:, None] * 32 + co[None, :]
    if EVEN_M:
        tl.store(y_ptrs, acc)
    else:
        tl.store(y_ptrs, acc, mask=(m < M)[:, None])


# MTHREADS_CONV2D_V6: direct NCHW/OIHW, one program per M/N/group tile.
# Two K orders, FP32 accumulators, independent tuning, no preprocessing.
_SMALL_3X3_CONFIGS = [
    triton.Config(
        {"BM": bm, "BN": bn, "BK": bk, "K_ORDER": order},
        num_warps=4,
        num_stages=1,
    )
    for bm, bn, bk, order in [
        (16, 16, 32, 0),
        (16, 16, 64, 0),
        (16, 32, 64, 0),
        (32, 16, 32, 0),
        (32, 16, 64, 0),
        (32, 16, 128, 0),
        (32, 32, 64, 0),
        (64, 16, 64, 0),
        (16, 16, 32, 1),
        (32, 16, 64, 1),
        (32, 32, 64, 1),
    ]
]


@triton.jit
def _small_3x3_step(
    x_base,
    w_base,
    acc,
    m,
    oh,
    ow,
    co,
    k,
    M: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K_ORDER: tl.constexpr,
    MASK_K: tl.constexpr,
):
    K: tl.constexpr = 9 * CI
    if K_ORDER == 0:
        ci = k // 9
        tap = k % 9
        wk = k
    else:
        ci = k % CI
        tap = k // CI
        wk = ci * 9 + tap
    kh = tap // 3
    kw = tap % 3
    xp = x_base[:, None] + (ci * IH * IW + kh * IW + kw)[None, :]
    wp = w_base[None, :] + wk[:, None]

    # Geometry-based elimination of spatial predicates. For 12x12 s2p1
    # only top/left checks remain; valid has no spatial checks at all.
    CHECK_TOP: tl.constexpr = PH > 0
    CHECK_LEFT: tl.constexpr = PW > 0
    CHECK_BOTTOM: tl.constexpr = (OH - 1) * SH - PH + 2 >= IH
    CHECK_RIGHT: tl.constexpr = (OW - 1) * SW - PW + 2 >= IW
    EVEN_M: tl.constexpr = M % BM == 0
    EVEN_CO: tl.constexpr = CO % BN == 0
    if (
        EVEN_M
        and not MASK_K
        and not CHECK_TOP
        and not CHECK_LEFT
        and not CHECK_BOTTOM
        and not CHECK_RIGHT
    ):
        a = tl.load(xp)
    else:
        mask = tl.full((BM, BK), True, tl.int1)
        if not EVEN_M:
            mask = mask & (m < M)[:, None]
        if MASK_K:
            mask = mask & (k < K)[None, :]
        if CHECK_TOP:
            if PH == 1:
                mask = mask & ((oh[:, None] != 0) | (kh[None, :] != 0))
            else:
                mask = mask & (oh[:, None] * SH - PH + kh[None, :] >= 0)
        if CHECK_LEFT:
            if PW == 1:
                mask = mask & ((ow[:, None] != 0) | (kw[None, :] != 0))
            else:
                mask = mask & (ow[:, None] * SW - PW + kw[None, :] >= 0)
        if CHECK_BOTTOM:
            mask = mask & (oh[:, None] * SH - PH + kh[None, :] < IH)
        if CHECK_RIGHT:
            mask = mask & (ow[:, None] * SW - PW + kw[None, :] < IW)
        a = tl.load(xp, mask=mask, other=0.0)

    # Mask CO locally, never against total CO: group 0's padded lanes
    # must not read/write the next group. K tail cannot cross a group.
    if MASK_K and not EVEN_CO:
        b = tl.load(wp, mask=(k < K)[:, None] & (co < CO)[None, :], other=0.0)
    elif MASK_K:
        b = tl.load(wp, mask=(k < K)[:, None], other=0.0)
    elif not EVEN_CO:
        b = tl.load(wp, mask=(co < CO)[None, :], other=0.0)
    else:
        b = tl.load(wp)
    return tl.dot(a, b, acc, allow_tf32=False)


@libentry()
@triton.autotune(
    configs=_SMALL_3X3_CONFIGS,
    key=[
        "B",
        "IH",
        "IW",
        "OH",
        "OW",
        "CI",
        "CO",
        "GROUPS",
        "SH",
        "SW",
        "PH",
        "PW",
        "IS_BF16",
    ],
)
@triton.jit
def conv2d_forward_small_3x3_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    B: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    GROUPS: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    IS_BF16: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K_ORDER: tl.constexpr,
):
    # CI/CO are per-group. Input and weight have exact contiguous strides;
    # output is physical NHWC, matching the existing forward allocation.
    M: tl.constexpr = B * OH * OW
    K: tl.constexpr = 9 * CI
    EVEN_M: tl.constexpr = M % BM == 0
    EVEN_CO: tl.constexpr = CO % BN == 0
    g = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    co = tl.program_id(1) * BN + tl.arange(0, BN)
    n = m // (OH * OW)
    oh = (m // OW) % OH
    ow = m % OW
    global_co = g * CO + co
    x_base = (
        x_ptr
        + (n * GROUPS * CI + g * CI) * IH * IW
        + (oh * SH - PH) * IW
        + ow * SW
        - PW
    )
    w_base = w_ptr + global_co * K
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(K // BK):
        acc = _small_3x3_step(
            x_base,
            w_base,
            acc,
            m,
            oh,
            ow,
            co,
            block * BK + rk,
            M,
            IH,
            IW,
            OH,
            OW,
            CI,
            CO,
            SH,
            SW,
            PH,
            PW,
            BM,
            BN,
            BK,
            K_ORDER,
            False,
        )
    if K % BK != 0:
        acc = _small_3x3_step(
            x_base,
            w_base,
            acc,
            m,
            oh,
            ow,
            co,
            (K // BK) * BK + rk,
            M,
            IH,
            IW,
            OH,
            OW,
            CI,
            CO,
            SH,
            SW,
            PH,
            PW,
            BM,
            BN,
            BK,
            K_ORDER,
            True,
        )
    yp = y_ptr + m[:, None] * (GROUPS * CO) + global_co[None, :]
    if EVEN_M and EVEN_CO:
        tl.store(yp, acc)
    elif EVEN_M:
        tl.store(yp, acc, mask=(co < CO)[None, :])
    elif EVEN_CO:
        tl.store(yp, acc, mask=(m < M)[:, None])
    else:
        tl.store(yp, acc, mask=(m < M)[:, None] & (co < CO)[None, :])


@libentry()
@triton.jit
def conv2d_forward_tme_3x3s1_p1_fp16_bf16_kernel(
    x_desc,
    w_desc,
    y_desc,
    out_h,
    out_w,
    padded_h,
    padded_w,
    OW_START: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    pid_row = tl.program_id(0)
    pid_w = tl.program_id(1)
    n = pid_row // out_h
    oh = pid_row - n * out_h
    ow0 = OW_START + pid_w * BLOCK_M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for tap in tl.static_range(0, 9):
        kh = tap // 3
        kw = tap - kh * 3
        x_row = (n * padded_h + (oh + kh)) * padded_w + (ow0 + kw)
        w_row = tap * BLOCK_K
        x_tile = tl.load_tensor_descriptor(x_desc, [x_row, 0])
        w_tile = tl.load_tensor_descriptor(w_desc, [w_row, 0])
        acc += tl.dot(x_tile, w_tile)
    if IS_BF16:
        out_tile = acc.to(tl.bfloat16)
    else:
        out_tile = acc.to(tl.float16)
    y_row = (n * out_h + oh) * out_w + ow0
    tl.store_tensor_descriptor(y_desc, [y_row, 0], out_tile)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("conv2d_backward_weight"),
    key=[
        "batch",
        "in_h",
        "in_w",
        "kernel_h",
        "kernel_w",
        "channels_per_group",
        "stride_h",
        "stride_w",
        "out_h",
        "out_w",
        "out_per_group",
        "pad_h",
        "pad_w",
    ],
)
@triton.jit
def conv2d_backward_kernel_weight(
    x_ptr,
    dy_ptr,
    dw_ptr,
    x_stride_n,
    x_stride_c,
    x_stride_h,
    x_stride_w,
    dw_stride_o,
    dw_stride_i,
    dw_stride_h,
    dw_stride_w,
    dy_stride_n,
    dy_stride_c,
    dy_stride_h,
    dy_stride_w,
    in_h,
    in_w,
    kernel_h,
    kernel_w,
    channels_per_group,
    batch,
    stride_h,
    stride_w,
    out_h,
    out_w,
    out_per_group,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    BLOCK_NO: tl.constexpr,
    BLOCK_CI_HK_WK: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_o = tl.program_id(2)
    flat_k = pid_k * BLOCK_CI_HK_WK + tl.arange(0, BLOCK_CI_HK_WK)
    ci_hw = flat_k // kernel_w
    ci = ci_hw // kernel_h
    kh = ci_hw - ci * kernel_h
    kw = flat_k - ci_hw * kernel_w
    co = pid_o * BLOCK_CO + tl.arange(0, BLOCK_CO)
    dy_group_base = dy_ptr + ((pid_g * out_per_group + co) * dy_stride_c)[None, :]
    dw_group_ptrs = (
        dw_ptr
        + (pid_g * out_per_group + co)[None, :] * dw_stride_o
        + ci[:, None] * dw_stride_i
        + kh[:, None] * dw_stride_h
        + kw[:, None] * dw_stride_w
    )
    x_group_base = (
        x_ptr + (pid_g * channels_per_group * x_stride_c + ci * x_stride_c)[:, None]
    )
    acc = tl.zeros((BLOCK_CI_HK_WK, BLOCK_CO), dtype=tl.float32)
    for oh_idx in range(0, out_h):
        for ow_idx in range(0, out_w):
            for n0 in range(0, batch, BLOCK_NO):
                ns = n0 + tl.arange(0, BLOCK_NO)
                dy_ptrs = (
                    dy_group_base
                    + ns[:, None] * dy_stride_n
                    + oh_idx * dy_stride_h
                    + ow_idx * dy_stride_w
                )
                dy_mask = (ns < batch)[:, None] & (co < out_per_group)[None, :]
                dy_tile = tl.load(dy_ptrs, mask=dy_mask, other=0.0)
                ih = kh * dilation_h - pad_h + oh_idx * stride_h
                iw = kw * dilation_w - pad_w + ow_idx * stride_w
                x_ptrs = (
                    x_group_base
                    + ns[None, :] * x_stride_n
                    + ih[:, None] * x_stride_h
                    + iw[:, None] * x_stride_w
                )
                x_mask = (
                    (ns < batch)[None, :]
                    & (ci < channels_per_group)[:, None]
                    & (kh < kernel_h)[:, None]
                    & (kw < kernel_w)[:, None]
                    & (ih >= 0)[:, None]
                    & (ih < in_h)[:, None]
                    & (iw >= 0)[:, None]
                    & (iw < in_w)[:, None]
                )
                x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
                acc += tl.dot(x_tile, dy_tile, allow_tf32=False)
    store_mask = (
        (ci < channels_per_group)[:, None]
        & (kh < kernel_h)[:, None]
        & (kw < kernel_w)[:, None]
        & (co < out_per_group)[None, :]
    )
    tl.store(dw_group_ptrs, acc, mask=store_mask)


def _should_use_weight_prepack(batch, out_h, out_w):
    return batch * out_h * out_w >= _WEIGHT_PREPACK_MIN_M


def _should_convert_input_to_channels_last(
    input, batch, out_h, out_w, channels_per_group, kernel_h, kernel_w, groups
):
    return (
        not input.is_contiguous(memory_format=torch.channels_last)
        and input.is_contiguous()
        and groups == 1
        and channels_per_group >= _CL_CONVERT_MIN_CI
        and kernel_h * kernel_w >= _CL_CONVERT_MIN_KERNEL_AREA
        and batch * out_h * out_w >= _CL_CONVERT_MIN_M
    )


def _should_use_fused_pad_cl_v5(input, pad_h, pad_w):
    # Keep V4 for unusual layouts, other dtypes/channels and small buffers.
    # Bound the 32-bit element offsets, including the rounded-up HW/C tiles
    # and intermediate pointer arithmetic for masked halo loads.
    if (
        not _FUSED_PAD_CL_V5_ENABLED
        or input.ndim != 4
        or not input.is_contiguous()
        or input.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or pad_h < 0
        or pad_w < 0
    ):
        return False
    b, c, ih, iw = input.shape
    if b <= 0 or c not in (32, 64) or ih <= 0 or iw <= 0:
        return False
    ph, pw = ih + 2 * pad_h, iw + 2 * pad_w
    if b * ph * pw < _FUSED_PAD_CL_V5_MIN_HW:
        return False
    # Conservative headroom for padding/invalid lanes in integer offsets.
    return max(
        (b + 1) * c * ih * iw + 64 * ih * iw + (pad_h + 128) * iw + pad_w + 128,
        (b * ph * pw + 128) * c + 64,
    ) < (1 << 31)


def _nchw_to_padded_channels_last(input, pad_h, pad_w):
    batch, channels, in_h, in_w = input.shape
    padded_h, padded_w = in_h + 2 * pad_h, in_w + 2 * pad_w
    output = torch.empty(
        (batch, channels, padded_h, padded_w),
        device=input.device,
        dtype=input.dtype,
        memory_format=torch.channels_last,
    )
    if _should_use_fused_pad_cl_v5(input, pad_h, pad_w):
        logger.debug("GEMS_MTHREADS CONV2D FUSED LAYOUT V5")
        grid = lambda meta: (
            triton.cdiv(batch * padded_h * padded_w, meta["BLOCK_HW"]),
            triton.cdiv(channels, meta["BLOCK_C"]),
        )
        _nchw_to_channels_last_pad_v5_kernel[grid](
            input,
            output,
            batch,
            channels,
            in_h,
            in_w,
            padded_h,
            padded_w,
            pad_h,
            pad_w,
        )
        return output
    grid = (
        triton.cdiv(batch * padded_h * padded_w, _FUSED_PAD_CL_BLOCK_HW),
        triton.cdiv(channels, _FUSED_PAD_CL_BLOCK_C),
    )
    _nchw_to_channels_last_pad_kernel[grid](
        input,
        output,
        batch,
        channels,
        in_h,
        in_w,
        padded_h,
        padded_w,
        pad_h,
        pad_w,
        *input.stride(),
        *output.stride(),
        BLOCK_HW=_FUSED_PAD_CL_BLOCK_HW,
        BLOCK_C=_FUSED_PAD_CL_BLOCK_C,
        num_warps=4,
        num_stages=1,
    )
    return output


def _should_use_5x5_flatten_k(
    forward_input,
    packed_weight,
    bias,
    out_h,
    out_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    groups,
):
    # Deliberately narrow V2 policy: protect V1 CO16, FP32, 3x3, small
    # convolutions and training backward. No new layout conversion.
    if not _FLATTEN_K_5X5_ENABLED or groups != 1 or bias is not None:
        return False
    if forward_input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if (
        packed_weight.dtype != forward_input.dtype
        or packed_weight.device != forward_input.device
    ):
        return False
    batch, ci, ih, iw = forward_input.shape
    if (
        ci != 32
        or tuple(packed_weight.shape) != (5, 5, 32, 64)
        or (stride_h, stride_w) != (2, 2)
        or (dilation_h, dilation_w) != (1, 1)
        or (pad_h, pad_w) != (0, 0)
        or out_h <= 0
        or out_w <= 0
        or batch * out_h * out_w < _FLATTEN_K_5X5_MIN_M
    ):
        return False
    # Check the exact physical layouts assumed by the pointer arithmetic.
    if (
        tuple(forward_input.stride()) != (ih * iw * ci, 1, iw * ci, ci)
        or not packed_weight.is_contiguous()
    ):
        return False
    return (out_h - 1) * stride_h + 5 <= ih and (out_w - 1) * stride_w + 5 <= iw


def _should_use_small_5x5(
    input,
    weight,
    bias,
    out_h,
    out_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    groups,
):
    # Conservative geometry family rather than a general small-conv rewrite.
    # Never alter FP32, bias, grouped, non-contiguous or other convolution paths.
    if not _SMALL_5X5_ENABLED or groups != 1 or bias is not None:
        return False
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if input.dtype != weight.dtype or input.device != weight.device:
        return False
    if (
        input.ndim != 4
        or weight.ndim != 4
        or not (16 <= input.shape[0] <= 128)
        or tuple(input.shape[1:]) != (32, 18, 18)
        or tuple(weight.shape) != (32, 32, 5, 5)
        or (out_h, out_w) != (8, 8)
        or (stride_h, stride_w) != (2, 2)
        or (pad_h, pad_w) != (1, 1)
        or (dilation_h, dilation_w) != (1, 1)
    ):
        return False
    # Exact layouts required by the specialized pointer arithmetic.
    return tuple(input.stride()) == (10368, 324, 18, 1) and tuple(weight.stride()) == (
        800,
        25,
        5,
        1,
    )


def _should_use_4x4_flatten_k(
    input,
    weight,
    packed_weight,
    bias,
    out_h,
    out_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    groups,
):
    # Only the existing prepacked, medium-sized valid 4x4 family is changed.
    # Leave FP32, other shapes/layouts, bias and groups on the V3 path.
    if not _FLATTEN_K_4X4_ENABLED or groups != 1 or bias is not None:
        return False
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if (
        weight.dtype != input.dtype
        or packed_weight.dtype != input.dtype
        or weight.device != input.device
        or packed_weight.device != input.device
    ):
        return False
    if input.ndim != 4 or weight.ndim != 4:
        return False
    batch, ci, ih, iw = input.shape
    if (
        ci != 16
        or (ih, iw) != (32, 32)
        or tuple(weight.shape) != (32, 16, 4, 4)
        or tuple(packed_weight.shape) != (4, 4, 16, 32)
        or (out_h, out_w) != (29, 29)
        or (stride_h, stride_w) != (1, 1)
        or (pad_h, pad_w) != (0, 0)
        or (dilation_h, dilation_w) != (1, 1)
        or not (1 <= batch <= 256)
        or batch * out_h * out_w < _WEIGHT_PREPACK_MIN_M
    ):
        return False
    return (
        tuple(input.stride()) == (16 * ih * iw, ih * iw, iw, 1)
        and tuple(weight.stride()) == (256, 16, 4, 1)
        and packed_weight.is_contiguous()
    )


def _should_use_small_3x3(
    input,
    weight,
    bias,
    out_h,
    out_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    groups,
):
    # Only the small geometry families under study. Keep FP32, grouped
    # stride=2 (already faster than Torch), other layouts and bias on V5.
    if bias is not None or (dilation_h, dilation_w) != (1, 1):
        return False
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if input.dtype != weight.dtype or input.device != weight.device:
        return False
    if input.ndim != 4 or weight.ndim != 4:
        return False
    batch, channels, ih, iw = input.shape
    if not 1 <= batch <= 32 or channels != 32:
        return False
    if groups == 1:
        if (
            not _SMALL_3X3_ENABLED
            or (ih, iw) != (12, 12)
            or tuple(weight.shape) != (24, 32, 3, 3)
            or (stride_h, stride_w) != (2, 2)
            or (pad_h, pad_w) not in ((0, 0), (1, 1))
        ):
            return False
    elif groups == 2:
        if (
            not _GROUP_3X3_ENABLED
            or (ih, iw) != (24, 24)
            or tuple(weight.shape) != (24, 16, 3, 3)
            or (stride_h, stride_w) != (1, 1)
            or (pad_h, pad_w) not in ((1, 1), (2, 2))
        ):
            return False
    else:
        return False
    if (
        out_h != conv2d_output_size(ih, 3, stride_h, pad_h, 1)
        or out_w != conv2d_output_size(iw, 3, stride_w, pad_w, 1)
        or batch * out_h * out_w >= _WEIGHT_PREPACK_MIN_M
    ):
        return False
    ci = channels // groups
    return tuple(input.stride()) == (channels * ih * iw, ih * iw, iw, 1) and tuple(
        weight.stride()
    ) == (ci * 9, 9, 3, 1)


def _compute_interior_output_bounds(
    in_h,
    in_w,
    out_h,
    out_w,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
):
    oh0 = min(max((pad_h + stride_h - 1) // stride_h, 0), out_h)
    ow0 = min(max((pad_w + stride_w - 1) // stride_w, 0), out_w)
    last_oh_num = in_h - 1 + pad_h - (kernel_h - 1) * dilation_h
    last_ow_num = in_w - 1 + pad_w - (kernel_w - 1) * dilation_w
    oh1 = min(max(last_oh_num // stride_h + 1 if last_oh_num >= 0 else 0, oh0), out_h)
    ow1 = min(max(last_ow_num // stride_w + 1 if last_ow_num >= 0 else 0, ow0), out_w)
    return oh0, oh1, ow0, ow1


def _is_power_of_two(value):
    return value > 0 and (value & (value - 1)) == 0


def _should_use_tme_3x3s1(
    input,
    batch,
    out_channels,
    out_h,
    out_w,
    channels_per_group,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    groups,
):
    if not (
        _HAS_STABLE_TENSOR_DESCRIPTOR
        and input.dtype in (torch.float16, torch.bfloat16)
        and input.is_contiguous()
        and groups == 1
        and channels_per_group == _TME_3X3_BLOCK_K
        and out_channels == _TME_3X3_BLOCK_N
        and (kernel_h, kernel_w) == (3, 3)
        and (stride_h, stride_w) == (1, 1)
        and pad_h == pad_w
        and pad_h in (0, 1, 2)
        and (dilation_h, dilation_w) == (1, 1)
        and batch * out_h * out_w >= _POWER2_3X3_MIN_M
    ):
        return False
    if pad_h == 0:
        return _TME_3X3_VALID_TME_WIDTH <= out_w < _TME_3X3_BLOCK_M
    return out_w >= _TME_3X3_BLOCK_M


def _should_use_power2_3x3_fastpath(
    input,
    batch,
    out_h,
    out_w,
    channels_per_group,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    groups,
):
    return (
        groups == 1
        and (kernel_h, kernel_w) == (3, 3)
        and (stride_h, stride_w) == (1, 1)
        and (dilation_h, dilation_w) == (1, 1)
        and (pad_h, pad_w) == (1, 1)
        and channels_per_group >= 32
        and batch * out_h * out_w >= _POWER2_3X3_MIN_M
        and _is_power_of_two(out_h)
        and _is_power_of_two(out_w)
        and input.is_contiguous()
    )


def _should_use_extended_3x3_fused_cl_fastpath(
    input,
    batch,
    out_h,
    out_w,
    channels_per_group,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    groups,
):
    return (
        input.dtype in (torch.float16, torch.bfloat16)
        and groups == 1
        and (kernel_h, kernel_w) == (3, 3)
        and (stride_h, stride_w) == (1, 1)
        and (dilation_h, dilation_w) == (1, 1)
        and channels_per_group >= 32
        and batch * out_h * out_w >= _3X3_FUSED_CL_MIN_M
        and (pad_h, pad_w) in ((0, 0), (2, 2))
        and input.is_contiguous()
    )


def _should_use_interior_fastpath(batch, out_h, out_w, bounds):
    oh0, oh1, ow0, ow1 = bounds
    interior_area = (oh1 - oh0) * (ow1 - ow0)
    total_area = out_h * out_w
    return (
        interior_area > 0
        and total_area > 0
        and interior_area / total_area >= _INTERIOR_FASTPATH_MIN_FRACTION
        and batch * interior_area >= _WEIGHT_PREPACK_MIN_M
    )


def _get_prepacked_weight(weight):
    key = id(weight)
    version = int(weight._version)
    shape = tuple(weight.shape)
    stride = tuple(weight.stride())
    entry = _WEIGHT_PREPACK_CACHE.get(key)
    if entry is not None:
        weight_ref, cached_version, cached_shape, cached_stride, packed = entry
        if (
            weight_ref() is weight
            and cached_version == version
            and cached_shape == shape
            and cached_stride == stride
        ):
            return packed
    packed = weight.permute(2, 3, 1, 0).contiguous()

    def _remove(dead_ref, cache_key=key):
        current = _WEIGHT_PREPACK_CACHE.get(cache_key)
        if current is not None and current[0] is dead_ref:
            _WEIGHT_PREPACK_CACHE.pop(cache_key, None)

    weight_ref = weakref.ref(weight, _remove)
    _WEIGHT_PREPACK_CACHE[key] = (weight_ref, version, shape, stride, packed)
    return packed


def clear_conv2d_weight_prepack_cache():
    _WEIGHT_PREPACK_CACHE.clear()


def _normalize_2d(value, name):
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} must contain exactly 2 values")
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _debug_geometry(input, weight, stride, padding, dilation, groups):
    stride_h, stride_w = _normalize_2d(stride, "stride")
    pad_h, pad_w = _normalize_2d(padding, "padding")
    dilation_h, dilation_w = _normalize_2d(dilation, "dilation")
    batch, _, in_h, in_w = input.shape
    out_channels, channels_per_group, kernel_h, kernel_w = weight.shape
    out_h = conv2d_output_size(in_h, kernel_h, stride_h, pad_h, dilation_h)
    out_w = conv2d_output_size(in_w, kernel_w, stride_w, pad_w, dilation_w)
    return (
        batch,
        out_channels,
        out_h,
        out_w,
        channels_per_group,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        groups,
    )


def conv2d_would_convert_input_to_channels_last(
    input, weight, stride=1, padding=0, dilation=1, groups=1
):
    b, _, oh, ow, ci, kh, kw, *_ = _debug_geometry(
        input, weight, stride, padding, dilation, groups
    )
    return _should_use_weight_prepack(
        b, oh, ow
    ) and _should_convert_input_to_channels_last(input, b, oh, ow, ci, kh, kw, groups)


def conv2d_would_use_fused_nchw_cl_padding(
    input, weight, stride=1, padding=0, dilation=1, groups=1
):
    ph, pw = _normalize_2d(padding, "padding")
    return (ph > 0 or pw > 0) and conv2d_would_convert_input_to_channels_last(
        input, weight, stride, padding, dilation, groups
    )


def conv2d_would_use_power2_3x3_fastpath(
    input, weight, stride=1, padding=0, dilation=1, groups=1
):
    b, _, oh, ow, *rest = _debug_geometry(
        input, weight, stride, padding, dilation, groups
    )
    return _should_use_weight_prepack(b, oh, ow) and _should_use_power2_3x3_fastpath(
        input, b, oh, ow, *rest
    )


def conv2d_would_use_power2_3x3_fused_cl_padding(
    input, weight, stride=1, padding=0, dilation=1, groups=1
):
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if not conv2d_would_use_power2_3x3_fastpath(
        input, weight, stride, padding, dilation, groups
    ):
        return False
    ph, pw = _normalize_2d(padding, "padding")
    return ph > 0 or pw > 0


def conv2d_would_use_3x3_fused_cl_full_output(
    input, weight, stride=1, padding=0, dilation=1, groups=1
):
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if isinstance(padding, str):
        if padding.lower() != "valid":
            return False
        padding = 0
    b, _, oh, ow, *rest = _debug_geometry(
        input, weight, stride, padding, dilation, groups
    )
    return _should_use_weight_prepack(b, oh, ow) and (
        _should_use_power2_3x3_fastpath(input, b, oh, ow, *rest)
        or _should_use_extended_3x3_fused_cl_fastpath(input, b, oh, ow, *rest)
    )


def conv2d_has_block_co64_candidate(weight, groups=1):
    out_channels = weight.shape[0]
    return groups > 0 and out_channels % groups == 0 and out_channels // groups >= 64


def conv2d_would_use_tme_3x3s1(
    input, weight, stride=1, padding=0, dilation=1, groups=1
):
    geom = _debug_geometry(input, weight, stride, padding, dilation, groups)
    b, _, oh, ow, *_ = geom
    return _should_use_weight_prepack(b, oh, ow) and _should_use_tme_3x3s1(input, *geom)


class Conv2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias, stride, padding, dilation, groups):
        logger.debug("GEMS_MTHREADS CONV2D")
        assert input.ndim == 4, f"Input must be 4D, got {tuple(input.shape)}"
        assert weight.ndim == 4, f"Weight must be 4D, got {tuple(weight.shape)}"
        assert bias is None or bias.ndim == 1, "Bias must be 1D"
        stride_h, stride_w = _normalize_2d(stride, "stride")
        pad_h, pad_w = _normalize_2d(padding, "padding")
        dilation_h, dilation_w = _normalize_2d(dilation, "dilation")
        batch, in_channels, in_h, in_w = input.shape
        out_channels, channels_per_group, kernel_h, kernel_w = weight.shape
        assert groups > 0
        assert in_channels == groups * channels_per_group
        assert out_channels % groups == 0
        assert bias is None or bias.shape[0] == out_channels
        out_h = conv2d_output_size(in_h, kernel_h, stride_h, pad_h, dilation_h)
        out_w = conv2d_output_size(in_w, kernel_w, stride_w, pad_w, dilation_w)
        original_input = input
        forward_input = input
        forward_in_h, forward_in_w = in_h, in_w
        forward_pad_h, forward_pad_w = pad_h, pad_w
        used_fused_pad_cl = False
        is_degenerate_width = kernel_w == 1 and out_w == 1
        use_packed_weight = (
            _should_use_weight_prepack(batch, out_h, out_w) and not is_degenerate_width
        )
        fast_args = (
            batch,
            out_h,
            out_w,
            channels_per_group,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            groups,
        )
        use_tme_3x3s1 = use_packed_weight and _should_use_tme_3x3s1(
            original_input, batch, out_channels, *fast_args[1:]
        )
        use_power2_3x3_fastpath = use_packed_weight and _should_use_power2_3x3_fastpath(
            original_input, *fast_args
        )
        use_extended_3x3_fused_cl_fastpath = (
            use_packed_weight
            and _should_use_extended_3x3_fused_cl_fastpath(original_input, *fast_args)
        )
        use_power2_3x3_fused_cl = use_power2_3x3_fastpath and input.dtype in (
            torch.float16,
            torch.bfloat16,
        )
        use_3x3_full_output_fastpath = (
            use_power2_3x3_fastpath or use_extended_3x3_fused_cl_fastpath
        )
        convert_input_to_cl = (
            use_tme_3x3s1
            or use_power2_3x3_fused_cl
            or use_extended_3x3_fused_cl_fastpath
            or (
                use_packed_weight
                and _should_convert_input_to_channels_last(
                    input,
                    batch,
                    out_h,
                    out_w,
                    channels_per_group,
                    kernel_h,
                    kernel_w,
                    groups,
                )
            )
        )
        if convert_input_to_cl:
            if pad_h > 0 or pad_w > 0:
                forward_input = _nchw_to_padded_channels_last(input, pad_h, pad_w)
                forward_in_h, forward_in_w = in_h + 2 * pad_h, in_w + 2 * pad_w
                forward_pad_h = forward_pad_w = 0
                used_fused_pad_cl = True
            else:
                forward_input = input.contiguous(memory_format=torch.channels_last)
        output = torch.empty(
            (batch, out_channels, out_h, out_w),
            device=input.device,
            dtype=input.dtype,
            memory_format=torch.channels_last,
        )
        out_per_group = out_channels // groups
        grid = lambda meta: (
            triton.cdiv(batch * out_h * out_w, meta["BLOCK_NI_HO_WO"]),
            triton.cdiv(out_per_group, meta["BLOCK_CO"]),
            groups,
        )
        geometry = (batch, forward_in_h, forward_in_w, out_channels, out_h, out_w)
        conv_args = (
            channels_per_group,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            forward_pad_h,
            forward_pad_w,
            dilation_h,
            dilation_w,
        )
        has_bias = bias is not None
        bias_ptr = bias if has_bias else output

        def launch_full(w, packed):
            config = {}
            if packed:
                kernel = (
                    conv2d_forward_packed_kernel
                    if has_bias
                    else conv2d_forward_no_bias_packed_kernel
                )
            elif (
                input.dtype == weight.dtype == torch.bfloat16
                and groups == 1
                and in_channels == 3
                and batch == 1
                and in_h == kernel_h == kernel_w == stride_h == stride_w == 14
                and pad_h == pad_w == 0
                and dilation_h == dilation_w == 1
                and out_w >= 64
                and out_channels >= 32
                and input.is_contiguous()
                and weight.is_contiguous()
            ):
                kernel = _patch_forward if has_bias else _patch_forward_no_bias
                config = _PATCH_CONFIG
            else:
                kernel = (
                    conv2d_forward_kernel if has_bias else conv2d_forward_no_bias_kernel
                )
            ptrs = (
                (forward_input, w, output, bias)
                if has_bias
                else (forward_input, w, output)
            )
            kernel[grid](
                *ptrs,
                *geometry,
                *forward_input.stride(),
                *w.stride(),
                *output.stride(),
                *conv_args,
                groups=groups,
                **config,
            )

        if use_packed_weight:
            packed_weight = _get_prepacked_weight(weight)

            def launch_region(
                region_oh_start, region_ow_start, region_h, region_w, interior=False
            ):
                if region_h <= 0 or region_w <= 0:
                    return
                if interior:
                    kernel = conv2d_forward_packed_interior_kernel
                    region_grid = lambda meta: (
                        batch * region_h,
                        triton.cdiv(region_w, meta["BLOCK_NI_HO_WO"]),
                        groups * triton.cdiv(out_per_group, meta["BLOCK_CO"]),
                    )
                else:
                    kernel = conv2d_forward_packed_boundary_kernel
                    region_grid = lambda meta: (
                        triton.cdiv(
                            batch * region_h * region_w, meta["BLOCK_NI_HO_WO"]
                        ),
                        triton.cdiv(out_per_group, meta["BLOCK_CO"]),
                        groups,
                    )
                kernel[region_grid](
                    forward_input,
                    packed_weight,
                    output,
                    bias_ptr,
                    *geometry,
                    region_oh_start,
                    region_ow_start,
                    region_h,
                    region_w,
                    *forward_input.stride(),
                    *packed_weight.stride(),
                    *output.stride(),
                    *conv_args,
                    groups=groups,
                    HAS_BIAS=has_bias,
                )

            if _should_use_4x4_flatten_k(
                forward_input,
                weight,
                packed_weight,
                bias,
                out_h,
                out_w,
                stride_h,
                stride_w,
                forward_pad_h,
                forward_pad_w,
                dilation_h,
                dilation_w,
                groups,
            ):
                logger.debug("GEMS_MTHREADS CONV2D 4X4 FLATTEN_K V4")
                flatten_4x4_grid = lambda meta: (
                    triton.cdiv(batch * out_h * out_w, meta["BM"]),
                    triton.cdiv(out_channels, meta["BN"]),
                )
                conv2d_forward_4x4_flatten_k_kernel[flatten_4x4_grid](
                    forward_input,
                    weight,
                    packed_weight,
                    output,
                    batch,
                    forward_in_h,
                    forward_in_w,
                    out_h,
                    out_w,
                )
            elif _should_use_5x5_flatten_k(
                forward_input,
                packed_weight,
                bias,
                out_h,
                out_w,
                stride_h,
                stride_w,
                forward_pad_h,
                forward_pad_w,
                dilation_h,
                dilation_w,
                groups,
            ):
                logger.debug("GEMS_MTHREADS CONV2D 5X5 FLATTEN_K V2")
                flatten_grid = lambda meta: (
                    triton.cdiv(batch * out_h * out_w, meta["BM"]),
                    triton.cdiv(out_channels, meta["BN"]),
                )
                conv2d_forward_5x5_flatten_k_kernel[flatten_grid](
                    forward_input,
                    packed_weight,
                    output,
                    batch,
                    forward_in_h,
                    forward_in_w,
                    channels_per_group,
                    out_channels,
                    out_h,
                    out_w,
                    stride_h,
                    stride_w,
                )
            elif use_tme_3x3s1 and bias is None:
                assert forward_pad_h == 0 and forward_pad_w == 0
                if pad_h > 0:
                    assert used_fused_pad_cl
                x_matrix = forward_input.permute(0, 2, 3, 1).reshape(
                    -1, channels_per_group
                )
                w_matrix = packed_weight.reshape(
                    kernel_h * kernel_w * channels_per_group, out_channels
                )
                y_matrix = output.permute(0, 2, 3, 1).reshape(-1, out_channels)
                w_desc = TensorDescriptor.from_tensor(
                    w_matrix, [_TME_3X3_BLOCK_K, _TME_3X3_BLOCK_N]
                )

                def launch_tme(start, block_m, tiles):
                    x_desc = TensorDescriptor.from_tensor(
                        x_matrix, [block_m, _TME_3X3_BLOCK_K]
                    )
                    y_desc = TensorDescriptor.from_tensor(
                        y_matrix, [block_m, _TME_3X3_BLOCK_N]
                    )
                    conv2d_forward_tme_3x3s1_p1_fp16_bf16_kernel[
                        (batch * out_h, tiles)
                    ](
                        x_desc,
                        w_desc,
                        y_desc,
                        out_h,
                        out_w,
                        forward_in_h,
                        forward_in_w,
                        OW_START=start,
                        BLOCK_M=block_m,
                        BLOCK_K=_TME_3X3_BLOCK_K,
                        BLOCK_N=_TME_3X3_BLOCK_N,
                        IS_BF16=input.dtype == torch.bfloat16,
                        num_warps=4,
                        num_stages=1,
                    )

                if pad_h == 0:
                    launch_tme(0, _TME_3X3_VALID_BLOCK_M64, 1)
                    launch_tme(_TME_3X3_VALID_BLOCK_M64, _TME_3X3_VALID_BLOCK_M32, 1)
                    tail_start_w = _TME_3X3_VALID_TME_WIDTH
                else:
                    tiles = out_w // _TME_3X3_BLOCK_M
                    launch_tme(0, _TME_3X3_BLOCK_M, tiles)
                    tail_start_w = tiles * _TME_3X3_BLOCK_M
                launch_region(0, tail_start_w, out_h, out_w - tail_start_w)
            elif use_3x3_full_output_fastpath:
                launch_full(packed_weight, True)
            else:
                bounds = _compute_interior_output_bounds(
                    forward_in_h,
                    forward_in_w,
                    out_h,
                    out_w,
                    kernel_h,
                    kernel_w,
                    stride_h,
                    stride_w,
                    forward_pad_h,
                    forward_pad_w,
                    dilation_h,
                    dilation_w,
                )
                if _should_use_interior_fastpath(batch, out_h, out_w, bounds):
                    oh0, oh1, ow0, ow1 = bounds
                    launch_region(oh0, ow0, oh1 - oh0, ow1 - ow0, interior=True)
                    launch_region(0, 0, oh0, out_w)
                    launch_region(oh1, 0, out_h - oh1, out_w)
                    launch_region(oh0, 0, oh1 - oh0, ow0)
                    launch_region(oh0, ow1, oh1 - oh0, out_w - ow1)
                else:
                    launch_full(packed_weight, True)
        elif _should_use_small_5x5(
            original_input,
            weight,
            bias,
            out_h,
            out_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            groups,
        ):
            logger.debug("GEMS_MTHREADS CONV2D SMALL 5X5 V3")
            small_grid = lambda meta: (
                triton.cdiv(batch * 64, meta["BM"]),
                triton.cdiv(32, meta["BN"]),
            )
            conv2d_forward_small_5x5_kernel[small_grid](
                original_input,
                weight,
                output,
                batch,
            )
        elif _should_use_small_3x3(
            original_input,
            weight,
            bias,
            out_h,
            out_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            groups,
        ):
            logger.debug("GEMS_MTHREADS CONV2D SMALL 3X3 V6 groups=%s", groups)
            small_3x3_grid = lambda meta: (
                triton.cdiv(batch * out_h * out_w, meta["BM"]),
                triton.cdiv(out_per_group, meta["BN"]),
                groups,
            )
            conv2d_forward_small_3x3_kernel[small_3x3_grid](
                original_input,
                weight,
                output,
                batch,
                in_h,
                in_w,
                out_h,
                out_w,
                channels_per_group,
                out_per_group,
                groups,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                input.dtype == torch.bfloat16,
            )
        else:
            launch_full(weight, False)
        ctx.save_for_backward(weight, original_input, bias)
        ctx.stride = (stride_h, stride_w)
        ctx.padding = (pad_h, pad_w)
        ctx.dilation = (dilation_h, dilation_w)
        ctx.weight_info = (out_per_group, channels_per_group, kernel_h, kernel_w)
        ctx.input_info = (batch, in_h, in_w)
        ctx.output_info = (out_h, out_w)
        ctx.groups = groups
        ctx.device = input.device
        return output

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_MTHREADS CONV2D_VJP")
        weight, input, bias = ctx.saved_tensors
        out_per_group, channels_per_group, kernel_h, kernel_w = ctx.weight_info
        batch, in_h, in_w = ctx.input_info
        out_h, out_w = ctx.output_info
        groups = ctx.groups
        stride_h, stride_w = ctx.stride
        pad_h, pad_w = ctx.padding
        dilation_h, dilation_w = ctx.dilation
        device = ctx.device
        reverse_pad_h = dilation_h * (kernel_h - 1) - pad_h
        reverse_pad_w = dilation_w * (kernel_w - 1) - pad_w
        flipped = torch.flip(weight, dims=(2, 3)).contiguous()
        if groups == 1:
            flipped = flipped.transpose(0, 1).contiguous()
        else:
            flipped = (
                flipped.reshape(
                    groups, out_per_group, channels_per_group, kernel_h, kernel_w
                )
                .transpose(1, 2)
                .reshape(groups * channels_per_group, out_per_group, kernel_h, kernel_w)
                .contiguous()
            )
        expanded_h = grad_output.shape[2] + (stride_h - 1) * (grad_output.shape[2] - 1)
        expanded_w = grad_output.shape[3] + (stride_w - 1) * (grad_output.shape[3] - 1)
        if stride_h == 1 and stride_w == 1:
            expanded_grad = grad_output
        else:
            expanded_grad = torch.zeros(
                (grad_output.shape[0], grad_output.shape[1], expanded_h, expanded_w),
                device=device,
                dtype=grad_output.dtype,
            )
            expanded_grad[:, :, ::stride_h, ::stride_w] = grad_output
        grad_input = torch.empty(
            (batch, groups * channels_per_group, in_h, in_w),
            device=device,
            dtype=input.dtype,
        )
        grid_dx = lambda meta: (
            triton.cdiv(batch * in_h * in_w, meta["BLOCK_NI_HO_WO"]),
            triton.cdiv(channels_per_group, meta["BLOCK_CO"]),
            groups,
        )
        conv2d_forward_no_bias_kernel[grid_dx](
            expanded_grad,
            flipped,
            grad_input,
            batch,
            expanded_h,
            expanded_w,
            groups * channels_per_group,
            in_h,
            in_w,
            *expanded_grad.stride(),
            *flipped.stride(),
            *grad_input.stride(),
            out_per_group,
            kernel_h,
            kernel_w,
            1,
            1,
            reverse_pad_h,
            reverse_pad_w,
            dilation_h,
            dilation_w,
            groups=groups,
        )
        grad_weight = torch.empty_like(weight)
        grid_dw = lambda meta: (
            triton.cdiv(
                channels_per_group * kernel_h * kernel_w, meta["BLOCK_CI_HK_WK"]
            ),
            groups,
            triton.cdiv(out_per_group, meta["BLOCK_CO"]),
        )
        conv2d_backward_kernel_weight[grid_dw](
            input,
            grad_output,
            grad_weight,
            *input.stride(),
            *grad_weight.stride(),
            *grad_output.stride(),
            in_h,
            in_w,
            kernel_h,
            kernel_w,
            channels_per_group,
            batch,
            stride_h,
            stride_w,
            out_h,
            out_w,
            out_per_group,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
        )
        grad_bias = None
        if bias is not None:
            grad_bias = grad_output.to(torch.float64).sum(dim=(0, 2, 3))
        return grad_input, grad_weight, grad_bias, None, None, None, None


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    logger.debug("GEMS_MTHREADS CONV2D")
    if isinstance(padding, str):
        mode = padding.lower()
        if mode == "valid":
            return Conv2d.apply(input, weight, bias, stride, 0, dilation, groups)
        if mode != "same":
            raise ValueError("padding must be an integer/tuple, 'valid', or 'same'")
        stride_h, stride_w = _normalize_2d(stride, "stride")
        if stride_h != 1 or stride_w != 1:
            raise AssertionError("padding='same' only supports stride=1")
        dilation_h, dilation_w = _normalize_2d(dilation, "dilation")
        in_h, in_w = input.shape[-2:]
        kernel_h, kernel_w = weight.shape[-2:]
        total_h = dilation_h * (kernel_h - 1)
        total_w = dilation_w * (kernel_w - 1)
        top, left = total_h // 2, total_w // 2
        bottom, right = total_h - top, total_w - left
        sym_h, sym_w = max(top, bottom), max(left, right)
        out = Conv2d.apply(
            input, weight, bias, stride, (sym_h, sym_w), dilation, groups
        )
        trim_top, trim_left = sym_h - top, sym_w - left
        return out[..., trim_top : trim_top + in_h, trim_left : trim_left + in_w]
    return Conv2d.apply(input, weight, bias, stride, padding, dilation, groups)
