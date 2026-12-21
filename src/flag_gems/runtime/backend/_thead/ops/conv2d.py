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

from flag_gems.ops.conv2d import conv2d as _generic_conv2d
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dispatch policy
# ---------------------------------------------------------------------------

# Large enough for packed-weight reuse to amortize prepacking/cache lookup.
_WEIGHT_PREPACK_MIN_M = 32768
_MIN_PACKED_CI = 32

# Set before importing FlagGems to recover the original V5 dispatch.
_FLATTEN_K_4X4_ENABLED = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_4X4_FLATTEN_K", "1") != "0"
)

# Disable only V7 before importing FlagGems to reproduce V6 dispatch.
_SMALL_5X5_ENABLED = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_SMALL_5X5_FLATTEN_K", "1") != "0"
)

# Conservative V2 channels-last conversion policy, matching the shape family
# proven useful in the MThreads backend:
#   input=[64,32,210,210], weight=[64,32,5,5], stride=2, padding=1
_CL_CONVERT_MIN_M = 262144
_CL_CONVERT_MIN_CI = 32
_CL_CONVERT_MIN_KERNEL_AREA = 25

# Fused NCHW -> channels-last + zero-padding tile.
_FUSED_PAD_CL_BLOCK_HW = 32
_FUSED_PAD_CL_BLOCK_C = 64

# V10: independently tune the fused layout conversion for FP16/BF16.
# Read before importing FlagGems; 0 restores the exact V9 conversion path.
_CL_PAD_V10_ENABLED = os.environ.get("FLAG_GEMS_THEAD_CONV2D_CL_PAD_V10", "1") != "0"

# V14 is limited to one large 5x5 CO64 half-precision shape family.
# Set to 0 to run the proven V11 packed implicit-GEMM path.
_LARGE_5X5_CO64_V14_ENABLED = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_LARGE_5X5_CO64_V14", "1") != "0"
)
# Set to 1 to expose a V14 compilation/runtime error instead of falling back.
_LARGE_5X5_CO64_V14_STRICT = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_LARGE_5X5_CO64_V14_STRICT", "0") == "1"
)

# V16: flattened-M kernel for the same large 5x5 / Cin=32 / Cout=64 case.
# Disable V16 to return to the original V14 2-D tiled kernel.
_LARGE_5X5_CO64_V16_ENABLED = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_LARGE_5X5_CO64_V16", "1") != "0"
)
# Set to 1 to expose V16 compilation/runtime errors instead of falling back.
_LARGE_5X5_CO64_V16_STRICT = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_LARGE_5X5_CO64_V16_STRICT", "0") == "1"
)

# V17: tune only the flattened-M tile size for the large 5x5 CO64 path.
# Disable V17 to return to the proven V16 flattened-M configuration.
_LARGE_5X5_CO64_V17_ENABLED = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_LARGE_5X5_CO64_V17", "0") != "0"
)
# Set to 1 to expose V17 compilation/runtime errors instead of falling back.
_LARGE_5X5_CO64_V17_STRICT = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_LARGE_5X5_CO64_V17_STRICT", "0") == "1"
)


# V18: merge adjacent spatial taps into a K=64 dot product. The exact large
# 5x5 CO64 half-precision shape uses 12 paired dots plus one final K=32 dot.
# Disable V18 to return to the V16 flattened-M implementation by default.
_LARGE_5X5_CO64_V18_ENABLED = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_LARGE_5X5_CO64_V18", "1") != "0"
)
# Set to 1 to expose V18 compilation/runtime errors instead of falling back.
_LARGE_5X5_CO64_V18_STRICT = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_LARGE_5X5_CO64_V18_STRICT", "0") == "1"
)

# V3 fixed 3x3 path.  Keep it intentionally exact for the first experiment.
_SPECIAL_3X3_BLOCK_M = 128
_SPECIAL_3X3_BLOCK_K = 64
_SPECIAL_3X3_BLOCK_N = 32

# V4 tail / valid tiles.
_SPECIAL_3X3_TAIL_M = 16
_SPECIAL_3X3_VALID_M = 64

# id(weight) ->
#   (weakref(weight), tensor_version, shape, stride, packed_hwio_tensor)
_WEIGHT_PREPACK_CACHE = {}


def clear_conv2d_weight_prepack_cache():
    """Drop cached HWIO weights."""
    _WEIGHT_PREPACK_CACHE.clear()


def _normalize_2d(value, name):
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} must contain exactly 2 values")
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _conv2d_output_size(in_size, kernel_size, stride, padding, dilation):
    return (in_size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


def _resolve_fast_padding(
    input: torch.Tensor,
    weight: torch.Tensor,
    stride,
    padding,
    dilation,
):
    """
    Resolve padding for the optimized forward path.

    Returns symmetric (pad_h, pad_w), or None when this request should stay on
    the generic FlagGems implementation.
    """
    stride_h, stride_w = _normalize_2d(stride, "stride")
    dilation_h, dilation_w = _normalize_2d(dilation, "dilation")

    if not isinstance(padding, str):
        return _normalize_2d(padding, "padding")

    mode = padding.lower()
    if mode == "valid":
        return 0, 0

    if mode != "same":
        return None

    # torch.nn.functional.conv2d padding="same" only supports stride=1.
    if stride_h != 1 or stride_w != 1:
        return None

    kernel_h, kernel_w = weight.shape[-2:]
    total_h = dilation_h * (kernel_h - 1)
    total_w = dilation_w * (kernel_w - 1)

    # This optimized route handles symmetric SAME directly.
    # 3x3/5x5 with dilation=1 satisfy this.
    if total_h % 2 != 0 or total_w % 2 != 0:
        return None

    return total_h // 2, total_w // 2


def _get_prepacked_weight(weight: torch.Tensor) -> torch.Tensor:
    """
    Return cached contiguous HWIO weight.

    PyTorch weight:
        [CO, CI, KH, KW]  (OIHW)

    Packed weight:
        [KH, KW, CI, CO]  (HWIO)

    For each fixed (kh, kw), the implicit-GEMM B matrix is [CI, CO] with CO
    contiguous. Tensor._version invalidates the cache after in-place updates.
    """
    key = id(weight)
    version = int(getattr(weight, "_version", 0))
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
    _WEIGHT_PREPACK_CACHE[key] = (
        weight_ref,
        version,
        shape,
        stride,
        packed,
    )
    return packed


def _should_use_packed_weight(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
    stride,
    padding,
    dilation,
    groups,
):
    """V1 packed-weight policy, kept intact for the V2 experiment."""
    if input.ndim != 4 or weight.ndim != 4:
        return False

    if input.dtype not in (torch.float16, torch.bfloat16):
        return False

    if weight.dtype != input.dtype:
        return False

    if bias is not None and bias.dtype != input.dtype:
        return False

    if groups != 1:
        return False

    # V1/V2 starts from standard contiguous NCHW inputs.
    if not input.is_contiguous():
        return False

    # Keep training/backward on the generic implementation for now.
    if torch.is_grad_enabled() and (
        input.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        return False

    stride_h, stride_w = _normalize_2d(stride, "stride")
    dilation_h, dilation_w = _normalize_2d(dilation, "dilation")
    resolved_padding = _resolve_fast_padding(
        input,
        weight,
        stride,
        padding,
        dilation,
    )
    if resolved_padding is None:
        return False
    pad_h, pad_w = resolved_padding

    if dilation_h != 1 or dilation_w != 1:
        return False

    batch, in_channels, in_h, in_w = input.shape
    _, channels_per_group, kernel_h, kernel_w = weight.shape

    if in_channels != channels_per_group:
        return False

    if channels_per_group < _MIN_PACKED_CI:
        return False

    # Focus only on the benchmark families currently worth optimizing.
    if (kernel_h, kernel_w) not in ((3, 3), (5, 5)):
        return False

    out_h = _conv2d_output_size(
        in_h,
        kernel_h,
        stride_h,
        pad_h,
        dilation_h,
    )
    out_w = _conv2d_output_size(
        in_w,
        kernel_w,
        stride_w,
        pad_w,
        dilation_w,
    )

    if out_h <= 0 or out_w <= 0:
        return False

    return batch * out_h * out_w >= _WEIGHT_PREPACK_MIN_M


def _should_convert_input_to_channels_last(
    input: torch.Tensor,
    batch: int,
    out_h: int,
    out_w: int,
    channels_per_group: int,
    kernel_h: int,
    kernel_w: int,
    groups: int,
) -> bool:
    """
    V2 policy: pay one NCHW->CL copy only for large dense 5x5-style workloads.

    The optimized entry already restricts dtype to FP16/BF16.  This helper is
    intentionally shape-aware and excludes the 128x128 3x3 family.
    """
    if input.is_contiguous(memory_format=torch.channels_last):
        return False

    if not input.is_contiguous():
        return False

    if groups != 1:
        return False

    if channels_per_group < _CL_CONVERT_MIN_CI:
        return False

    if kernel_h * kernel_w < _CL_CONVERT_MIN_KERNEL_AREA:
        return False

    if batch * out_h * out_w < _CL_CONVERT_MIN_M:
        return False

    return True


def _should_use_special_3x3(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
    stride,
    padding,
    dilation,
    groups,
) -> bool:
    """
    V3 exact-shape fast path.

    First experiment intentionally targets only the benchmark family:
        N x 64 x 128 x 128
        32 x 64 x 3 x 3
        stride=1, padding=1, dilation=1, groups=1
        FP16/BF16

    Restricting the first version avoids regressions on p2/valid and makes the
    effect of the fixed nine-tap kernel easy to measure.
    """
    if input.ndim != 4 or weight.ndim != 4:
        return False

    if input.dtype not in (torch.float16, torch.bfloat16):
        return False

    if weight.dtype != input.dtype:
        return False

    if bias is not None and bias.dtype != input.dtype:
        return False

    if groups != 1:
        return False

    if not input.is_contiguous():
        return False

    if torch.is_grad_enabled() and (
        input.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        return False

    stride_h, stride_w = _normalize_2d(stride, "stride")
    dilation_h, dilation_w = _normalize_2d(dilation, "dilation")
    resolved_padding = _resolve_fast_padding(
        input,
        weight,
        stride,
        padding,
        dilation,
    )
    if resolved_padding is None:
        return False

    pad_h, pad_w = resolved_padding

    if (stride_h, stride_w) != (1, 1):
        return False

    if (dilation_h, dilation_w) != (1, 1):
        return False

    if (pad_h, pad_w) != (1, 1):
        return False

    batch, in_channels, in_h, in_w = input.shape
    out_channels, channels_per_group, kernel_h, kernel_w = weight.shape

    if in_channels != 64 or channels_per_group != 64:
        return False

    if out_channels != 32:
        return False

    if (kernel_h, kernel_w) != (3, 3):
        return False

    if (in_h, in_w) != (128, 128):
        return False

    out_h = _conv2d_output_size(in_h, 3, 1, 1, 1)
    out_w = _conv2d_output_size(in_w, 3, 1, 1, 1)

    # One program computes one complete M=128 output row.
    return out_h == 128 and out_w == _SPECIAL_3X3_BLOCK_M


def _special_3x3_common_eligible(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
    stride,
    dilation,
    groups,
) -> bool:
    """Common eligibility for the V3/V4 Cin64/Cout32 3x3 family."""
    if input.ndim != 4 or weight.ndim != 4:
        return False

    if input.dtype not in (torch.float16, torch.bfloat16):
        return False

    if weight.dtype != input.dtype:
        return False

    if bias is not None and bias.dtype != input.dtype:
        return False

    if groups != 1:
        return False

    if not input.is_contiguous():
        return False

    if torch.is_grad_enabled() and (
        input.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        return False

    stride_h, stride_w = _normalize_2d(stride, "stride")
    dilation_h, dilation_w = _normalize_2d(dilation, "dilation")

    if (stride_h, stride_w) != (1, 1):
        return False

    if (dilation_h, dilation_w) != (1, 1):
        return False

    batch, in_channels, in_h, in_w = input.shape
    out_channels, channels_per_group, kernel_h, kernel_w = weight.shape

    if in_channels != 64 or channels_per_group != 64:
        return False

    if out_channels != 32:
        return False

    if (kernel_h, kernel_w) != (3, 3):
        return False

    if (in_h, in_w) != (128, 128):
        return False

    return True


def _should_use_special_3x3_p2(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
    stride,
    padding,
    dilation,
    groups,
) -> bool:
    """V4 p2 route: 128x128 input -> 130x130 output."""
    if not _special_3x3_common_eligible(
        input,
        weight,
        bias,
        stride,
        dilation,
        groups,
    ):
        return False

    resolved_padding = _resolve_fast_padding(
        input,
        weight,
        stride,
        padding,
        dilation,
    )
    if resolved_padding != (2, 2):
        return False

    out_h = _conv2d_output_size(128, 3, 1, 2, 1)
    out_w = _conv2d_output_size(128, 3, 1, 2, 1)
    return out_h == 130 and out_w == 130


def _should_use_special_3x3_valid(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
    stride,
    padding,
    dilation,
    groups,
) -> bool:
    """V4 valid route: 128x128 input -> 126x126 output."""
    if not _special_3x3_common_eligible(
        input,
        weight,
        bias,
        stride,
        dilation,
        groups,
    ):
        return False

    resolved_padding = _resolve_fast_padding(
        input,
        weight,
        stride,
        padding,
        dilation,
    )
    if resolved_padding != (0, 0):
        return False

    out_h = _conv2d_output_size(128, 3, 1, 0, 1)
    out_w = _conv2d_output_size(128, 3, 1, 0, 1)
    return out_h == 126 and out_w == 126


# ---------------------------------------------------------------------------
# Fused NCHW -> channels-last + symmetric zero padding
# ---------------------------------------------------------------------------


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
    """
    Fuse:
        NCHW -> channels-last
        +
        symmetric zero padding

    y keeps logical PyTorch shape [N, C, padded_h, padded_w], but its physical
    strides are channels-last.  Padding zeros are written in this same pass.
    """
    pid_hw = tl.program_id(0)
    pid_c = tl.program_id(1)

    hw_lane = tl.arange(0, BLOCK_HW)
    c_lane = tl.arange(0, BLOCK_C)

    flat_hw = pid_hw * BLOCK_HW + hw_lane
    total_hw = batch * padded_h * padded_w
    hw_mask = flat_hw < total_hw

    hw_per_batch = padded_h * padded_w
    n = flat_hw // hw_per_batch
    rem = flat_hw - n * hw_per_batch
    ph = rem // padded_w
    pw = rem - ph * padded_w

    c = pid_c * BLOCK_C + c_lane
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

    value = tl.load(
        x_ptrs,
        mask=inside[:, None] & c_mask[None, :],
        other=0.0,
    )

    tl.store(
        y_ptrs,
        value,
        mask=hw_mask[:, None] & c_mask[None, :],
    )


# ---------------------------------------------------------------------------
# V10: half-precision fused NCHW -> channels-last + zero padding
# ---------------------------------------------------------------------------

# Keep the original HW-first tile as an autotune candidate. Also try reading
# contiguous NCHW rows as [C, HW], then transposing to [HW, C] for the store.
# Do not change the V9 FP32 conversion or any convolution compute kernel.
_CL_PAD_V10_CONFIGS = [
    triton.Config(
        {"BLOCK_HW": bhw, "BLOCK_C": bc, "TRANSPOSE_LOAD": trans},
        num_warps=warps,
        num_stages=1,
    )
    for bhw, bc, trans, warps in (
        (32, 64, False, 4),  # V9 tile/orientation, retained as a candidate
        (32, 32, False, 4),
        (64, 32, False, 4),
        (32, 32, True, 4),
        (32, 64, True, 4),
        (64, 32, True, 4),
        (64, 64, True, 4),
        (128, 32, True, 4),
        (128, 64, True, 4),
        (64, 32, True, 2),
        (64, 64, True, 8),
        (128, 32, True, 8),
    )
]


@libentry()
@triton.autotune(
    configs=_CL_PAD_V10_CONFIGS,
    key=["B", "C", "H", "W", "PH", "PW", "DTYPE_TAG"],
)
@triton.jit
def _nchw_to_channels_last_pad_v10_kernel(
    x_ptr,
    y_ptr,
    B: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    DTYPE_TAG: tl.constexpr,
    BLOCK_HW: tl.constexpr,
    BLOCK_C: tl.constexpr,
    TRANSPOSE_LOAD: tl.constexpr,
):
    """Dense NCHW -> dense NHWC storage, preserving logical NCHW shape.

    Each program owns a disjoint [BLOCK_HW, BLOCK_C] output tile. Padding
    zeros are written directly, with no separate fill or transpose launch.
    The caller guarantees dense layouts and nonnegative symmetric padding.
    """
    OH: tl.constexpr = H + 2 * PH
    OW: tl.constexpr = W + 2 * PW
    TOTAL: tl.constexpr = B * OH * OW
    EVEN_HW: tl.constexpr = TOTAL % BLOCK_HW == 0
    EVEN_C: tl.constexpr = C % BLOCK_C == 0

    m = tl.program_id(0) * BLOCK_HW + tl.arange(0, BLOCK_HW)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    n = m // (OH * OW)
    spatial = m % (OH * OW)
    if PH == 0 and PW == 0:
        # No H/W bounds comparisons or row/column division for valid.
        x_hw = n * C * H * W + spatial
        inside = m < TOTAL
    else:
        ih = spatial // OW - PH
        iw = spatial % OW - PW
        x_hw = n * C * H * W + ih * W + iw
        inside = (m < TOTAL) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    if TRANSPOSE_LOAD:
        # NCHW spatial dimension is contiguous: read [C, HW].
        xp = x_ptr + c[:, None] * (H * W) + x_hw[None, :]
        if PH == 0 and PW == 0 and EVEN_HW and EVEN_C:
            v = tl.load(xp)
        elif EVEN_C:
            v = tl.load(xp, mask=inside[None, :], other=0.0)
        else:
            v = tl.load(xp, mask=(c < C)[:, None] & inside[None, :], other=0.0)
        value = tl.trans(v)
    else:
        xp = x_ptr + x_hw[:, None] + c[None, :] * (H * W)
        if PH == 0 and PW == 0 and EVEN_HW and EVEN_C:
            value = tl.load(xp)
        elif EVEN_C:
            value = tl.load(xp, mask=inside[:, None], other=0.0)
        else:
            value = tl.load(xp, mask=inside[:, None] & (c < C)[None, :], other=0.0)

    # NHWC physical storage: channels are contiguous on output.
    yp = y_ptr + m[:, None] * C + c[None, :]
    if EVEN_HW and EVEN_C:
        tl.store(yp, value)
    elif EVEN_HW:
        tl.store(yp, value, mask=(c < C)[None, :])
    elif EVEN_C:
        tl.store(yp, value, mask=(m < TOTAL)[:, None])
    else:
        tl.store(yp, value, mask=(m < TOTAL)[:, None] & (c < C)[None, :])


def _should_use_cl_pad_v10(input: torch.Tensor, pad_h: int, pad_w: int) -> bool:
    """Conservative scope: only the measured half-precision layout families."""
    if not _CL_PAD_V10_ENABLED or input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if input.ndim != 4 or input.layout != torch.strided:
        return False
    if not input.is_contiguous() or input.is_neg():
        return False
    batch, channels, in_h, in_w = input.shape
    if (channels, in_h, in_w) == (64, 128, 128):
        if (pad_h, pad_w) not in ((0, 0), (1, 1), (2, 2)):
            return False
    elif (channels, in_h, in_w) in ((32, 210, 210), (64, 210, 210)):
        if (pad_h, pad_w) not in ((1, 1), (2, 2)):
            return False
    else:
        return False
    # Keep all generated element offsets in the signed int32 range, including
    # masked lanes in the final HW/channel tile. Larger inputs keep V9.
    max_offset = (
        batch * (in_h + 2 * pad_h) * (in_w + 2 * pad_w) + 128
    ) * channels + 64 * in_h * in_w
    return 0 < batch and max_offset < 2**31


def _nchw_to_padded_channels_last(
    input: torch.Tensor,
    pad_h: int,
    pad_w: int,
) -> torch.Tensor:
    """Return channels-last [N,C,H+2P,W+2P] with fused copy + zero padding."""
    batch, channels, in_h, in_w = input.shape

    padded_h = in_h + 2 * pad_h
    padded_w = in_w + 2 * pad_w

    output = torch.empty(
        (batch, channels, padded_h, padded_w),
        device=input.device,
        dtype=input.dtype,
        memory_format=torch.channels_last,
    )

    if _should_use_cl_pad_v10(input, pad_h, pad_w):
        grid_v10 = lambda meta: (
            triton.cdiv(batch * padded_h * padded_w, meta["BLOCK_HW"]),
            triton.cdiv(channels, meta["BLOCK_C"]),
        )
        _nchw_to_channels_last_pad_v10_kernel[grid_v10](
            input,
            output,
            B=batch,
            C=channels,
            H=in_h,
            W=in_w,
            PH=pad_h,
            PW=pad_w,
            DTYPE_TAG=0 if input.dtype == torch.float16 else 1,
        )
        logger.debug("GEMS_THEAD CONV2D V10_CL_PAD_AUTOTUNE")
        return output

    grid = (
        triton.cdiv(
            batch * padded_h * padded_w,
            _FUSED_PAD_CL_BLOCK_HW,
        ),
        triton.cdiv(
            channels,
            _FUSED_PAD_CL_BLOCK_C,
        ),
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


# ---------------------------------------------------------------------------
# V3 fixed 3x3 / Cin64 / Cout32 / OW128 path
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def conv2d_forward_3x3s1_p1_m128_k64_n32_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    bias_ptr,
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
    HAS_BIAS: tl.constexpr,
):
    """
    Exact V3 kernel for:
        X logical shape: [N, 64, 130, 130] channels-last, already p1 padded
        W packed HWIO:   [3, 3, 64, 32]
        Y logical shape: [N, 32, 128, 128] channels-last

    One program computes one full output row:
        A: [128, 64]
        B: [64, 32]
        C: [128, 32]

    The nine 3x3 taps are explicitly unrolled.  There is no K loop, no spatial
    bounds mask, and no CI/CO tail mask for this exact shape.
    """
    pid_row = tl.program_id(0)

    # Exactly 128 output rows per image.
    n = pid_row // 128
    oh = pid_row - n * 128

    ow = tl.arange(0, 128)
    ci = tl.arange(0, 64)
    co = tl.arange(0, 32)

    acc = tl.zeros((128, 32), dtype=tl.float32)

    # tap (0, 0)
    x00_ptrs = (
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w
    )
    w00_ptrs = (
        packed_w_ptr
        + 0 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    x00 = tl.load(x00_ptrs)
    w00 = tl.load(w00_ptrs)
    acc += tl.dot(x00, w00, allow_tf32=False)

    # tap (0, 1)
    x01_ptrs = (
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w
    )
    w01_ptrs = (
        packed_w_ptr
        + 0 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    x01 = tl.load(x01_ptrs)
    w01 = tl.load(w01_ptrs)
    acc += tl.dot(x01, w01, allow_tf32=False)

    # tap (0, 2)
    x02_ptrs = (
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w
    )
    w02_ptrs = (
        packed_w_ptr
        + 0 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    x02 = tl.load(x02_ptrs)
    w02 = tl.load(w02_ptrs)
    acc += tl.dot(x02, w02, allow_tf32=False)

    # tap (1, 0)
    x10_ptrs = (
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w
    )
    w10_ptrs = (
        packed_w_ptr
        + 1 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    x10 = tl.load(x10_ptrs)
    w10 = tl.load(w10_ptrs)
    acc += tl.dot(x10, w10, allow_tf32=False)

    # tap (1, 1)
    x11_ptrs = (
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w
    )
    w11_ptrs = (
        packed_w_ptr
        + 1 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    x11 = tl.load(x11_ptrs)
    w11 = tl.load(w11_ptrs)
    acc += tl.dot(x11, w11, allow_tf32=False)

    # tap (1, 2)
    x12_ptrs = (
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w
    )
    w12_ptrs = (
        packed_w_ptr
        + 1 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    x12 = tl.load(x12_ptrs)
    w12 = tl.load(w12_ptrs)
    acc += tl.dot(x12, w12, allow_tf32=False)

    # tap (2, 0)
    x20_ptrs = (
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w
    )
    w20_ptrs = (
        packed_w_ptr
        + 2 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    x20 = tl.load(x20_ptrs)
    w20 = tl.load(w20_ptrs)
    acc += tl.dot(x20, w20, allow_tf32=False)

    # tap (2, 1)
    x21_ptrs = (
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w
    )
    w21_ptrs = (
        packed_w_ptr
        + 2 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    x21 = tl.load(x21_ptrs)
    w21 = tl.load(w21_ptrs)
    acc += tl.dot(x21, w21, allow_tf32=False)

    # tap (2, 2)
    x22_ptrs = (
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w
    )
    w22_ptrs = (
        packed_w_ptr
        + 2 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    x22 = tl.load(x22_ptrs)
    w22 = tl.load(w22_ptrs)
    acc += tl.dot(x22, w22, allow_tf32=False)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + co).to(tl.float32)
        acc += bias[None, :]

    y_ptrs = (
        y_ptr
        + n * y_stride_n
        + co[None, :] * y_stride_c
        + oh * y_stride_h
        + ow[:, None] * y_stride_w
    )
    tl.store(y_ptrs, acc)


def _special_3x3_forward(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
) -> torch.Tensor:
    """
    V3 specialized forward for the exact 128x128 p1 benchmark family.
    """
    batch = input.shape[0]

    # p1 is materialized explicitly.  The convolution kernel therefore sees
    # a fully valid [N,64,130,130] channels-last input and needs no H/W masks.
    padded_input = _nchw_to_padded_channels_last(
        input,
        1,
        1,
    )

    packed_weight = _get_prepacked_weight(weight)

    output = torch.empty(
        (batch, 32, 128, 128),
        device=input.device,
        dtype=input.dtype,
        memory_format=torch.channels_last,
    )

    has_bias = bias is not None
    bias_ptr = bias if has_bias else output

    # One program per (N, OH) row.  Each program produces all 128 output-width
    # positions and all 32 output channels.
    grid = (batch * 128,)

    conv2d_forward_3x3s1_p1_m128_k64_n32_kernel[grid](
        padded_input,
        packed_weight,
        output,
        bias_ptr,
        *padded_input.stride(),
        *packed_weight.stride(),
        *output.stride(),
        HAS_BIAS=has_bias,
        num_warps=4,
        num_stages=2,
    )

    return output


# ---------------------------------------------------------------------------
# V4 fixed 3x3 extensions: p2 / valid
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def conv2d_forward_3x3s1_p2_main_m128_k64_n32_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    bias_ptr,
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
    HAS_BIAS: tl.constexpr,
):
    """
    V4 p2 main block.

    Input is already padded and channels-last:
        X: [N, 64, 132, 132]
    Output:
        Y: [N, 32, 130, 130]

    One program computes ow=[0,127] for one (N, OH) row.
    """
    pid_row = tl.program_id(0)

    n = pid_row // 130
    oh = pid_row - n * 130

    ow = tl.arange(0, 128)
    ci = tl.arange(0, 64)
    co = tl.arange(0, 32)

    acc = tl.zeros((128, 32), dtype=tl.float32)

    # (0,0)
    x00 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w
    )
    w00 = tl.load(
        packed_w_ptr
        + 0 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x00, w00, allow_tf32=False)

    # (0,1)
    x01 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w
    )
    w01 = tl.load(
        packed_w_ptr
        + 0 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x01, w01, allow_tf32=False)

    # (0,2)
    x02 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w
    )
    w02 = tl.load(
        packed_w_ptr
        + 0 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x02, w02, allow_tf32=False)

    # (1,0)
    x10 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w
    )
    w10 = tl.load(
        packed_w_ptr
        + 1 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x10, w10, allow_tf32=False)

    # (1,1)
    x11 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w
    )
    w11 = tl.load(
        packed_w_ptr
        + 1 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x11, w11, allow_tf32=False)

    # (1,2)
    x12 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w
    )
    w12 = tl.load(
        packed_w_ptr
        + 1 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x12, w12, allow_tf32=False)

    # (2,0)
    x20 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w
    )
    w20 = tl.load(
        packed_w_ptr
        + 2 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x20, w20, allow_tf32=False)

    # (2,1)
    x21 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w
    )
    w21 = tl.load(
        packed_w_ptr
        + 2 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x21, w21, allow_tf32=False)

    # (2,2)
    x22 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w
    )
    w22 = tl.load(
        packed_w_ptr
        + 2 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x22, w22, allow_tf32=False)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + co).to(tl.float32)
        acc += bias[None, :]

    y_ptrs = (
        y_ptr
        + n * y_stride_n
        + co[None, :] * y_stride_c
        + oh * y_stride_h
        + ow[:, None] * y_stride_w
    )
    tl.store(y_ptrs, acc)


@libentry()
@triton.jit
def conv2d_forward_3x3s1_p2_tail2_m16_k64_n32_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    bias_ptr,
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
    HAS_BIAS: tl.constexpr,
):
    """
    Logical two-column p2 tail.

    tl.dot backends commonly prefer M>=16, so this uses an M16 accumulator and
    masks every lane except ow=128,129.  The extra lanes never load/store.
    """
    pid_row = tl.program_id(0)

    n = pid_row // 130
    oh = pid_row - n * 130

    lane = tl.arange(0, 16)
    ow = 128 + lane
    valid = ow < 130

    ci = tl.arange(0, 64)
    co = tl.arange(0, 32)

    acc = tl.zeros((16, 32), dtype=tl.float32)

    # Nine taps. Invalid M lanes load zero.
    x00 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w00 = tl.load(
        packed_w_ptr
        + 0 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x00, w00, allow_tf32=False)

    x01 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w01 = tl.load(
        packed_w_ptr
        + 0 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x01, w01, allow_tf32=False)

    x02 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w02 = tl.load(
        packed_w_ptr
        + 0 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x02, w02, allow_tf32=False)

    x10 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w10 = tl.load(
        packed_w_ptr
        + 1 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x10, w10, allow_tf32=False)

    x11 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w11 = tl.load(
        packed_w_ptr
        + 1 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x11, w11, allow_tf32=False)

    x12 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w12 = tl.load(
        packed_w_ptr
        + 1 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x12, w12, allow_tf32=False)

    x20 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w20 = tl.load(
        packed_w_ptr
        + 2 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x20, w20, allow_tf32=False)

    x21 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w21 = tl.load(
        packed_w_ptr
        + 2 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x21, w21, allow_tf32=False)

    x22 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w22 = tl.load(
        packed_w_ptr
        + 2 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x22, w22, allow_tf32=False)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + co).to(tl.float32)
        acc += bias[None, :]

    y_ptrs = (
        y_ptr
        + n * y_stride_n
        + co[None, :] * y_stride_c
        + oh * y_stride_h
        + ow[:, None] * y_stride_w
    )
    tl.store(y_ptrs, acc, mask=valid[:, None])


def _special_3x3_p2_forward(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
) -> torch.Tensor:
    """V4 p2: M128 main + logical 2-column tail."""
    batch = input.shape[0]

    padded_input = _nchw_to_padded_channels_last(
        input,
        2,
        2,
    )
    packed_weight = _get_prepacked_weight(weight)

    output = torch.empty(
        (batch, 32, 130, 130),
        device=input.device,
        dtype=input.dtype,
        memory_format=torch.channels_last,
    )

    has_bias = bias is not None
    bias_ptr = bias if has_bias else output
    grid_rows = (batch * 130,)

    conv2d_forward_3x3s1_p2_main_m128_k64_n32_kernel[grid_rows](
        padded_input,
        packed_weight,
        output,
        bias_ptr,
        *padded_input.stride(),
        *packed_weight.stride(),
        *output.stride(),
        HAS_BIAS=has_bias,
        num_warps=4,
        num_stages=2,
    )

    conv2d_forward_3x3s1_p2_tail2_m16_k64_n32_kernel[grid_rows](
        padded_input,
        packed_weight,
        output,
        bias_ptr,
        *padded_input.stride(),
        *packed_weight.stride(),
        *output.stride(),
        HAS_BIAS=has_bias,
        num_warps=4,
        num_stages=2,
    )

    return output


@libentry()
@triton.jit
def conv2d_forward_3x3s1_valid_m64_k64_n32_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    bias_ptr,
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
    HAS_BIAS: tl.constexpr,
):
    """
    V4 valid path.

    X: [N,64,128,128] channels-last
    Y: [N,32,126,126] channels-last

    Two M64 programs cover each output row:
        tile 0: ow=[0,63]
        tile 1: ow=[64,127], with ow>=126 masked
    """
    pid = tl.program_id(0)

    tile = pid % 2
    row_id = pid // 2

    n = row_id // 126
    oh = row_id - n * 126

    ow = tile * 64 + tl.arange(0, 64)
    valid = ow < 126

    ci = tl.arange(0, 64)
    co = tl.arange(0, 32)

    acc = tl.zeros((64, 32), dtype=tl.float32)

    x00 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w00 = tl.load(
        packed_w_ptr
        + 0 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x00, w00, allow_tf32=False)

    x01 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w01 = tl.load(
        packed_w_ptr
        + 0 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x01, w01, allow_tf32=False)

    x02 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 0) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w02 = tl.load(
        packed_w_ptr
        + 0 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x02, w02, allow_tf32=False)

    x10 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w10 = tl.load(
        packed_w_ptr
        + 1 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x10, w10, allow_tf32=False)

    x11 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w11 = tl.load(
        packed_w_ptr
        + 1 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x11, w11, allow_tf32=False)

    x12 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 1) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w12 = tl.load(
        packed_w_ptr
        + 1 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x12, w12, allow_tf32=False)

    x20 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 0) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w20 = tl.load(
        packed_w_ptr
        + 2 * pw_stride_h
        + 0 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x20, w20, allow_tf32=False)

    x21 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 1) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w21 = tl.load(
        packed_w_ptr
        + 2 * pw_stride_h
        + 1 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x21, w21, allow_tf32=False)

    x22 = tl.load(
        x_ptr
        + n * x_stride_n
        + ci[None, :] * x_stride_c
        + (oh + 2) * x_stride_h
        + (ow[:, None] + 2) * x_stride_w,
        mask=valid[:, None],
        other=0.0,
    )
    w22 = tl.load(
        packed_w_ptr
        + 2 * pw_stride_h
        + 2 * pw_stride_w
        + ci[:, None] * pw_stride_i
        + co[None, :] * pw_stride_o
    )
    acc += tl.dot(x22, w22, allow_tf32=False)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + co).to(tl.float32)
        acc += bias[None, :]

    y_ptrs = (
        y_ptr
        + n * y_stride_n
        + co[None, :] * y_stride_c
        + oh * y_stride_h
        + ow[:, None] * y_stride_w
    )
    tl.store(y_ptrs, acc, mask=valid[:, None])


def _special_3x3_valid_forward(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
) -> torch.Tensor:
    """V4 valid: M64 + M64, with the second tile masking two lanes."""
    batch = input.shape[0]

    # pad=0 makes this a pure NCHW -> channels-last conversion.
    cl_input = _nchw_to_padded_channels_last(
        input,
        0,
        0,
    )
    packed_weight = _get_prepacked_weight(weight)

    output = torch.empty(
        (batch, 32, 126, 126),
        device=input.device,
        dtype=input.dtype,
        memory_format=torch.channels_last,
    )

    has_bias = bias is not None
    bias_ptr = bias if has_bias else output

    # 2 M64 tiles for every (N, OH) row.
    grid = (batch * 126 * 2,)

    conv2d_forward_3x3s1_valid_m64_k64_n32_kernel[grid](
        cl_input,
        packed_weight,
        output,
        bias_ptr,
        *cl_input.stride(),
        *packed_weight.stride(),
        *output.stride(),
        HAS_BIAS=has_bias,
        num_warps=4,
        num_stages=2,
    )

    return output


# ---------------------------------------------------------------------------
# Packed implicit-GEMM convolution
# ---------------------------------------------------------------------------

# V5 targeted search space:
#   * retain the conservative V1-V4 candidates
#   * add N16 tiles for the large Cout=16 5x5 cases
#   * add low-stage N64 tiles for the large Cout=64 5x5 cases
#   * still avoid M64xN64 / larger 4096+ element fp32 accumulators
_PACKED_FORWARD_CONFIGS = [
    # ------------------------------------------------------------------
    # Baseline / V1-V4 candidates retained for regression safety.
    # ------------------------------------------------------------------
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 32,
            "BLOCK_CO": 32,
            "BLOCK_CI": 32,
        },
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 32,
            "BLOCK_CO": 32,
            "BLOCK_CI": 32,
        },
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 64,
            "BLOCK_CO": 32,
            "BLOCK_CI": 32,
        },
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 32,
            "BLOCK_CO": 64,
            "BLOCK_CI": 32,
        },
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 32,
            "BLOCK_CO": 32,
            "BLOCK_CI": 64,
        },
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 64,
            "BLOCK_CO": 32,
            "BLOCK_CI": 64,
        },
        num_warps=4,
        num_stages=2,
    ),
    # ------------------------------------------------------------------
    # V5: Cout=16 targeted candidates.
    #
    # The remaining large "same" benchmark has Cout=16.  BLOCK_CO=32
    # computes/holds twice as many output channels as are actually needed.
    # N16 candidates reduce accumulator/register footprint substantially.
    # ------------------------------------------------------------------
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 32,
            "BLOCK_CO": 16,
            "BLOCK_CI": 32,
        },
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 64,
            "BLOCK_CO": 16,
            "BLOCK_CI": 32,
        },
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 64,
            "BLOCK_CO": 16,
            "BLOCK_CI": 32,
        },
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 128,
            "BLOCK_CO": 16,
            "BLOCK_CI": 32,
        },
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 32,
            "BLOCK_CO": 16,
            "BLOCK_CI": 64,
        },
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 64,
            "BLOCK_CO": 16,
            "BLOCK_CI": 64,
        },
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 128,
            "BLOCK_CO": 16,
            "BLOCK_CI": 64,
        },
        num_warps=4,
        num_stages=1,
    ),
    # ------------------------------------------------------------------
    # V5: Cout=64 targeted candidates.
    #
    # Avoid M64xN64 (4096 fp32 accumulators).  The new stage-1 variants
    # intentionally favor lower register/pipeline pressure.
    # ------------------------------------------------------------------
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 16,
            "BLOCK_CO": 64,
            "BLOCK_CI": 32,
        },
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 32,
            "BLOCK_CO": 64,
            "BLOCK_CI": 16,
        },
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {
            "BLOCK_NI_HO_WO": 32,
            "BLOCK_CO": 64,
            "BLOCK_CI": 32,
        },
        num_warps=4,
        num_stages=1,
    ),
]


@libentry()
@triton.autotune(
    configs=_PACKED_FORWARD_CONFIGS,
    key=[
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
    ],
)
@triton.jit
def conv2d_forward_packed_kernel(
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
    channels_per_group: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    CHECK_SPATIAL_BOUNDS: tl.constexpr,
    BLOCK_NI_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    """
    Packed-weight implicit GEMM.

    A: [BLOCK_M, BLOCK_K] from input
    B: [BLOCK_K, BLOCK_N] from packed HWIO weight
    C: [BLOCK_M, BLOCK_N] output

    V2 large-5x5 path gives this kernel a pre-padded channels-last input:
      * x_stride_c == 1
      * pad_h == pad_w == 0
      * CHECK_SPATIAL_BOUNDS == False

    Therefore all per-tap H/W range checks are compiled out on that route.
    """
    pid_m = tl.program_id(0)
    pid_co = tl.program_id(1)

    m = pid_m * BLOCK_NI_HO_WO + tl.arange(0, BLOCK_NI_HO_WO)
    co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)

    out_hw = out_h * out_w
    n = m // out_hw
    hw = m - n * out_hw
    oh = hw // out_w
    ow = hw - oh * out_w

    acc = tl.zeros(
        (BLOCK_NI_HO_WO, BLOCK_CO),
        dtype=tl.float32,
    )

    k_blocks: tl.constexpr = (channels_per_group + BLOCK_CI - 1) // BLOCK_CI

    for r in range(kernel_h * kernel_w * k_blocks):
        kb = r % k_blocks
        tap = r // k_blocks
        kh = tap // kernel_w
        kw = tap - kh * kernel_w

        ci = kb * BLOCK_CI + tl.arange(0, BLOCK_CI)

        ih = oh * stride_h + kh - pad_h
        iw = ow * stride_w + kw - pad_w

        x_ptrs = (
            x_ptr
            + n[:, None] * x_stride_n
            + ci[None, :] * x_stride_c
            + ih[:, None] * x_stride_h
            + iw[:, None] * x_stride_w
        )

        w_ptrs = (
            packed_w_ptr
            + kh * pw_stride_h
            + kw * pw_stride_w
            + ci[:, None] * pw_stride_i
            + co[None, :] * pw_stride_o
        )

        base_x_mask = (n < batch)[:, None] & (ci < channels_per_group)[None, :]

        if CHECK_SPATIAL_BOUNDS:
            x_mask = (
                base_x_mask
                & (ih >= 0)[:, None]
                & (ih < in_h)[:, None]
                & (iw >= 0)[:, None]
                & (iw < in_w)[:, None]
            )
        else:
            x_mask = base_x_mask

        w_mask = (ci < channels_per_group)[:, None] & (co < out_channels)[None, :]

        x_tile = tl.load(
            x_ptrs,
            mask=x_mask,
            other=0.0,
        )
        w_tile = tl.load(
            w_ptrs,
            mask=w_mask,
            other=0.0,
        )

        acc += tl.dot(
            x_tile,
            w_tile,
            allow_tf32=False,
        )

    if HAS_BIAS:
        bias = tl.load(
            bias_ptr + co,
            mask=co < out_channels,
            other=0.0,
        ).to(tl.float32)
        acc += bias[None, :]

    y_ptrs = (
        y_ptr
        + n[:, None] * y_stride_n
        + co[None, :] * y_stride_c
        + oh[:, None] * y_stride_h
        + ow[:, None] * y_stride_w
    )

    y_mask = (n < batch)[:, None] & (co < out_channels)[None, :]

    tl.store(
        y_ptrs,
        acc,
        mask=y_mask,
    )


def _packed_conv2d_forward(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
    stride,
    padding,
    dilation,
):
    """
    Execute V1 packed path or V2 fused-CL 5x5 path.

    Original output H/W are always computed from the user's original input and
    padding.  If V2 preprocessing is selected, padding is materialized in the
    channels-last input and the convolution itself uses effective padding=0.
    """
    stride_h, stride_w = _normalize_2d(stride, "stride")
    dilation_h, dilation_w = _normalize_2d(dilation, "dilation")

    resolved_padding = _resolve_fast_padding(
        input,
        weight,
        stride,
        padding,
        dilation,
    )
    if resolved_padding is None:
        # Defensive fallback; dispatch should already have rejected this.
        return _generic_conv2d(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            1,
        )

    pad_h, pad_w = resolved_padding

    batch, channels_per_group, in_h, in_w = input.shape
    out_channels, _, kernel_h, kernel_w = weight.shape

    out_h = _conv2d_output_size(
        in_h,
        kernel_h,
        stride_h,
        pad_h,
        dilation_h,
    )
    out_w = _conv2d_output_size(
        in_w,
        kernel_w,
        stride_w,
        pad_w,
        dilation_w,
    )

    convert_input_to_cl = _should_convert_input_to_channels_last(
        input,
        batch,
        out_h,
        out_w,
        channels_per_group,
        kernel_h,
        kernel_w,
        1,
    )

    forward_input = input
    forward_in_h = in_h
    forward_in_w = in_w
    forward_pad_h = pad_h
    forward_pad_w = pad_w
    check_spatial_bounds = True

    if convert_input_to_cl:
        # One Triton preprocessing launch performs both layout conversion and
        # symmetric zero-padding.  pad=0 is also supported and becomes a pure
        # NCHW->channels-last copy.
        forward_input = _nchw_to_padded_channels_last(
            input,
            pad_h,
            pad_w,
        )
        forward_in_h = in_h + 2 * pad_h
        forward_in_w = in_w + 2 * pad_w
        forward_pad_h = 0
        forward_pad_w = 0

        # Because every original padding value is now explicitly present in the
        # input buffer, every receptive field for the original output shape is
        # spatially valid.  Compile all spatial checks out of the conv kernel.
        check_spatial_bounds = False

    # Match the MThreads optimization idea: CO is the N dimension of the
    # implicit GEMM, so channels-last output makes CO stores contiguous.
    #
    # For V1 3x3 we keep NCHW output to isolate V2 behavior and avoid changing
    # the already-measured first version.
    if convert_input_to_cl:
        output = torch.empty(
            (batch, out_channels, out_h, out_w),
            device=input.device,
            dtype=input.dtype,
            memory_format=torch.channels_last,
        )
    else:
        output = torch.empty(
            (batch, out_channels, out_h, out_w),
            device=input.device,
            dtype=input.dtype,
        )

    packed_weight = _get_prepacked_weight(weight)

    grid = lambda meta: (
        triton.cdiv(
            batch * out_h * out_w,
            meta["BLOCK_NI_HO_WO"],
        ),
        triton.cdiv(
            out_channels,
            meta["BLOCK_CO"],
        ),
    )

    has_bias = bias is not None
    # When HAS_BIAS=False, this pointer is specialized away and never loaded.
    bias_ptr = bias if has_bias else output

    conv2d_forward_packed_kernel[grid](
        forward_input,
        packed_weight,
        output,
        bias_ptr,
        batch,
        forward_in_h,
        forward_in_w,
        out_channels,
        out_h,
        out_w,
        *forward_input.stride(),
        *packed_weight.stride(),
        *output.stride(),
        channels_per_group,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        forward_pad_h,
        forward_pad_w,
        HAS_BIAS=has_bias,
        CHECK_SPATIAL_BOUNDS=check_spatial_bounds,
    )

    return output


def conv2d_would_use_special_3x3(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Report whether this call takes the V3 fixed 3x3 M128/K64/N32 path."""
    return _should_use_special_3x3(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
    )


def conv2d_would_use_special_3x3_p2(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Report whether V4 p2 M128+tail2 is selected."""
    return _should_use_special_3x3_p2(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
    )


def conv2d_would_use_special_3x3_valid(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Report whether V4 valid M64+M64(masked) is selected."""
    return _should_use_special_3x3_valid(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
    )


def conv2d_v5_targeted_autotune_family(weight: torch.Tensor) -> str:
    """
    Describe the V5 packed-kernel autotune focus for this weight.

    This helper is only for benchmark/debug output; Triton's autotuner still
    sees the full retained candidate list and selects the measured winner.
    """
    if weight.ndim != 4:
        return "generic"

    out_channels = int(weight.shape[0])

    if out_channels == 16:
        return "Cout16: prioritize BLOCK_CO=16, M=32/64/128, K=32/64"

    if out_channels == 64:
        return "Cout64: prioritize N64 with M=16/32, K=16/32, stages=1"

    return "baseline packed autotune candidates"


# ---------------------------------------------------------------------------
# V14: large 5x5 / Cin=32 / Cout=64 / stride=2 / padding=1.
#
# This revision deliberately avoids tl.gather. The previous draft gathered
# 25 views from a large per-program patch tensor; that is a backend-sensitive
# operation and can fail compilation or create excessive register pressure.
# Instead, this kernel uses 2-D output tiles and ordinary coalesced tl.load
# operations for each tap. The V11 packed route is retained as a safe fallback.
# ---------------------------------------------------------------------------

_LARGE_5X5_CO64_V14_CONFIGS = [
    triton.Config(
        {"TILE_H": 4, "TILE_W": 8, "BM": 32, "BN": 16},
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {"TILE_H": 4, "TILE_W": 8, "BM": 32, "BN": 32},
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {"TILE_H": 4, "TILE_W": 8, "BM": 32, "BN": 64},
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {"TILE_H": 8, "TILE_W": 8, "BM": 64, "BN": 16},
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {"TILE_H": 8, "TILE_W": 8, "BM": 64, "BN": 32},
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {"TILE_H": 8, "TILE_W": 8, "BM": 64, "BN": 64},
        num_warps=4,
        num_stages=1,
    ),
]


@libentry()
@triton.autotune(
    configs=_LARGE_5X5_CO64_V14_CONFIGS,
    key=["IS_BF16"],
)
@triton.jit
def conv2d_forward_large_5x5_co64_v14_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    IS_BF16: tl.constexpr,
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """2-D output tiled 5x5 convolution using packed HWIO weights.

    Input is padded NHWC [64, 212, 212, 32].
    Packed weights are HWIO [5, 5, 32, 64].
    Output is NHWC [64, 104, 104, 64].

    Each program computes TILE_H x TILE_W adjacent output positions and BN
    output channels. It uses ordinary masked-free loads for each of the 25
    taps; no tl.gather, dynamic loop, or intermediate patch tensor is used.
    """
    CI: tl.constexpr = 32
    CO: tl.constexpr = 64
    IH_PAD: tl.constexpr = 212
    IW_PAD: tl.constexpr = 212
    OH: tl.constexpr = 104
    OW: tl.constexpr = 104
    SH: tl.constexpr = 2

    TILES_H: tl.constexpr = OH // TILE_H
    TILES_W: tl.constexpr = OW // TILE_W

    tile_linear = tl.program_id(0) % (TILES_H * TILES_W)
    batch_id = tl.program_id(0) // (TILES_H * TILES_W)
    tile_h_id = tile_linear // TILES_W
    tile_w_id = tile_linear - tile_h_id * TILES_W

    lane = tl.arange(0, BM)
    local_h = lane // TILE_W
    local_w = lane - local_h * TILE_W
    out_h = tile_h_id * TILE_H + local_h
    out_w = tile_w_id * TILE_W + local_w
    out_m = (batch_id * OH + out_h) * OW + out_w

    ci = tl.arange(0, CI)
    co = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    input_base = x_ptr + batch_id * IH_PAD * IW_PAD * CI
    weight_base = packed_w_ptr
    for kh in tl.static_range(0, 5):
        for kw in tl.static_range(0, 5):
            input_ptrs = (
                input_base
                + (
                    (tile_h_id * TILE_H * SH + local_h * SH + kh) * IW_PAD
                    + tile_w_id * TILE_W * SH
                    + local_w * SH
                    + kw
                )[:, None]
                * CI
                + ci[None, :]
            )
            weight_ptrs = (
                weight_base + (kh * 5 + kw) * CI * CO + ci[:, None] * CO + co[None, :]
            )
            a = tl.load(input_ptrs)
            b = tl.load(weight_ptrs)
            acc = tl.dot(a, b, acc, allow_tf32=False)

    output_ptrs = y_ptr + out_m[:, None] * CO + co[None, :]
    tl.store(output_ptrs, acc)


def _should_use_large_5x5_co64_v14(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
    stride,
    padding,
    dilation,
    groups,
) -> bool:
    """Match only the measured large 5x5 CO64 half-precision case."""
    if not _LARGE_5X5_CO64_V14_ENABLED:
        return False
    if input.ndim != 4 or weight.ndim != 4:
        return False
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if weight.dtype != input.dtype or weight.device != input.device:
        return False
    if groups != 1 or bias is not None:
        return False
    if input.layout != torch.strided or weight.layout != torch.strided:
        return False
    if not input.is_contiguous() or not weight.is_contiguous():
        return False
    if input.is_neg() or weight.is_neg():
        return False
    if torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad):
        return False
    if tuple(input.shape) != (64, 32, 210, 210):
        return False
    if tuple(weight.shape) != (64, 32, 5, 5):
        return False
    if _normalize_2d(stride, "stride") != (2, 2):
        return False
    if _normalize_2d(dilation, "dilation") != (1, 1):
        return False
    return _resolve_fast_padding(input, weight, stride, padding, dilation) == (1, 1)


def _large_5x5_co64_v14_forward(
    input: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Run V10 preprocessing followed by the V14 2-D tiled kernel."""
    try:
        padded_input = _nchw_to_padded_channels_last(input, 1, 1)
        try:
            weight._version
        except RuntimeError:
            packed_weight = weight.permute(2, 3, 1, 0).contiguous()
        else:
            packed_weight = _get_prepacked_weight(weight)

        output = torch.empty(
            (64, 64, 104, 104),
            dtype=input.dtype,
            device=input.device,
            memory_format=torch.channels_last,
        )
        grid = lambda meta: (
            64 * (104 // meta["TILE_H"]) * (104 // meta["TILE_W"]),
            triton.cdiv(64, meta["BN"]),
        )
        conv2d_forward_large_5x5_co64_v14_kernel[grid](
            padded_input,
            packed_weight,
            output,
            IS_BF16=input.dtype == torch.bfloat16,
        )
        return output
    except Exception as exc:
        if _LARGE_5X5_CO64_V14_STRICT:
            raise
        logger.warning(
            "THead Conv2d V14 failed; falling back to V11 packed path: %s",
            exc,
        )
        return _packed_conv2d_forward(
            input,
            weight,
            None,
            stride=2,
            padding=1,
            dilation=1,
        )


def conv2d_would_use_large_5x5_co64_v14(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Debug helper for the exact V14 large-5x5 CO64 dispatch family."""
    return _should_use_large_5x5_co64_v14(
        input, weight, bias, stride, padding, dilation, groups
    )


# ---------------------------------------------------------------------------
# V18: paired-K flattened-M large 5x5 / Cin=32 / Cout=64 / s2 / p1.
#
# V16 performs 25 independent [BM,32] x [32,64] dot products. V18 pairs
# adjacent filter taps along the reduction dimension: two [BM,32] input
# fragments and two [32,64] weight fragments are addressed as one logical
# [BM,64] x [64,64] dot. This gives 12 K=64 dots plus one final K=32 dot.
#
# The input conversion, packed HWIO weights, flattened M, output layout and
# FP32 accumulation remain the same as V16. V16 is the fallback path.
# ---------------------------------------------------------------------------

_LARGE_5X5_CO64_V18_CONFIGS = [
    triton.Config({"BM": 64}, num_warps=4, num_stages=1),
    triton.Config({"BM": 128}, num_warps=4, num_stages=1),
]


@libentry()
@triton.autotune(
    configs=_LARGE_5X5_CO64_V18_CONFIGS,
    key=["IS_BF16"],
)
@triton.jit
def conv2d_forward_large_5x5_co64_v18_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    IS_BF16: tl.constexpr,
    BM: tl.constexpr,
):
    """Flattened-M 5x5 convolution with adjacent filter taps paired in K.

    Input:  padded NHWC [64, 212, 212, 32]
    Weight: packed HWIO [5, 5, 32, 64]
    Output: NHWC [64, 104, 104, 64]

    Each program computes BM output positions and all 64 output channels.
    The 25 taps are consumed as 12 paired K=64 dots and one K=32 dot.
    """
    CI: tl.constexpr = 32
    CO: tl.constexpr = 64
    IH_PAD: tl.constexpr = 212
    IW_PAD: tl.constexpr = 212
    OH: tl.constexpr = 104
    OW: tl.constexpr = 104
    SH: tl.constexpr = 2

    m = tl.program_id(0) * BM + tl.arange(0, BM)
    batch_id = m // (OH * OW)
    out_spatial = m - batch_id * (OH * OW)
    out_h = out_spatial // OW
    out_w = out_spatial - out_h * OW

    co = tl.arange(0, CO)
    k_pair = tl.arange(0, 2 * CI)
    ci_pair = k_pair % CI
    first_tap = k_pair < CI
    ci = tl.arange(0, CI)
    acc = tl.zeros((BM, CO), dtype=tl.float32)

    input_base = x_ptr + ((batch_id * IH_PAD + out_h * SH) * IW_PAD + out_w * SH) * CI

    # Pair taps (0,1), (2,3), ... (22,23). A pair is represented as one
    # K=64 matrix: K[0:32] addresses the first tap and K[32:64] the second.
    # Pointer selection avoids relying on backend-specific tensor gather/cat.
    for pair_id in tl.static_range(0, 12):
        tap0 = pair_id * 2
        tap1 = tap0 + 1
        kh0 = tap0 // 5
        kw0 = tap0 - kh0 * 5
        kh1 = tap1 // 5
        kw1 = tap1 - kh1 * 5

        a_ptrs0 = input_base[:, None] + (kh0 * IW_PAD + kw0) * CI + ci_pair[None, :]
        a_ptrs1 = input_base[:, None] + (kh1 * IW_PAD + kw1) * CI + ci_pair[None, :]
        a_ptrs = tl.where(first_tap[None, :], a_ptrs0, a_ptrs1)
        a = tl.load(a_ptrs)

        w_ptrs0 = packed_w_ptr + tap0 * CI * CO + ci_pair[:, None] * CO + co[None, :]
        w_ptrs1 = packed_w_ptr + tap1 * CI * CO + ci_pair[:, None] * CO + co[None, :]
        w_ptrs = tl.where(first_tap[:, None], w_ptrs0, w_ptrs1)
        b = tl.load(w_ptrs)

        acc = tl.dot(a, b, acc, allow_tf32=False)

    # The 25th tap has no partner, so process it with the original K=32 shape.
    last_tap = 24
    last_kh = 4
    last_kw = 4
    a_last_ptrs = input_base[:, None] + (last_kh * IW_PAD + last_kw) * CI + ci[None, :]
    w_last_ptrs = packed_w_ptr + last_tap * CI * CO + ci[:, None] * CO + co[None, :]
    a_last = tl.load(a_last_ptrs)
    b_last = tl.load(w_last_ptrs)
    acc = tl.dot(a_last, b_last, acc, allow_tf32=False)

    y_ptrs = y_ptr + m[:, None] * CO + co[None, :]
    tl.store(y_ptrs, acc)


def _should_use_large_5x5_co64_v18(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
    stride,
    padding,
    dilation,
    groups,
) -> bool:
    """Match only the exact large 5x5 CO64 half-precision workload."""
    if not _LARGE_5X5_CO64_V18_ENABLED:
        return False
    if input.ndim != 4 or weight.ndim != 4:
        return False
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if weight.dtype != input.dtype or weight.device != input.device:
        return False
    if groups != 1 or bias is not None:
        return False
    if input.layout != torch.strided or weight.layout != torch.strided:
        return False
    if not input.is_contiguous() or not weight.is_contiguous():
        return False
    if input.is_neg() or weight.is_neg():
        return False
    if torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad):
        return False
    if tuple(input.shape) != (64, 32, 210, 210):
        return False
    if tuple(weight.shape) != (64, 32, 5, 5):
        return False
    if _normalize_2d(stride, "stride") != (2, 2):
        return False
    if _normalize_2d(dilation, "dilation") != (1, 1):
        return False
    return _resolve_fast_padding(input, weight, stride, padding, dilation) == (1, 1)


def _large_5x5_co64_v18_forward(
    input: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Run V10 preprocessing followed by the V18 paired-K flattened-M kernel."""
    try:
        padded_input = _nchw_to_padded_channels_last(input, 1, 1)
        # Inference tensors may not expose a version counter.
        try:
            weight._version
        except RuntimeError:
            packed_weight = weight.permute(2, 3, 1, 0).contiguous()
        else:
            packed_weight = _get_prepacked_weight(weight)

        output = torch.empty(
            (64, 64, 104, 104),
            dtype=input.dtype,
            device=input.device,
            memory_format=torch.channels_last,
        )
        total_m = 64 * 104 * 104
        grid = lambda meta: (triton.cdiv(total_m, meta["BM"]),)
        conv2d_forward_large_5x5_co64_v18_kernel[grid](
            padded_input,
            packed_weight,
            output,
            IS_BF16=input.dtype == torch.bfloat16,
        )
        return output
    except Exception as exc:
        if _LARGE_5X5_CO64_V18_STRICT:
            raise
        logger.warning(
            "THead Conv2d V18 failed; falling back to V16 flattened-M path: %s",
            exc,
        )
        return _large_5x5_co64_v16_forward(input, weight)


def conv2d_would_use_large_5x5_co64_v18(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Debug helper for the exact V18 large-5x5 CO64 dispatch family."""
    return _should_use_large_5x5_co64_v18(
        input, weight, bias, stride, padding, dilation, groups
    )


# ---------------------------------------------------------------------------
# V17: flattened-M large 5x5 / Cin=32 / Cout=64 / stride=2 / padding=1.
#
# V17 keeps the V16 algorithm, V10 padded-NHWC input, HWIO packed weights,
# and all-64-output-channel dot. The only kernel tuning change is to add BM=32
# alongside BM=64 and BM=128. Autotune selects separately for FP16/BF16.
#
# Total M = 64 * 104 * 104 = 692224, which is divisible by all three BM
# candidates. Therefore this kernel retains V16's unmasked loads and stores.
# ---------------------------------------------------------------------------

_LARGE_5X5_CO64_V17_CONFIGS = [
    triton.Config({"BM": 32}, num_warps=4, num_stages=1),
    triton.Config({"BM": 64}, num_warps=4, num_stages=1),
    triton.Config({"BM": 128}, num_warps=4, num_stages=1),
]


@libentry()
@triton.autotune(
    configs=_LARGE_5X5_CO64_V17_CONFIGS,
    key=["IS_BF16"],
)
@triton.jit
def conv2d_forward_large_5x5_co64_v17_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    IS_BF16: tl.constexpr,
    BM: tl.constexpr,
):
    """V17 flattened-M 5x5 convolution; BM is autotuned over 32/64/128.

    Input:  padded NHWC [64, 212, 212, 32]
    Weight: packed HWIO [5, 5, 32, 64]
    Output: NHWC [64, 104, 104, 64]

    Each program handles BM consecutive output positions and all 64 output
    channels. The supported BM candidates divide total M exactly.
    """
    CI: tl.constexpr = 32
    CO: tl.constexpr = 64
    IH_PAD: tl.constexpr = 212
    IW_PAD: tl.constexpr = 212
    OH: tl.constexpr = 104
    OW: tl.constexpr = 104
    SH: tl.constexpr = 2

    m = tl.program_id(0) * BM + tl.arange(0, BM)
    batch_id = m // (OH * OW)
    out_spatial = m - batch_id * (OH * OW)
    out_h = out_spatial // OW
    out_w = out_spatial - out_h * OW

    ci = tl.arange(0, CI)
    co = tl.arange(0, CO)
    acc = tl.zeros((BM, CO), dtype=tl.float32)

    input_base = x_ptr + ((batch_id * IH_PAD + out_h * SH) * IW_PAD + out_w * SH) * CI

    for kh in tl.static_range(0, 5):
        for kw in tl.static_range(0, 5):
            a_ptrs = input_base[:, None] + (kh * IW_PAD + kw) * CI + ci[None, :]
            w_ptrs = (
                packed_w_ptr + (kh * 5 + kw) * CI * CO + ci[:, None] * CO + co[None, :]
            )
            a = tl.load(a_ptrs)
            b = tl.load(w_ptrs)
            acc = tl.dot(a, b, acc, allow_tf32=False)

    y_ptrs = y_ptr + m[:, None] * CO + co[None, :]
    tl.store(y_ptrs, acc)


def _should_use_large_5x5_co64_v17(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
    stride,
    padding,
    dilation,
    groups,
) -> bool:
    """Match only the V16 large 5x5 CO64 half-precision shape family."""
    if not _LARGE_5X5_CO64_V17_ENABLED:
        return False
    if input.ndim != 4 or weight.ndim != 4:
        return False
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if weight.dtype != input.dtype or weight.device != input.device:
        return False
    if groups != 1 or bias is not None:
        return False
    if input.layout != torch.strided or weight.layout != torch.strided:
        return False
    if not input.is_contiguous() or not weight.is_contiguous():
        return False
    if input.is_neg() or weight.is_neg():
        return False
    if torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad):
        return False
    if tuple(input.shape) != (64, 32, 210, 210):
        return False
    if tuple(weight.shape) != (64, 32, 5, 5):
        return False
    if _normalize_2d(stride, "stride") != (2, 2):
        return False
    if _normalize_2d(dilation, "dilation") != (1, 1):
        return False
    return _resolve_fast_padding(input, weight, stride, padding, dilation) == (1, 1)


def _large_5x5_co64_v17_forward(
    input: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Run V10 preprocessing followed by the V17 flattened-M kernel."""
    try:
        padded_input = _nchw_to_padded_channels_last(input, 1, 1)
        # Inference tensors do not always expose a version counter.
        try:
            weight._version
        except RuntimeError:
            packed_weight = weight.permute(2, 3, 1, 0).contiguous()
        else:
            packed_weight = _get_prepacked_weight(weight)

        output = torch.empty(
            (64, 64, 104, 104),
            dtype=input.dtype,
            device=input.device,
            memory_format=torch.channels_last,
        )
        total_m = 64 * 104 * 104
        grid = lambda meta: (triton.cdiv(total_m, meta["BM"]),)
        conv2d_forward_large_5x5_co64_v17_kernel[grid](
            padded_input,
            packed_weight,
            output,
            IS_BF16=input.dtype == torch.bfloat16,
        )
        return output
    except Exception as exc:
        if _LARGE_5X5_CO64_V17_STRICT:
            raise
        logger.warning(
            "THead Conv2d V17 failed; falling back to V16 flattened-M path: %s",
            exc,
        )
        return _large_5x5_co64_v16_forward(input, weight)


def conv2d_would_use_large_5x5_co64_v17(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Debug helper for the exact V17 large-5x5 CO64 dispatch family."""
    return _should_use_large_5x5_co64_v17(
        input, weight, bias, stride, padding, dilation, groups
    )


# ---------------------------------------------------------------------------
# V16: flattened-M large 5x5 / Cin=32 / Cout=64 / stride=2 / padding=1.
#
# V14 used a 2-D output tile and split output channels across program_id(1).
# V16 flattens [N, OH, OW] into M and computes all 64 output channels in one
# program.  Larger M tiles reduce the number of programs and avoid channel
# partitioning while keeping the same V10 padded-NHWC input and HWIO weights.
# ---------------------------------------------------------------------------

_LARGE_5X5_CO64_V16_CONFIGS = [
    # Keep the known-supported 4-warp launch geometry on THead.
    triton.Config({"BM": 64}, num_warps=4, num_stages=1),
    triton.Config({"BM": 128}, num_warps=4, num_stages=1),
]


@libentry()
@triton.autotune(
    configs=_LARGE_5X5_CO64_V16_CONFIGS,
    key=["IS_BF16"],
)
@triton.jit
def conv2d_forward_large_5x5_co64_v16_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    IS_BF16: tl.constexpr,
    BM: tl.constexpr,
):
    """Flattened-M 5x5 convolution for the exact large CO64 shape.

    Input:  padded NHWC [64, 212, 212, 32]
    Weight: packed HWIO [5, 5, 32, 64]
    Output: NHWC [64, 104, 104, 64]

    Every program handles BM consecutive output positions and all 64 output
    channels.  BM candidates divide the total M exactly, so all loads/stores
    are in bounds and no spatial masks are required.
    """
    CI: tl.constexpr = 32
    CO: tl.constexpr = 64
    IH_PAD: tl.constexpr = 212
    IW_PAD: tl.constexpr = 212
    OH: tl.constexpr = 104
    OW: tl.constexpr = 104
    SH: tl.constexpr = 2

    m = tl.program_id(0) * BM + tl.arange(0, BM)
    batch_id = m // (OH * OW)
    out_spatial = m - batch_id * (OH * OW)
    out_h = out_spatial // OW
    out_w = out_spatial - out_h * OW

    ci = tl.arange(0, CI)
    co = tl.arange(0, CO)
    acc = tl.zeros((BM, CO), dtype=tl.float32)

    input_base = x_ptr + ((batch_id * IH_PAD + out_h * SH) * IW_PAD + out_w * SH) * CI

    # Static unrolling keeps the 25 filter taps free of runtime loop/index
    # overhead.  For each tap, one [BM, 32] x [32, 64] dot updates the output.
    for kh in tl.static_range(0, 5):
        for kw in tl.static_range(0, 5):
            a_ptrs = input_base[:, None] + (kh * IW_PAD + kw) * CI + ci[None, :]
            w_ptrs = (
                packed_w_ptr + (kh * 5 + kw) * CI * CO + ci[:, None] * CO + co[None, :]
            )
            a = tl.load(a_ptrs)
            b = tl.load(w_ptrs)
            acc = tl.dot(a, b, acc, allow_tf32=False)

    y_ptrs = y_ptr + m[:, None] * CO + co[None, :]
    tl.store(y_ptrs, acc)


def _should_use_large_5x5_co64_v16(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias,
    stride,
    padding,
    dilation,
    groups,
) -> bool:
    """Match only the measured large 5x5 CO64 half-precision shape family."""
    if not _LARGE_5X5_CO64_V16_ENABLED:
        return False
    if input.ndim != 4 or weight.ndim != 4:
        return False
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if weight.dtype != input.dtype or weight.device != input.device:
        return False
    if groups != 1 or bias is not None:
        return False
    if input.layout != torch.strided or weight.layout != torch.strided:
        return False
    if not input.is_contiguous() or not weight.is_contiguous():
        return False
    if input.is_neg() or weight.is_neg():
        return False
    if torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad):
        return False
    if tuple(input.shape) != (64, 32, 210, 210):
        return False
    if tuple(weight.shape) != (64, 32, 5, 5):
        return False
    if _normalize_2d(stride, "stride") != (2, 2):
        return False
    if _normalize_2d(dilation, "dilation") != (1, 1):
        return False
    return _resolve_fast_padding(input, weight, stride, padding, dilation) == (1, 1)


def _large_5x5_co64_v16_forward(
    input: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Run V10 preprocessing followed by the V16 flattened-M kernel."""
    try:
        padded_input = _nchw_to_padded_channels_last(input, 1, 1)
        # Inference tensors do not always expose a version counter.
        try:
            weight._version
        except RuntimeError:
            packed_weight = weight.permute(2, 3, 1, 0).contiguous()
        else:
            packed_weight = _get_prepacked_weight(weight)

        output = torch.empty(
            (64, 64, 104, 104),
            dtype=input.dtype,
            device=input.device,
            memory_format=torch.channels_last,
        )
        total_m = 64 * 104 * 104
        grid = lambda meta: (triton.cdiv(total_m, meta["BM"]),)
        conv2d_forward_large_5x5_co64_v16_kernel[grid](
            padded_input,
            packed_weight,
            output,
            IS_BF16=input.dtype == torch.bfloat16,
        )
        return output
    except Exception as exc:
        if _LARGE_5X5_CO64_V16_STRICT:
            raise
        logger.warning(
            "THead Conv2d V16 failed; falling back to V11 packed path: %s",
            exc,
        )
        return _packed_conv2d_forward(
            input,
            weight,
            None,
            stride=2,
            padding=1,
            dilation=1,
        )


def conv2d_would_use_large_5x5_co64_v16(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Debug helper for the exact V16 large-5x5 CO64 dispatch family."""
    return _should_use_large_5x5_co64_v16(
        input, weight, bias, stride, padding, dilation, groups
    )


# ---------------------------------------------------------------------------
# Debug helpers for benchmark verification
# ---------------------------------------------------------------------------


def conv2d_would_use_packed_weight(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Report whether this call is eligible for the optimized packed route."""
    return _should_use_packed_weight(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
    )


def conv2d_would_convert_input_to_channels_last(
    input: torch.Tensor,
    weight: torch.Tensor,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Report whether V2 will run fused NCHW->CL(+padding) preprocessing."""
    if input.ndim != 4 or weight.ndim != 4:
        return False

    if input.dtype not in (torch.float16, torch.bfloat16):
        return False

    resolved_padding = _resolve_fast_padding(
        input,
        weight,
        stride,
        padding,
        dilation,
    )
    if resolved_padding is None:
        return False

    stride_h, stride_w = _normalize_2d(stride, "stride")
    dilation_h, dilation_w = _normalize_2d(dilation, "dilation")
    pad_h, pad_w = resolved_padding

    batch, _, in_h, in_w = input.shape
    _, channels_per_group, kernel_h, kernel_w = weight.shape

    out_h = _conv2d_output_size(
        in_h,
        kernel_h,
        stride_h,
        pad_h,
        dilation_h,
    )
    out_w = _conv2d_output_size(
        in_w,
        kernel_w,
        stride_w,
        pad_w,
        dilation_w,
    )

    return _should_use_packed_weight(
        input,
        weight,
        None,
        stride,
        padding,
        dilation,
        groups,
    ) and _should_convert_input_to_channels_last(
        input,
        batch,
        out_h,
        out_w,
        channels_per_group,
        kernel_h,
        kernel_w,
        groups,
    )


def conv2d_would_use_fused_nchw_cl_padding(
    input: torch.Tensor,
    weight: torch.Tensor,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Report whether V2 performs a layout conversion that also adds padding."""
    resolved_padding = _resolve_fast_padding(
        input,
        weight,
        stride,
        padding,
        dilation,
    )
    if resolved_padding is None:
        return False

    pad_h, pad_w = resolved_padding
    return (pad_h > 0 or pad_w > 0) and conv2d_would_convert_input_to_channels_last(
        input,
        weight,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
    )


# ---------------------------------------------------------------------------
# V6: direct 4x4 valid convolution with flattened reduction K
# ---------------------------------------------------------------------------
# Target: CI=16, CO=32, 32x32 NCHW, s1/p0/d1, groups=1, FP16/BF16.
# Keep the V1-V5 kernels and dispatch policies unchanged for other workloads.
# K=16*4*4=256. All candidates divide K and CO exactly.
# ORDER=0 uses native OIHW (channel-major); ORDER=1 uses packed HWIO
# (tap-major); ORDER=2 uses tap-major traversal with original OIHW.
# No input copy or explicit im2col is needed.
_FLATTEN_K_4X4_CONFIGS = [
    triton.Config(
        {"BM": bm, "BN": bn, "BK": bk, "K_ORDER": order},
        num_warps=4,
        num_stages=stages,
    )
    for bm, bn, bk, order, stages in (
        (32, 32, 32, 0, 1),
        (32, 32, 64, 0, 1),
        (64, 32, 64, 0, 1),
        (32, 32, 128, 0, 1),
        (32, 16, 128, 0, 1),
        (32, 32, 32, 1, 1),
        (32, 32, 64, 1, 1),
        (64, 32, 64, 1, 1),
        (32, 32, 128, 1, 1),
        (32, 16, 128, 1, 1),
        (32, 32, 64, 2, 1),
        (32, 32, 64, 1, 2),
    )
]


@libentry()
@triton.autotune(
    configs=_FLATTEN_K_4X4_CONFIGS,
    key=["B", "IH", "IW", "OH", "OW", "IS_BF16"],
)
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
    IS_BF16: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K_ORDER: tl.constexpr,
):
    # IS_BF16 separates tuning keys; operands retain their original dtype.
    M: tl.constexpr = B * OH * OW
    EVEN_M: tl.constexpr = M % BM == 0
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    co = tl.program_id(1) * BN + tl.arange(0, BN)
    n = m // (OH * OW)
    spatial = m % (OH * OW)
    oh = spatial // OW
    ow = spatial % OW
    # With valid padding every receptive field of a valid output is in range.
    x_base = n * (16 * IH * IW) + oh * IW + ow
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for block in range(256 // BK):
        k = block * BK + rk
        if K_ORDER == 0:
            ci = k // 16
            tap = k % 16
            wk = k
        else:
            ci = k % 16
            tap = k // 16
            wk = ci * 16 + tap
        kh = tap // 4
        kw = tap % 4
        x_offset = ci * IH * IW + kh * IW + kw
        xp = x_ptr + x_base[:, None] + x_offset[None, :]
        if K_ORDER == 1:
            wp = packed_w_ptr + k[:, None] * 32 + co[None, :]
        else:
            wp = w_ptr + wk[:, None] + co[None, :] * 256
        if EVEN_M:
            a = tl.load(xp)
        else:
            a = tl.load(xp, mask=(m < M)[:, None], other=0.0)
        b = tl.load(wp)
        # Match V5's half-precision operands and FP32 accumulation.
        acc += tl.dot(a, b, allow_tf32=False)

    # Logical NCHW, physical channels-last: contiguous CO stores.
    yp = y_ptr + m[:, None] * 32 + co[None, :]
    if EVEN_M:
        tl.store(yp, acc)
    else:
        tl.store(yp, acc, mask=(m < M)[:, None])


def conv2d_would_use_4x4_flatten_k(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Conservative V6 inference-only dispatch; other cases keep V5."""
    if not _FLATTEN_K_4X4_ENABLED:
        return False
    if input.ndim != 4 or weight.ndim != 4:
        return False
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if weight.dtype != input.dtype or weight.device != input.device:
        return False
    if groups != 1 or bias is not None:
        return False
    if input.layout != torch.strided or weight.layout != torch.strided:
        return False
    if not input.is_contiguous() or not weight.is_contiguous():
        return False
    if input.is_neg() or weight.is_neg():
        return False
    if torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad):
        return False
    if tuple(input.shape[1:]) != (16, 32, 32):
        return False
    if tuple(weight.shape) != (32, 16, 4, 4):
        return False
    if _normalize_2d(stride, "stride") != (1, 1):
        return False
    if _normalize_2d(dilation, "dilation") != (1, 1):
        return False
    if _resolve_fast_padding(input, weight, stride, padding, dilation) != (0, 0):
        return False
    m = input.shape[0] * 29 * 29
    # Avoid small workloads (packing overhead) and 32-bit offset overflow.
    return _WEIGHT_PREPACK_MIN_M <= m and m * 32 < (1 << 31)


def _flatten_k_4x4_forward(input: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    batch, _, ih, iw = input.shape
    oh, ow = ih - 3, iw - 3
    # Inference tensors have no version counter; do not cache them across calls.
    if torch.is_inference(weight):
        packed_weight = weight.permute(2, 3, 1, 0).contiguous()
    else:
        packed_weight = _get_prepacked_weight(weight)
    output = torch.empty(
        (batch, 32, oh, ow),
        dtype=input.dtype,
        device=input.device,
        memory_format=torch.channels_last,
    )
    grid = lambda meta: (
        triton.cdiv(batch * oh * ow, meta["BM"]),
        triton.cdiv(32, meta["BN"]),
    )
    conv2d_forward_4x4_flatten_k_kernel[grid](
        input,
        weight,
        packed_weight,
        output,
        B=batch,
        IH=ih,
        IW=iw,
        OH=oh,
        OW=ow,
        IS_BF16=input.dtype == torch.bfloat16,
    )
    return output


# ---------------------------------------------------------------------------
# V7: small 5x5, stride=2, padding=1, direct flattened-K convolution
# ---------------------------------------------------------------------------
# Target: [64,32,18,18] x [32,32,5,5] -> [64,32,8,8].
# M=4096, K=800. No input conversion, padding buffer, or weight packing.
# K_ORDER=0: native OIHW order (contiguous K in weight).
# K_ORDER=1: tap-major order (still reading original OIHW weights).
# Keep all V6 and older routes intact, including the fast FP32 fallback.
_SMALL_5X5_CONFIGS = [
    triton.Config(
        {"BM": bm, "BN": bn, "BK": bk, "K_ORDER": order},
        num_warps=4,
        num_stages=stages,
    )
    for bm, bn, bk, order, stages in (
        (16, 32, 64, 0, 1),
        (32, 32, 32, 0, 1),
        (32, 32, 64, 0, 1),
        (32, 32, 128, 0, 1),
        (64, 32, 64, 0, 1),
        (32, 16, 128, 0, 1),
        (16, 32, 64, 1, 1),
        (32, 32, 32, 1, 1),
        (32, 32, 64, 1, 1),
        (32, 32, 128, 1, 1),
        (64, 32, 64, 1, 1),
        (32, 32, 64, 1, 2),
    )
]


@libentry()
@triton.autotune(
    configs=_SMALL_5X5_CONFIGS,
    key=["B", "IS_BF16"],
)
@triton.jit
def conv2d_forward_small_5x5_flatten_k_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    B: tl.constexpr,
    IS_BF16: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K_ORDER: tl.constexpr,
):
    M: tl.constexpr = B * 64
    K: tl.constexpr = 800
    EVEN_M: tl.constexpr = M % BM == 0
    EVEN_K: tl.constexpr = K % BK == 0
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    co = tl.program_id(1) * BN + tl.arange(0, BN)
    n = m // 64
    oh = (m % 64) // 8
    ow = m % 8
    # Coordinates of the upper-left tap, before adding kh/kw.
    h0 = oh * 2 - 1
    w0 = ow * 2 - 1
    x_base = n * (32 * 18 * 18) + h0 * 18 + w0
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for block in range((K + BK - 1) // BK):
        k = block * BK + rk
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
        x_offset = ci * (18 * 18) + kh * 18 + kw
        xp = x_ptr + x_base[:, None] + x_offset[None, :]
        wp = w_ptr + wk[:, None] + co[None, :] * K

        # For this exact geometry, the maximum valid input coordinate is
        # 2*7-1+4=17. Only top/left padding can be outside the input.
        spatial_mask = ((h0[:, None] + kh[None, :]) >= 0) & (
            (w0[:, None] + kw[None, :]) >= 0
        )
        if not EVEN_M:
            spatial_mask = spatial_mask & (m < M)[:, None]
        if EVEN_K:
            a = tl.load(xp, mask=spatial_mask, other=0.0)
            b = tl.load(wp)
        else:
            a = tl.load(xp, mask=spatial_mask & (k < K)[None, :], other=0.0)
            b = tl.load(wp, mask=(k < K)[:, None], other=0.0)
        acc += tl.dot(a, b, allow_tf32=False)

    # BN divides 32, so no output-channel mask is necessary.
    yp = y_ptr + m[:, None] * 32 + co[None, :]
    if EVEN_M:
        tl.store(yp, acc)
    else:
        tl.store(yp, acc, mask=(m < M)[:, None])


def conv2d_would_use_small_5x5_flatten_k(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """V7 is deliberately limited to the measured small-5x5 family."""
    if not _SMALL_5X5_ENABLED:
        return False
    if input.ndim != 4 or weight.ndim != 4:
        return False
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if weight.dtype != input.dtype or weight.device != input.device:
        return False
    if groups != 1 or bias is not None:
        return False
    if input.layout != torch.strided or weight.layout != torch.strided:
        return False
    if not input.is_contiguous() or not weight.is_contiguous():
        return False
    if input.is_neg() or weight.is_neg():
        return False
    if torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad):
        return False
    if tuple(input.shape) != (64, 32, 18, 18):
        return False
    if tuple(weight.shape) != (32, 32, 5, 5):
        return False
    if _normalize_2d(stride, "stride") != (2, 2):
        return False
    if _normalize_2d(dilation, "dilation") != (1, 1):
        return False
    return _resolve_fast_padding(input, weight, stride, padding, dilation) == (1, 1)


def _small_5x5_flatten_k_forward(
    input: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    batch = input.shape[0]
    output = torch.empty(
        (batch, 32, 8, 8),
        dtype=input.dtype,
        device=input.device,
        memory_format=torch.channels_last,
    )
    grid = lambda meta: (
        triton.cdiv(batch * 64, meta["BM"]),
        triton.cdiv(32, meta["BN"]),
    )
    conv2d_forward_small_5x5_flatten_k_kernel[grid](
        input,
        weight,
        output,
        B=batch,
        IS_BF16=input.dtype == torch.bfloat16,
    )
    return output


# ---------------------------------------------------------------------------
# V9: FP32-only implicit GEMM, preserving the successful V1-V7 routes.
# V8 half-precision large-5x5 flatten-K is intentionally rolled back.
# ---------------------------------------------------------------------------
# IEEE FP32 operands and FP32 accumulation. Do not enable TF32 implicitly.
# Small 4x4: direct NCHW input, no input preprocessing.
# Large 3x3/5x5: fused padded channels-last input, packed HWIO weights.
# K_ORDER=0: native OIHW traversal; K_ORDER=1: contiguous HWIO traversal.
# Per-family flags allow rollback without affecting any half-precision path.
_FP32_V9_ENABLED = os.environ.get("FLAG_GEMS_THEAD_CONV2D_FP32_V9", "1") != "0"
_FP32_V9_4X4 = os.environ.get("FLAG_GEMS_THEAD_CONV2D_FP32_4X4", "1") != "0"
_FP32_V9_3X3 = os.environ.get("FLAG_GEMS_THEAD_CONV2D_FP32_3X3", "1") != "0"
_FP32_V9_5X5 = os.environ.get("FLAG_GEMS_THEAD_CONV2D_FP32_5X5", "1") != "0"
# Optional diagnostic: bypass the large input copy and use masked NCHW loads.
# Default retains the contiguous input path; benchmark the alternative separately.
_FP32_V9_DIRECT = os.environ.get("FLAG_GEMS_THEAD_CONV2D_FP32_DIRECT", "0") == "1"

_FP32_V9_CONFIGS = [
    triton.Config(
        {"BM": bm, "BN": bn, "BK": bk, "K_ORDER": order},
        num_warps=4,
        num_stages=stages,
    )
    for bm, bn, bk, order, stages in (
        (32, 32, 16, 1, 1),
        (32, 32, 32, 1, 1),
        (64, 32, 32, 1, 1),
        (32, 32, 64, 1, 1),
        (64, 32, 64, 1, 1),
        (32, 16, 64, 1, 1),
        (64, 16, 32, 1, 1),
        (32, 64, 32, 1, 1),
        (32, 64, 64, 1, 1),
        (128, 16, 32, 1, 1),
        (32, 32, 128, 1, 1),
        (64, 32, 32, 1, 2),
        (32, 32, 32, 0, 1),
        (32, 32, 64, 0, 1),
        (64, 32, 32, 0, 1),
        (32, 16, 64, 0, 1),
    )
]


@libentry()
@triton.autotune(
    configs=_FP32_V9_CONFIGS,
    key=[
        "B",
        "CI",
        "CO",
        "IH",
        "IW",
        "OH",
        "OW",
        "KH",
        "KW",
        "SH",
        "SW",
        "PH",
        "PW",
        "USE_CL",
    ],
)
@triton.jit
def conv2d_forward_fp32_v9_kernel(
    x_ptr,
    w_ptr,
    packed_w_ptr,
    y_ptr,
    B: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    USE_CL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K_ORDER: tl.constexpr,
):
    M: tl.constexpr = B * OH * OW
    AREA: tl.constexpr = KH * KW
    K: tl.constexpr = CI * AREA
    EVEN_M: tl.constexpr = M % BM == 0
    EVEN_N: tl.constexpr = CO % BN == 0
    EVEN_K: tl.constexpr = K % BK == 0
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    co = tl.program_id(1) * BN + tl.arange(0, BN)
    n = m // (OH * OW)
    oh = (m % (OH * OW)) // OW
    ow = m % OW
    h0 = oh * SH - PH
    w0 = ow * SW - PW
    # Precompute the spatial part outside the reduction loop.
    if USE_CL:
        x_base = ((n * IH + h0) * IW + w0) * CI
    else:
        x_base = n * CI * IH * IW + h0 * IW + w0
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for block in range((K + BK - 1) // BK):
        k = block * BK + rk
        if K_ORDER == 0:
            ci = k // AREA
            tap = k % AREA
            wp = w_ptr + co[None, :] * K + k[:, None]
        else:
            ci = k % CI
            tap = k // CI
            wp = packed_w_ptr + k[:, None] * CO + co[None, :]
        kh = tap // KW
        kw = tap % KW
        if USE_CL:
            x_offset = (kh * IW + kw) * CI + ci
        else:
            x_offset = ci * IH * IW + kh * IW + kw
        xp = x_ptr + x_base[:, None] + x_offset[None, :]

        # Pre-padded CL and valid NCHW require no H/W comparisons.
        if PH != 0 or PW != 0:
            ih = h0[:, None] + kh[None, :]
            iw = w0[:, None] + kw[None, :]
            x_mask = (ih >= 0) & (ih < IH) & (iw >= 0) & (iw < IW)
            if not EVEN_M:
                x_mask = x_mask & (m < M)[:, None]
            if not EVEN_K:
                x_mask = x_mask & (k < K)[None, :]
            a = tl.load(xp, mask=x_mask, other=0.0)
        elif EVEN_M and EVEN_K:
            a = tl.load(xp)
        elif EVEN_M:
            a = tl.load(xp, mask=(k < K)[None, :], other=0.0)
        elif EVEN_K:
            a = tl.load(xp, mask=(m < M)[:, None], other=0.0)
        else:
            a = tl.load(xp, mask=(m < M)[:, None] & (k < K)[None, :], other=0.0)

        if EVEN_K and EVEN_N:
            b = tl.load(wp)
        elif EVEN_K:
            b = tl.load(wp, mask=(co < CO)[None, :], other=0.0)
        elif EVEN_N:
            b = tl.load(wp, mask=(k < K)[:, None], other=0.0)
        else:
            b = tl.load(wp, mask=(k < K)[:, None] & (co < CO)[None, :], other=0.0)
        # Both a and b remain FP32, even on a tensor-core capable backend.
        acc = tl.dot(a, b, acc, allow_tf32=False)

    yp = y_ptr + m[:, None] * CO + co[None, :]
    if EVEN_M and EVEN_N:
        tl.store(yp, acc)
    elif EVEN_M:
        tl.store(yp, acc, mask=(co < CO)[None, :])
    elif EVEN_N:
        tl.store(yp, acc, mask=(m < M)[:, None])
    else:
        tl.store(yp, acc, mask=(m < M)[:, None] & (co < CO)[None, :])


def conv2d_would_use_fp32_v9(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
) -> bool:
    """Only the measured seven slow FP32 cases; no change for other calls."""
    if not _FP32_V9_ENABLED:
        return False
    if input.ndim != 4 or weight.ndim != 4:
        return False
    if input.dtype != torch.float32 or weight.dtype != torch.float32:
        return False
    if weight.device != input.device or groups != 1 or bias is not None:
        return False
    if input.layout != torch.strided or weight.layout != torch.strided:
        return False
    if not input.is_contiguous() or not weight.is_contiguous():
        return False
    if input.is_neg() or weight.is_neg():
        return False
    if torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad):
        return False
    if _normalize_2d(dilation, "dilation") != (1, 1):
        return False
    shsw = _normalize_2d(stride, "stride")
    phpw = _resolve_fast_padding(input, weight, stride, padding, dilation)
    if phpw is None:
        return False
    xs, ws = tuple(input.shape), tuple(weight.shape)
    if xs == (104, 16, 32, 32) and ws == (32, 16, 4, 4):
        return _FP32_V9_4X4 and shsw == (1, 1) and phpw == (0, 0)
    if xs == (32, 64, 128, 128) and ws == (32, 64, 3, 3):
        return _FP32_V9_3X3 and shsw == (1, 1) and phpw in ((0, 0), (1, 1), (2, 2))
    if xs == (64, 32, 210, 210) and ws == (64, 32, 5, 5):
        return _FP32_V9_5X5 and shsw == (2, 2) and phpw == (1, 1)
    if xs == (32, 64, 210, 210) and ws == (16, 64, 5, 5):
        return _FP32_V9_5X5 and (shsw, phpw) in (((2, 2), (1, 1)), ((1, 1), (2, 2)))
    return False


def _fp32_v9_forward(input: torch.Tensor, weight: torch.Tensor, stride, padding):
    b, ci, ih, iw = input.shape
    co, _, kh, kw = weight.shape
    sh, sw = _normalize_2d(stride, "stride")
    ph, pw = _resolve_fast_padding(input, weight, stride, padding, 1)
    oh = _conv2d_output_size(ih, kh, sh, ph, 1)
    ow = _conv2d_output_size(iw, kw, sw, pw, 1)
    # 4x4 is small enough to avoid copying the input. The large families
    # use contiguous channels and explicit padding unless testing direct mode.
    use_cl = kh != 4 and not _FP32_V9_DIRECT
    x = input
    if use_cl:
        x = _nchw_to_padded_channels_last(input, ph, pw)
        ih, iw = ih + 2 * ph, iw + 2 * pw
        ph, pw = 0, 0
    # Avoid reading _version from inference-mode tensors (no version counter).
    if torch.is_inference(weight):
        packed = weight.permute(2, 3, 1, 0).contiguous()
    else:
        packed = _get_prepacked_weight(weight)
    output = torch.empty(
        (b, co, oh, ow),
        dtype=input.dtype,
        device=input.device,
        memory_format=torch.channels_last,
    )
    grid = lambda meta: (
        triton.cdiv(b * oh * ow, meta["BM"]),
        triton.cdiv(co, meta["BN"]),
    )
    conv2d_forward_fp32_v9_kernel[grid](
        x,
        weight,
        packed,
        output,
        B=b,
        CI=ci,
        CO=co,
        IH=ih,
        IW=iw,
        OH=oh,
        OW=ow,
        KH=kh,
        KW=kw,
        SH=sh,
        SW=sw,
        PH=ph,
        PW=pw,
        USE_CL=use_cl,
    )
    return output


# ---------------------------------------------------------------------------
# Public backend entry
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# V11: flatten output M for the large 3x3 p2 / valid half-precision family.
# Keep the V4 implementations as independent fallback paths.
# ---------------------------------------------------------------------------

_FLATTEN_M_3X3_V11_ENABLED = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_3X3_FLATTEN_M", "1") != "0"
)
_FLATTEN_M_3X3_V11_P2 = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_3X3_FLATTEN_M_P2", "1") != "0"
)
_FLATTEN_M_3X3_V11_VALID = (
    os.environ.get("FLAG_GEMS_THEAD_CONV2D_3X3_FLATTEN_M_VALID", "1") != "0"
)

_FLATTEN_M_3X3_V11_CONFIGS = [
    triton.Config(
        {"BM": bm, "FUSED_ACC": fused_acc},
        num_warps=warps,
        num_stages=stages,
    )
    for bm, warps, stages, fused_acc in (
        (32, 4, 1, True),
        (64, 4, 1, True),
        (64, 4, 2, True),
        (128, 4, 1, True),
        (128, 4, 2, True),
        (128, 8, 1, True),
        (64, 2, 1, True),
        # Compare explicit addition against the dot accumulator operand.
        (64, 4, 2, False),
        (128, 4, 2, False),
    )
]


@libentry()
@triton.autotune(
    configs=_FLATTEN_M_3X3_V11_CONFIGS,
    key=["B", "IH", "OH", "HAS_BIAS", "IS_BF16"],
)
@triton.jit
def conv2d_forward_3x3_flatten_m_v11_kernel(
    x_ptr,
    packed_w_ptr,
    y_ptr,
    bias_ptr,
    B: tl.constexpr,
    IH: tl.constexpr,
    OH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_BF16: tl.constexpr,
    BM: tl.constexpr,
    FUSED_ACC: tl.constexpr,
):
    """Padded NHWC input, HWIO weight, NHWC output; CI64/CO32, s1/d1."""
    # Flatten (batch, output row, output column) into one M dimension.
    # Tiles may cross a row or batch boundary. Recover each lane's own
    # coordinates before forming its input pointer.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = m // (OH * OH)
    spatial = m % (OH * OH)
    oh = spatial // OH
    ow = spatial % OH
    ci = tl.arange(0, 64)
    co = tl.arange(0, 32)
    x_base = ((n * IH + oh) * IH + ow) * 64
    x_ptrs = x_ptr + x_base[:, None] + ci[None, :]
    w_ptrs = packed_w_ptr + ci[:, None] * 32 + co[None, :]
    acc = tl.zeros((BM, 32), dtype=tl.float32)

    # Nine taps are statically unrolled, preserving the V4 reduction order.
    # Input is already zero-padded, and CI/CO are exact powers of two.
    for kh in tl.static_range(0, 3):
        for kw in tl.static_range(0, 3):
            if (B * OH * OH) % BM == 0:
                a = tl.load(x_ptrs + (kh * IH + kw) * 64)
            else:
                a = tl.load(
                    x_ptrs + (kh * IH + kw) * 64,
                    mask=m[:, None] < B * OH * OH,
                    other=0.0,
                )
            b = tl.load(w_ptrs + (kh * 3 + kw) * 64 * 32)
            if FUSED_ACC:
                acc = tl.dot(a, b, acc, allow_tf32=False)
            else:
                acc += tl.dot(a, b, allow_tf32=False)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + co).to(tl.float32)
        acc += bias[None, :]

    # Physical NHWC output is already contiguous along flattened M.
    y_ptrs = y_ptr + m[:, None] * 32 + co[None, :]
    if (B * OH * OH) % BM == 0:
        tl.store(y_ptrs, acc)
    else:
        tl.store(y_ptrs, acc, mask=m[:, None] < B * OH * OH)


def _should_use_flatten_m_3x3_v11(input, weight, bias, pad):
    """Called only after the existing V4 eligibility check succeeds."""
    if not _FLATTEN_M_3X3_V11_ENABLED:
        return False
    if pad == 2:
        if not _FLATTEN_M_3X3_V11_P2:
            return False
    elif pad == 0:
        if not _FLATTEN_M_3X3_V11_VALID:
            return False
    else:
        return False

    # Restrict the experiment to the measured batch-32 family. Other batch
    # sizes continue to use the existing V4 kernels.
    if input.shape[0] != 32 or input.device != weight.device:
        return False
    if bias is not None and (
        bias.device != input.device
        or bias.ndim != 1
        or bias.numel() != 32
        or not bias.is_contiguous()
    ):
        return False
    return True


def _flatten_m_3x3_v11_forward(input, weight, bias, pad):
    batch = input.shape[0]
    ih = 128 + 2 * pad
    oh = ih - 2
    cl_input = _nchw_to_padded_channels_last(input, pad, pad)
    packed_weight = _get_prepacked_weight(weight)
    output = torch.empty(
        (batch, 32, oh, oh),
        device=input.device,
        dtype=input.dtype,
        memory_format=torch.channels_last,
    )
    grid = lambda meta: (triton.cdiv(batch * oh * oh, meta["BM"]),)
    conv2d_forward_3x3_flatten_m_v11_kernel[grid](
        cl_input,
        packed_weight,
        output,
        bias if bias is not None else output,
        B=batch,
        IH=ih,
        OH=oh,
        HAS_BIAS=bias is not None,
        IS_BF16=input.dtype == torch.bfloat16,
    )
    return output


def conv2d(
    input,
    weight,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
):
    """
    THead conv2d entry.

    Route V18 -- large 5x5 CO64 half precision:
        -> V16 flattened-M and V10 padded-NHWC input
        -> pair adjacent spatial taps into K=64 dot products
        -> 12 paired dots plus one final K=32 dot
        -> falls back to V16 on compilation/runtime launch errors

    Route V17 -- optional BM-only experiment; disabled by default in V18.
        -> V16 flattened-M algorithm
        -> autotune BM=32/64/128 separately for FP16 and BF16

    Route V16 -- large 5x5 CO64 half precision:
        -> V10 fused NCHW->padded-NHWC conversion
        -> flattened-M tile, all 64 output channels per program
        -> 25 statically unrolled packed-HWIO dot products

    Route V14 -- rollback path for the same large 5x5 CO64 shape:
        -> V10 fused NCHW->padded-NHWC conversion
        -> 2-D output tile with direct per-tap coalesced loads
        -> packed HWIO matrix accumulation

    Route V9 -- FP32 only: 4x4 direct and large 3x3/5x5 packed implicit GEMM.

    Route V7 -- direct small 5x5 s2/p1 flattened-K, FP16/BF16.

    Route V6 -- direct 4x4 valid flattened-K, FP16/BF16.

    Route V11 -- batch-32 half precision 3x3 p2 / valid:
        -> fused CL(+padding) -> flattened M, statically unrolled nine taps

    Route A -- V4/V3 specialized 3x3 family (including V11 fallback):
        p1 / OW128:
            -> fused CL+p1 -> M128/K64/N32 fixed nine-tap
        p2 / OW130:
            -> fused CL+p2 -> M128 main + logical tail2
        valid / OW126:
            -> pure NCHW->CL -> M64 + M64(masked)
        all use packed HWIO and fixed nine-tap kernels

    Route B -- V2:
        large dense FP16/BF16 5x5
        -> fused NCHW->channels-last(+padding)
        -> packed HWIO implicit GEMM
        -> no spatial bounds checks

    Route C -- V1:
        other eligible large FP16/BF16 3x3/5x5
        -> packed HWIO implicit GEMM

    Route D:
        everything else
        -> generic FlagGems conv2d
    """
    if conv2d_would_use_fp32_v9(input, weight, bias, stride, padding, dilation, groups):
        logger.debug("GEMS_THEAD CONV2D V9_FP32_FLATTEN_K")
        return _fp32_v9_forward(input, weight, stride, padding)

    if conv2d_would_use_4x4_flatten_k(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
    ):
        logger.debug("GEMS_THEAD CONV2D V6_4X4_FLATTEN_K")
        return _flatten_k_4x4_forward(input, weight)

    if conv2d_would_use_small_5x5_flatten_k(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
    ):
        logger.debug("GEMS_THEAD CONV2D V7_SMALL_5X5_FLATTEN_K")
        return _small_5x5_flatten_k_forward(input, weight)

    if _should_use_special_3x3_p2(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
    ):
        if _should_use_flatten_m_3x3_v11(input, weight, bias, 2):
            logger.debug("GEMS_THEAD CONV2D V11_3X3_FLATTEN_M_P2")
            return _flatten_m_3x3_v11_forward(input, weight, bias, 2)
        logger.debug("GEMS_THEAD CONV2D V4_3X3_P2_M128_TAIL2")
        return _special_3x3_p2_forward(
            input,
            weight,
            bias,
        )

    if _should_use_special_3x3_valid(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
    ):
        if _should_use_flatten_m_3x3_v11(input, weight, bias, 0):
            logger.debug("GEMS_THEAD CONV2D V11_3X3_FLATTEN_M_VALID")
            return _flatten_m_3x3_v11_forward(input, weight, bias, 0)
        logger.debug("GEMS_THEAD CONV2D V4_3X3_VALID_M64_M64")
        return _special_3x3_valid_forward(
            input,
            weight,
            bias,
        )

    if _should_use_special_3x3(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
    ):
        logger.debug("GEMS_THEAD CONV2D V3_3X3_M128_K64_N32")
        return _special_3x3_forward(
            input,
            weight,
            bias,
        )

    if _should_use_large_5x5_co64_v18(
        input, weight, bias, stride, padding, dilation, groups
    ):
        logger.debug("GEMS_THEAD CONV2D V18_LARGE_5X5_CO64_PAIRED_K")
        return _large_5x5_co64_v18_forward(input, weight)

    if _should_use_large_5x5_co64_v17(
        input, weight, bias, stride, padding, dilation, groups
    ):
        logger.debug("GEMS_THEAD CONV2D V17_LARGE_5X5_CO64_FLATTEN_M_BM_TUNING")
        return _large_5x5_co64_v17_forward(input, weight)

    if _should_use_large_5x5_co64_v16(
        input, weight, bias, stride, padding, dilation, groups
    ):
        logger.debug("GEMS_THEAD CONV2D V16_LARGE_5X5_CO64_FLATTEN_M")
        return _large_5x5_co64_v16_forward(input, weight)

    if _should_use_large_5x5_co64_v14(
        input, weight, bias, stride, padding, dilation, groups
    ):
        logger.debug("GEMS_THEAD CONV2D V14_LARGE_5X5_CO64_2D_TILED")
        return _large_5x5_co64_v14_forward(input, weight)

    if _should_use_packed_weight(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
    ):
        resolved_padding = _resolve_fast_padding(
            input,
            weight,
            stride,
            padding,
            dilation,
        )
        pad_h, pad_w = resolved_padding

        stride_h, stride_w = _normalize_2d(stride, "stride")
        dilation_h, dilation_w = _normalize_2d(dilation, "dilation")
        batch, channels_per_group, in_h, in_w = input.shape
        _, _, kernel_h, kernel_w = weight.shape

        out_h = _conv2d_output_size(
            in_h,
            kernel_h,
            stride_h,
            pad_h,
            dilation_h,
        )
        out_w = _conv2d_output_size(
            in_w,
            kernel_w,
            stride_w,
            pad_w,
            dilation_w,
        )

        use_cl = _should_convert_input_to_channels_last(
            input,
            batch,
            out_h,
            out_w,
            channels_per_group,
            kernel_h,
            kernel_w,
            groups,
        )

        if use_cl:
            logger.debug("GEMS_THEAD CONV2D V2_FUSED_NCHW_CL_PAD_PACKED")
        else:
            logger.debug("GEMS_THEAD CONV2D V1_PACKED_WEIGHT")

        return _packed_conv2d_forward(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
        )

    logger.debug("GEMS_THEAD CONV2D GENERIC_FALLBACK")
    return _generic_conv2d(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
    )
