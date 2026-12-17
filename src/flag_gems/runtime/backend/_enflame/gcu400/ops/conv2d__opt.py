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
import math

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems import runtime
from flag_gems.utils import libentry
from flag_gems.utils.device_info import is_amd_radeon

logger = logging.getLogger(__name__)

# Radeon has no fp32 matrix instruction: an "ieee" fp32 dot unrolls into scalar
# FMAs whose compile time explodes, so use bf16x6 (WMMA, fp32-level accuracy).
# Everywhere else keep ieee, i.e. the previous allow_tf32=False.
_DOT_PRECISION = tl.constexpr("bf16x6" if is_amd_radeon() else "ieee")


def conv2d_output_size(
    in_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
) -> int:
    """
    Determines the output size of a 2D convolution operation.

    Args:
        in_size: Input size.
        kernel_size: Kernel size.
        stride: Stride.
        padding: Padding.
        dilation: Dilation.

    Returns:
        Output size of 2D convolution.
    """
    return (in_size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


@libentry()
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_NI_HO_WO": 32, "BLOCK_CI": 16, "BLOCK_CO": 32},
            num_warps=4,
            num_stages=2,
        )
    ],
    # Backward-only kernel since the forward moved to the implicit-GEMM
    # conv2d_implicit_gemm_kernel_taps (see _launch_conv2d_implicit_gemm); the
    # backward path keeps this form because the dgrad kernel has no measured
    # counterpart yet.
    key=[
        "in_n",
        "weight_c",
        "input_height",
        "input_width",
        "out_c",
        "out_height",
        "out_width",
        "weight_height",
        "weight_width",
        "stride_height",
        "stride_width",
        "padding_height",
        "padding_width",
        "groups",
    ],
)
@triton.jit
def conv2d_forward_kernel(
    input_pointer,
    weight_pointer,
    output_pointer,
    bias_pointer,
    in_n,
    input_height,
    input_width,
    out_c,
    out_height,
    out_width,
    input_n_stride,
    input_c_stride,
    input_height_stride,
    input_width_stride,
    weight_n_stride,
    weight_c_stride,
    weight_height_stride,
    weight_width_stride,
    output_n_stride,
    output_c_stride,
    output_height_stride,
    output_width_stride,
    weight_c: tl.constexpr,
    weight_height: tl.constexpr,
    weight_width: tl.constexpr,
    stride_height: tl.constexpr,
    stride_width: tl.constexpr,
    padding_height: tl.constexpr,
    padding_width: tl.constexpr,
    dilation_height: tl.constexpr,
    dilation_width: tl.constexpr,
    groups: tl.constexpr,
    BLOCK_NI_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    pid_ni_ho_wo = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_group = tl.program_id(2)

    # Workaround: on GCU the first 12 lanes of every CTA produce wrong dot
    # results. Reserve them as invalid (masked) rows so valid rows start at
    # lane 12. Keep PAD_LANES in sync with the grid computation on the host.
    # GCU400: the gcu-triton-fusion pass crashes with num_warps=1, and the original PAD_LANES=12
    # workaround was designed for the num_warps=1 dot-lane error, causing ~50% wrong elements
    # with num_warps>=2. Here use contiguous row mapping with num_warps=8/num_stages=2.
    PAD_LANES = 0  # noqa: F841
    lanes = tl.arange(0, BLOCK_NI_HO_WO)
    ni_ho_wo_offset = pid_ni_ho_wo * BLOCK_NI_HO_WO + lanes
    valid_row = lanes >= 0
    safe_offset = ni_ho_wo_offset
    ni_ho_offset = safe_offset // out_width
    in_n_point_value = ni_ho_offset // out_height
    output_height_point_value = ni_ho_offset % out_height
    output_width_point_value = safe_offset % out_width

    # Load the input and weight pointers. input and weight are of shape
    # [in_n, groups, in_c, input_height, input_width] and [groups, out_c, in_c, weight_height, weight_width]
    out_per_group_c = out_c // groups
    output_c_offset = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    input_pointer += (
        input_n_stride * in_n_point_value + input_c_stride * pid_group * weight_c
    )[:, None]
    weight_pointer += (
        weight_n_stride * output_c_offset
        + weight_n_stride * pid_group * out_per_group_c
    )[None, :]

    accum = tl.zeros((BLOCK_NI_HO_WO, BLOCK_CO), dtype=tl.float32)
    BLOCK_CI_COUNT = (weight_c + BLOCK_CI - 1) // BLOCK_CI
    for hwc in range(weight_height * weight_width * BLOCK_CI_COUNT):
        c = (hwc % BLOCK_CI_COUNT) * BLOCK_CI
        hw = hwc // BLOCK_CI_COUNT
        h = hw // weight_width
        w = hw % weight_width

        input_c_offset = c + tl.arange(0, BLOCK_CI)
        input_height_offset = (
            h * dilation_height
            - padding_height
            + stride_height * output_height_point_value
        )
        input_width_offset = (
            w * dilation_width - padding_width + stride_width * output_width_point_value
        )

        curr_input_pointer = (
            input_pointer
            + (input_c_stride * input_c_offset)[None, :]
            + (input_height_stride * input_height_offset)[:, None]
            + (input_width_stride * input_width_offset)[:, None]
        )
        curr_weight_pointer = (
            weight_pointer
            + (weight_c_stride * input_c_offset)[:, None]
            + (weight_height_stride * h)
            + (weight_width_stride * w)
        )

        input_mask = (
            valid_row[:, None]
            & (in_n_point_value < in_n)[:, None]
            & (input_c_offset < weight_c)[None, :]
            & (0 <= input_height_offset)[:, None]
            & (input_height_offset < input_height)[:, None]
            & (0 <= input_width_offset)[:, None]
            & (input_width_offset < input_width)[:, None]
        )
        weight_mask = (input_c_offset < weight_c)[:, None] & (
            output_c_offset < out_per_group_c
        )[None, :]

        # GCU400: the fp16/bf16 load path lets masked-out lanes reach the dot
        # (measured: a 1x1 kernel with padding=1 returns `in_c - 1` on the
        # border instead of 0; fp32 is exact, and `other=0.0` / clamping the
        # pointer does not help because the lanes are re-read inside the dot).
        # Zero them explicitly right before the dot, which is operand-level and
        # therefore not something the load lowering can drop.
        input_block = tl.load(curr_input_pointer, mask=input_mask, other=0.0)
        weight_block = tl.load(curr_weight_pointer, mask=weight_mask, other=0.0)
        input_block = tl.where(input_mask, input_block, 0.0)

        accum += tl.dot(input_block, weight_block, input_precision=_DOT_PRECISION)
    bias_pointer += (pid_group[None] * out_per_group_c)[None, :] + output_c_offset[
        None, :
    ]
    mask_bias = (output_c_offset < out_per_group_c)[None, :]
    bias = tl.load(bias_pointer, mask_bias).to(tl.float32)
    accum += bias
    output_pointer += (
        (output_n_stride * in_n_point_value)[:, None]
        + (output_c_stride * (pid_group * out_per_group_c + output_c_offset))[None, :]
        + (output_height_stride * output_height_point_value)[:, None]
        + (output_width_stride * output_width_point_value)[:, None]
    )
    output_mask = (
        valid_row[:, None]
        & (in_n_point_value < in_n)[:, None]
        & (output_c_offset < out_per_group_c)[None, :]
        & (output_height_point_value < out_height)[:, None]
        & (output_width_point_value < out_width)[:, None]
    )

    tl.store(output_pointer, accum, mask=output_mask)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("conv2d_backward_weight"),
    key=[
        "in_n",
        "input_height",
        "input_width",
        "weight_height",
        "weight_width",
        "input_c",
        "stride_height",
        "stride_width",
        "out_height",
        "out_width",
        "out_c",
        "padding_height",
        "padding_width",
    ],
)
@triton.jit
def conv2d_backward_kernel_weight(
    input_pointer,
    out_grad_pointer,
    weight_pointer,
    input_n_stride,
    input_c_stride,
    input_height_stride,
    input_width_stride,
    weight_n_stride,
    weight_c_stride,
    weight_height_stride,
    weight_width_stride,
    output_n_stride,
    output_c_stride,
    output_height_stride,
    output_width_stride,
    input_height,
    input_width,
    weight_height,
    weight_width,
    input_c,
    in_n,
    stride_height,
    stride_width,
    out_height,
    out_width,
    out_c,
    padding_height,
    padding_width,
    dilation_height,
    dilation_width,
    BLOCK_NO: tl.constexpr,
    BLOCK_CI_HK_WK: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    # load out_grad n (groups out_c)  ho wo
    # load weight (groups out_c) ci h w
    # load input n (groups ci)  hi wi

    # init pid and offset 0 for ci*hk*wk, 1 for groups, 2 for co.
    pid_ci_hk_wk = tl.program_id(0)
    pid_groups = tl.program_id(1)
    pid_co = tl.program_id(2)

    # caculate ci weight_height weight_weight value in kernel
    ci_hk_wk_offset = pid_ci_hk_wk * BLOCK_CI_HK_WK + tl.arange(0, BLOCK_CI_HK_WK)
    ci_hk_offset = ci_hk_wk_offset // weight_width
    ci_point_value = ci_hk_offset // weight_height
    weight_height_point_value = ci_hk_offset % weight_height
    weight_width_point_value = ci_hk_wk_offset % weight_width

    # caculate init pointer info of tensors
    output_c_offset = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    out_grad_pointer += (output_c_offset * output_c_stride)[None, :] + (
        pid_groups[None] * output_c_stride * out_c
    )[:, None]

    weight_pointer += (
        pid_groups * weight_n_stride * out_c + output_c_offset * weight_n_stride
    )[None, :] + (
        ci_point_value * weight_c_stride
        + weight_height_point_value * weight_height_stride
        + weight_width_point_value * weight_width_stride
    )[
        :, None
    ]

    input_pointer += (ci_point_value * input_c_stride[None])[:, None] + (
        pid_groups[None] * input_c_stride * input_c
    )[None, :]

    # calculate the values of the input based on the width and height of the output by looping
    accum = tl.zeros((BLOCK_CI_HK_WK, BLOCK_CO), dtype=tl.float32)
    for h in range(0, out_height):
        for w in range(0, out_width):
            for n in range(0, in_n, BLOCK_NO):
                output_n_offset = n + tl.arange(0, BLOCK_NO)

                # caculate input pointer to [cin*kh*kw, *] out_grad pointer to [*, out_c], N*hout*wout as reduce dim
                curr_out_grad_pointer = (
                    out_grad_pointer
                    + (
                        output_n_offset * output_n_stride
                        + h * output_height_stride
                        + w * output_width_stride
                    )[:, None]
                )
                out_grad_mask = (output_n_offset < in_n)[:, None] & (
                    output_c_offset < out_c
                )[None, :]

                curr_out_grad = tl.load(curr_out_grad_pointer, mask=out_grad_mask)

                input_height_offset = (
                    weight_height_point_value * dilation_height
                    - padding_height
                    + stride_height * h
                )

                input_width_offset = (
                    weight_width_point_value * dilation_width
                    - padding_width
                    + stride_width * w
                )

                curr_input_pointer = (
                    input_pointer
                    + (input_n_stride * output_n_offset)[None, :]
                    + (input_height_stride * input_height_offset)[:, None]
                    + (input_width_stride * input_width_offset)[:, None]
                )
                input_mask = (
                    (output_n_offset < in_n)[None, :]
                    & (ci_point_value < input_c)[:, None]
                    & (0 <= input_height_offset)[:, None]
                    & (input_height_offset < input_height)[:, None]
                    & (0 <= input_width_offset)[:, None]
                    & (input_width_offset < input_width)[:, None]
                )

                curr_input = tl.load(curr_input_pointer, mask=input_mask)
                accum += tl.dot(
                    curr_input, curr_out_grad, input_precision=_DOT_PRECISION
                )

    weight_mask = (
        (ci_point_value < input_c)[:, None]
        & (output_c_offset < out_c)[None, :]
        & (weight_height_point_value < weight_height)[:, None]
        & (weight_width_point_value < weight_width)[:, None]
    )
    tl.store(weight_pointer, accum, weight_mask)


@libentry()
@triton.jit
def conv2d_implicit_gemm_kernel_taps(
    x_ptr,
    w2_ptr,
    b_ptr,
    out_ptr,
    N,
    C_in_pg,
    C_out_pg,
    C_out,
    OUT0,
    OUT1,
    OUT2,
    IN0,
    IN1,
    IN2,
    S0,
    S1,
    S2,
    P0,
    P1,
    P2,
    DL0,
    DL1,
    DL2,
    x_ns,
    x_cs,
    x_0s,
    x_1s,
    x_2s,
    out_ns,
    out_cs,
    out_0s,
    out_1s,
    out_2s,
    F32: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FULL_K: tl.constexpr,
    KVOL: tl.constexpr,
    K12: tl.constexpr,
    K2: tl.constexpr,
):
    """Implicit-GEMM conv2d that reduces one kernel tap at a time.

    Reduction index is the input channel and the tap loop is hoisted out of the
    inner block, so the inner tile needs no per-element index decode:

    * A tile shape (BLOCK_K=ic, BLOCK_M=flattened output position) with the
      spatial axis innermost -> contiguous vectorised loads, and the padding
      mask depends on the tap only, so it is computed once per tap as a 1-D
      vector and broadcast over the ic axis.
    * B tile comes from ``w2`` = weight.permute(kh, kw, oc, ic).contiguous()
      (a tiny one-off repack on the host side), so shape (BLOCK_N=oc,
      BLOCK_K=ic) is contiguous along ic.
    * tl.dot(bt, at) yields (BLOCK_N, BLOCK_M), which is already the layout
      that lets the store be contiguous along the output position, so no
      tl.trans is needed anywhere in the loop.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_g = tl.program_id(2)

    M = N * OUT0 * OUT1 * OUT2

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_m_c = tl.where(mask_m, offs_m, 0)

    o2 = offs_m_c % OUT2
    t1 = offs_m_c // OUT2
    o1 = t1 % OUT1
    t0 = t1 // OUT1
    o0 = t0 % OUT0
    bidx = t0 // OUT0

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < C_out_pg
    co_g = pid_g * C_out_pg + offs_n
    offs_n_c = tl.where(mask_n, co_g, 0)

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    ko = tl.arange(0, BLOCK_K)

    for tap in range(0, KVOL):
        ka = tap // K12
        rem = tap % K12
        kb = rem // K2
        kc = rem % K2

        i0 = o0 * S0 - P0 + ka * DL0
        v0 = (i0 >= 0) & (i0 < IN0)
        i1 = o1 * S1 - P1 + kb * DL1
        v1 = (i1 >= 0) & (i1 < IN1)
        i2 = o2 * S2 - P2 + kc * DL2
        v2 = (i2 >= 0) & (i2 < IN2)
        ok_m = mask_m & v0 & v1 & v2
        base_m = (
            bidx * x_ns
            + tl.where(v0, i0, 0) * x_0s
            + tl.where(v1, i1, 0) * x_1s
            + tl.where(v2, i2, 0) * x_2s
        )
        # Repacked weight row block for this tap: (tap, oc, ic).
        w_tap = tap * (C_out * C_in_pg) + offs_n_c * C_in_pg

        for cstart in range(0, C_in_pg, BLOCK_K):
            ci = cstart + ko
            if FULL_K:
                at = tl.load(
                    x_ptr + base_m[None, :] + (pid_g * C_in_pg + ci)[:, None] * x_cs,
                    mask=ok_m[None, :],
                    other=0.0,
                )
                bt = tl.load(
                    w2_ptr + w_tap[:, None] + ci[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                )
            else:
                cmask = ci < C_in_pg
                ci_c = tl.where(cmask, ci, 0)
                at = tl.load(
                    x_ptr + base_m[None, :] + (pid_g * C_in_pg + ci_c)[:, None] * x_cs,
                    mask=cmask[:, None] & ok_m[None, :],
                    other=0.0,
                )
                bt = tl.load(
                    w2_ptr + w_tap[:, None] + ci_c[None, :],
                    mask=mask_n[:, None] & cmask[None, :],
                    other=0.0,
                )

            if F32:
                acc = tl.dot(bt, at, acc, input_precision="ieee")
            else:
                acc = tl.dot(bt, at, acc)

    if HAS_BIAS:
        bv = tl.load(b_ptr + offs_n_c, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bv[:, None]

    ooff = (
        offs_n_c[:, None] * out_cs
        + bidx[None, :] * out_ns
        + o0[None, :] * out_0s
        + o1[None, :] * out_1s
        + o2[None, :] * out_2s
    )
    smask = mask_n[:, None] & mask_m[None, :]
    tl.store(out_ptr + ooff, acc.to(out_ptr.dtype.element_ty), mask=smask)


# Tile table + launch harness for the forward pass; conv2d only needs the 2-D
# specialization, so the rank decoding collapses with IN2 = OUT2 = 1 and the
# trailing strides zero.


def _next_pow2(v, lo, hi):
    """Clamp ``v`` up to a power of two inside ``[lo, hi]``."""
    p = lo
    while p < v and p < hi:
        p *= 2
    return p


# Below this many implicit-GEMM MACs the kernel retires inside its own launch
# latency, so the tiling cannot be the bottleneck and is left alone.
_COMPUTE_BOUND_MACS = 1 << 20

# Wide A-tile policy (see _select_tiles): a 512-row tile is worth it from 4K
# output rows up, and only while the K strip stays at most 64 wide.
_WIDE_BLOCK_M = 512
_WIDE_BLOCK_M_5X5 = 1024
# Tile used when the B side is 64 wide and the K strip is at most 32.
_MID_BLOCK_M = 512
_WIDE_BLOCK_M_MIN_M = 4096
_WIDE_BLOCK_K_MAX = 64
# Problems below this many output rows cannot amortise the widest A tile.
_SMALL_TILE_M = 32768
_SMALL_BLOCK_M = 128


def _select_tiles(M, C_out_pg, C_in_pg, KDIM, is_ieee_fp32):
    """Pick implicit-GEMM tiles for a 2-D (M, C_out_pg, KDIM) problem.

    Measured on the conv2d bench core shapes, Triton GCU 4.1.6 (do_bench
    median, 12 shape families x 16 tile variants, all variants value-checked
    against a CPU reference):

      * num_warps=1 wins by 10-13x everywhere (a single warp keeps the MMA
        pipeline ownership intact; w2/w4 split the operand tiles across warps
        and serialize the dot issue path). BK stays 32: BK=64 doubles the
        2-D index/mask vectors and loses 2.5-3x.
      * 16-bit keeps BM=128; the BN floor drops from 64 to 32 - the masked
        half-tile costs nothing while the halved B-side traffic pays 2-4%
        on every shape (e.g. 20.6ms vs 21.1ms at (32,64,128,128)x3x3;
        104.2ms vs 107.4ms at (32,64,210,210)x5x5).
      * fp32 (ieee FMA, no MMA) keeps the shallow BM=64 tile of the
        convolution op and takes BN=32 as well (25541us vs 26811us at
        (32,64,128,128); 153459us vs 157764us at (32,64,210,210)x5x5;
        359.6us vs 366.2us and 1870us vs 1905us on the small/mid shapes).

    Re-measured on Triton GCU 3.6.0, a 512-row A tile is 1.5-2.2x faster as
    soon as the tap loop is long enough to amortise it, but only while both
    the B tile and the K strip stay narrow:
      * 2.16x at (32,64,128,128)x3x3 bf16/fp16 (10.46ms -> 4.85ms),
        1.56x at (32,64,210,210)x5x5 (17.89ms -> 11.44ms),
        2.04x at (16,32,24,24)x3x3 g2 (0.281ms -> 0.138ms),
        4.16x at (32,64,128,128)x3x3 fp32-ieee (20.19ms -> 4.85ms).
      * it loses once the problem shrinks below ~4K rows
        (0.0517ms -> 0.0865ms at (16,32,12,12)x3x3 g2, only 5 M blocks) or
        once BLOCK_K grows to 128 ((8,128,64,64)x3x3: 0.954ms -> 2.61ms):
        the wide A tile then quadruples the A-side DSM footprint.
      * a 64-wide B tile with a narrow K strip wants 256 rows, not 512:
        (64,32,210,210)x5x5 s2 31.47ms (BM=128) -> 20.91ms (BM=256), while
        BM=512 gives only 25.01ms.
    """
    if M * C_out_pg * KDIM < _COMPUTE_BOUND_MACS:
        return 32, 16, 32, 1
    block_k = _next_pow2(C_in_pg, 8, 128)
    wide_tile = M >= _WIDE_BLOCK_M_MIN_M and block_k <= _WIDE_BLOCK_K_MAX
    wide_bm = _WIDE_BLOCK_M_5X5 if KDIM // C_in_pg > 9 else _WIDE_BLOCK_M
    if is_ieee_fp32:
        bn = _next_pow2(C_out_pg, 16, 64)
        if KDIM <= 64:
            return 128, 64, 32, 1
        if wide_tile:
            if M < _SMALL_TILE_M and bn >= 32:
                return 128, bn, 32, 1
            if KDIM // C_in_pg > 16:
                return 256, bn, 32, 1
            return _WIDE_BLOCK_M, bn, 32, 1
        return 64, bn, 32, 1
    block_n = _next_pow2(C_out_pg, 16 if block_k >= 16 else 32, 128)
    if wide_tile and block_n <= 32:
        # Narrow-B small problems pay more for the wide A tile than they save.
        if M < _SMALL_TILE_M and block_n >= 32:
            return _SMALL_BLOCK_M, block_n, 32, 1
        return wide_bm, block_n, 32, 1
    if M >= _WIDE_BLOCK_M_MIN_M and block_n <= 64 and block_k <= 32:
        return _MID_BLOCK_M, block_n, 32, 1
    return 128, block_n, 32, 1


def _use_row_block_conv_forward(
    in_n, in_c_pg, out_c_pg, out_height, out_width, stride_w, dilation_w
):
    """Pick the row-block transposed-GEMM forward only where its output-width
    axis stays affine (width stride/dilation 1) and the channel tiles are wide
    enough to fold several image rows per dot; elsewhere the flat per-tap
    kernel is faster."""
    if stride_w != 1 or dilation_w != 1:
        return False
    if in_c_pg < 32 or out_c_pg < 16 or out_width < 16:
        return False
    return in_n * out_height * out_width >= 8192


def _launch_conv2d_implicit_gemm(
    x, w, bias, stride, padding, dilation, groups, out_height, out_width
):
    n_ = int(x.shape[0])
    c_in_pg = int(x.shape[1]) // groups
    c_out = int(w.shape[0])
    c_out_pg = c_out // groups
    kvol = int(w.shape[2]) * int(w.shape[3])
    kdim = c_in_pg * kvol
    m = n_ * out_height * out_width

    out = torch.empty(
        (n_, c_out, out_height, out_width), device=x.device, dtype=x.dtype
    )
    if m <= 0 or c_out_pg <= 0 or kdim <= 0 or c_out <= 0:
        return out

    has_bias = bias is not None and int(bias.numel()) > 0
    b_ptr = bias if has_bias else x

    block_m, block_n, block_k, num_warps = _select_tiles(
        m, c_out_pg, c_in_pg, kdim, x.dtype == torch.float32
    )
    # (kh, kw, oc, ic) layout so that both GEMM operands are contiguous along
    # their innermost tile axis. Repack cost is C_out*C_in*KVOL elements, i.e.
    # negligible next to the N*C_out*OH*OW output.
    w2 = w.permute(2, 3, 0, 1).contiguous()
    # The tap loop reduces over the input channels and the channel axis is
    # further tiled by BLOCK_K inside the kernel (see the cstart loop), so
    # BLOCK_K only has to be a power of two. fp32 instances with BLOCK_K=128
    # fail ISA assembly on GCU400 (ld.lld: R_DTU_ADDR16_*_ICALL cannot be used
    # against the si8 conversion helper), so that path is capped at 64.
    block_k = _next_pow2(c_in_pg, 8, 64 if x.dtype == torch.float32 else 128)

    grid = (triton.cdiv(m, block_m), triton.cdiv(c_out_pg, block_n), groups)
    conv2d_implicit_gemm_kernel_taps[grid](
        x,
        w2,
        b_ptr,
        out,
        n_,
        c_in_pg,
        c_out_pg,
        c_out,
        out_height,
        out_width,
        1,
        int(x.shape[2]),
        int(x.shape[3]),
        1,
        stride[0],
        stride[1],
        1,
        padding[0],
        padding[1],
        0,
        dilation[0],
        dilation[1],
        1,
        int(x.stride(0)),
        int(x.stride(1)),
        int(x.stride(2)),
        int(x.stride(3)),
        0,
        int(out.stride(0)),
        int(out.stride(1)),
        int(out.stride(2)),
        int(out.stride(3)),
        0,
        F32=(x.dtype == torch.float32),
        HAS_BIAS=has_bias,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        FULL_K=(c_in_pg % block_k == 0 and block_k >= 16),
        KVOL=kvol,
        K12=int(w.shape[3]),
        K2=1,
        num_warps=num_warps,
    )
    return out


class Conv2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias, stride, padding, dilation, groups):
        logger.debug("GEMS_ENFLAME_GCU400 CONV2D")
        assert weight.ndim == 4, "Weights must be 4D, received shape {weight.shape}"
        assert (
            bias is None or bias.ndim == 1
        ), "Bias must be 1D, received shape {bias.shape}"

        assert (
            input.shape[1] == groups * weight.shape[1]
        ), "Incompatible input ({input.shape}) and weights ({weight.shape}) shape with {groups} groups"
        assert (
            bias is None or weight.shape[0] == bias.shape[0]
        ), "Incompatible weights ({weight.shape}) and bias ({bias.shape}) shape"

        if isinstance(stride, (list, tuple)):
            stride_height, stride_width = stride
        else:
            stride_height = stride_width = stride

        if isinstance(padding, (list, tuple)):
            padding_height, padding_width = padding
        else:
            padding_height = padding_width = padding

        if isinstance(dilation, (list, tuple)):
            dilation_height, dilation_width = dilation
        else:
            dilation_height = dilation_width = dilation

        in_n, _, input_height, input_width = input.shape
        out_c, weight_c, weight_height, weight_width = weight.shape

        out_height = conv2d_output_size(
            input_height, weight_height, stride_height, padding_height, dilation_height
        )
        out_width = conv2d_output_size(
            input_width, weight_width, stride_width, padding_width, dilation_width
        )

        # Forward = one implicit-GEMM kernel launch (see
        # _launch_conv2d_implicit_gemm). The K<16 channel-padding dance of the
        # per-tap kernel is not needed here: BLOCK_K stays 32 and masked K
        # lanes contribute zeros to the dot.
        if _use_row_block_conv_forward(
            in_n,
            int(input.shape[1]) // groups,
            out_c // groups,
            out_height,
            out_width,
            stride_width,
            dilation_width,
        ):
            from .convolution_overrideable import _conv2d_forward

            output = _conv2d_forward(
                input,
                weight,
                bias,
                (stride_height, stride_width),
                (padding_height, padding_width),
                (dilation_height, dilation_width),
                groups,
            )
        else:
            output = _launch_conv2d_implicit_gemm(
                input,
                weight,
                bias,
                (stride_height, stride_width),
                (padding_height, padding_width),
                (dilation_height, dilation_width),
                groups,
                out_height,
                out_width,
            )

        # Save ORIGINAL tensors for backward
        ctx.save_for_backward(weight, input, bias)

        ctx.stride = (stride_height, stride_width)
        ctx.padding = (padding_height, padding_width)
        ctx.dilation = (dilation_height, dilation_width)

        ctx.weight_info = (
            int(out_c / groups),
            weight_c,
            weight_height,
            weight_width,
        )
        ctx.input_info = (in_n, input_height, input_width)
        ctx.out_info = (out_height, out_width)

        ctx.device = input.device
        ctx.groups = groups

        return output

    @staticmethod
    def backward(ctx, out_grad):
        logger.debug("GEMS_ENFLAME_GCU400 CONV2D_VJP")
        weight, input, bias = ctx.saved_tensors
        # (out_c equals origin cout divide groups)
        out_c, weight_c, weight_height, weight_width = ctx.weight_info
        in_n, input_height, input_width = ctx.input_info
        out_height, out_width = ctx.out_info

        device = ctx.device
        groups = ctx.groups

        stride_height, stride_width = ctx.stride
        dilation_height, dilation_width = ctx.dilation
        padding_height, padding_width = ctx.padding

        revert_padding_height = dilation_height * (weight_height - 1) - padding_height
        revert_padding_width = dilation_width * (weight_width - 1) - padding_width
        revert_weight = weight.clone()
        revert_weight = flag_gems.flip(revert_weight, dims=[2, 3]).contiguous()

        if groups != 1:
            revert_weight = revert_weight.reshape(
                groups, out_c, weight_c, weight_height, weight_width
            )
            revert_weight = revert_weight.transpose(1, 2)
            revert_weight = revert_weight.reshape(
                groups * weight_c, out_c, weight_height, weight_width
            ).contiguous()
        else:
            revert_weight = revert_weight.transpose(0, 1).contiguous()

        new_out_height = out_grad.shape[2] + (stride_height - 1) * (
            out_grad.shape[2] - 1
        )
        new_out_width = out_grad.shape[3] + (stride_width - 1) * (out_grad.shape[3] - 1)

        new_out = torch.zeros(
            out_grad.shape[0],
            out_grad.shape[1],
            new_out_height,
            new_out_width,
            device=device,
            dtype=out_grad.dtype,
        )

        # copy out_grad to new_out
        if stride_height > 1 or stride_width > 1:
            for i in range(out_grad.shape[2]):
                for j in range(out_grad.shape[3]):
                    new_out[:, :, i * (stride_height), j * (stride_width)] = out_grad[
                        :, :, i, j
                    ]
        else:
            new_out = out_grad

        input_back = torch.zeros(
            in_n,
            weight_c * groups,
            input_height,
            input_width,
            dtype=torch.float32,
            device=device,
        )

        grid = lambda META: (
            triton.cdiv(
                out_grad.shape[0] * input_height * input_width, META["BLOCK_NI_HO_WO"]
            ),
            triton.cdiv(int(weight_c), META["BLOCK_CO"]),
            groups,
        )
        bias_zero = torch.zeros(groups * weight_c, device=device, dtype=out_grad.dtype)

        # Backward path: out_c is passed as kernel's weight_c (constexpr K dim).
        # When out_c < 16, AABS shrinks BLOCK_CI below 16, violating tl.dot K>=16.
        # Pad revert_weight (dim=1) and new_out (channel dim) so the K dim >= 16.
        _MIN_DOT_K = 16
        bwd_weight_c = out_c  # This becomes the kernel's weight_c constexpr
        if bwd_weight_c < _MIN_DOT_K:
            pad_c = _MIN_DOT_K - bwd_weight_c
            # Pad revert_weight on dim=1 (the out_c/group dimension)
            # revert_weight shape: [groups*weight_c, out_c, kH, kW]
            revert_weight = flag_gems.pad(revert_weight, (0, 0, 0, 0, 0, pad_c))
            # Pad new_out on channel dim (dim=1).
            # new_out shape: [N, groups*out_c, H, W]
            # Each group has out_c channels, need to pad each group to _MIN_DOT_K.
            if groups == 1:
                new_out = flag_gems.pad(new_out, (0, 0, 0, 0, 0, pad_c))
            else:
                N_bwd, C_bwd, H_bwd, W_bwd = new_out.shape
                new_out = new_out.reshape(N_bwd, groups, out_c, H_bwd, W_bwd)
                new_out = flag_gems.pad(new_out, (0, 0, 0, 0, 0, pad_c))
                new_out = new_out.reshape(N_bwd, groups * (out_c + pad_c), H_bwd, W_bwd)
            bwd_weight_c = bwd_weight_c + pad_c

        conv2d_forward_kernel[grid](
            new_out,
            revert_weight,
            input_back,
            bias_zero,
            out_grad.shape[0],
            new_out_height,
            new_out_width,
            groups * weight_c,
            input_height,
            input_width,
            *new_out.stride(),
            *revert_weight.stride(),
            *input_back.stride(),
            bwd_weight_c,
            weight_height,
            weight_width,
            1,
            1,
            revert_padding_height,
            revert_padding_width,
            dilation_height,
            dilation_width,
            groups=groups,
        )

        weight_back = torch.zeros(
            out_c * groups,
            weight_c,
            weight_height,
            weight_width,
            dtype=weight.dtype,
            device=device,
        )

        grid_weight = lambda meta: (
            triton.cdiv(
                weight_c * weight_height * weight_width, meta["BLOCK_CI_HK_WK"]
            ),
            groups,
            triton.cdiv(out_c, meta["BLOCK_CO"]),
        )
        conv2d_backward_kernel_weight[grid_weight](
            input,
            out_grad,
            weight_back,
            *input.stride(),
            *weight.stride(),
            *out_grad.stride(),
            input_height,
            input_width,
            weight_height,
            weight_width,
            weight_c,
            in_n,
            stride_height,
            stride_width,
            out_height,
            out_width,
            out_c,
            padding_height,
            padding_width,
            dilation_height,
            dilation_width,
        )
        if bias is not None:
            bias_grad = out_grad.sum(dim=(0, 2, 3))
        else:
            bias_grad = None
        return (
            input_back,
            weight_back,
            bias_grad,
            None,
            None,
            None,
            None,
        )


# todo test SymInt[2] of stride or padding
def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    logger.debug("GEMS_ENFLAME_GCU400 CONV2D")
    if isinstance(padding, str):
        if padding == "same":
            assert stride == 1, "Doesn't support any stride values other than 1 \
                in padding = 'same' mode, received stride value {stride}"
            ih = input.shape[-2]
            iw = input.shape[-1]
            kernel_size_h = weight.shape[-2]
            kernel_size_w = weight.shape[-1]
            padding_h = int(
                math.ceil(
                    (stride * (ih - 1) + 1 + dilation * (kernel_size_h - 1) - ih) / 2
                )
            )
            padding_w = int(
                math.ceil(
                    (stride * (iw - 1) + 1 + dilation * (kernel_size_w - 1) - iw) / 2
                )
            )
            oh = int(
                (ih + 2 * padding_h - dilation * (kernel_size_h - 1) - 1) / stride + 1
            )
            ow = int(
                (iw + 2 * padding_w - dilation * (kernel_size_w - 1) - 1) / stride + 1
            )
            # Use per-dimension padding so asymmetric kernels (kh != kw) pad each
            # spatial axis independently; the trailing slice trims the extra pad
            # that ceil() introduces on the bottom/right, matching torch's "same".
            padding = (padding_h, padding_w)
            return Conv2d.apply(input, weight, bias, stride, padding, dilation, groups)[
                ..., (oh - ih) :, (ow - iw) :
            ]
        elif padding == "valid":
            return Conv2d.apply(input, weight, bias, stride, 0, dilation, groups)
        else:
            raise ValueError(
                f"Unsupported padding string: {padding}, only'valild'/'same' are allowed."
            )
    else:
        return Conv2d.apply(input, weight, bias, stride, padding, dilation, groups)
