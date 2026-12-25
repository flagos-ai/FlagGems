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
    CI_COUNT: tl.constexpr,
    NOPAD: tl.constexpr = False,
    W_OIHW: tl.constexpr = False,
    w_n_stride=0,
    w_c_stride=0,
    w_h_stride=0,
    w_w_stride=1,
):
    """Implicit-GEMM conv2d that reduces one kernel tap at a time.

    Reduction index is the input channel and the tap loop is hoisted out of the
    inner block, so the inner tile needs no per-element index decode:

    * A tile shape (BLOCK_K=ic, BLOCK_M=flattened output position) with the
      spatial axis innermost -> contiguous vectorised loads, and the padding
      mask depends on the tap only, so it is computed once per tap as a 1-D
      vector and broadcast over the ic axis.
    * B tile comes from ``w2`` = weight.permute(kh, kw, oc, ic).contiguous()
      when repacked by the caller, or directly from the OIHW weight strides
      when W_OIHW is set; shape (BLOCK_N=oc, BLOCK_K=ic) is then read per tap.
    * tl.dot(bt, at) yields (BLOCK_N, BLOCK_M), which is already the layout
      that lets the store be contiguous along the output position, so no
      tl.trans is needed anywhere in the loop.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_g = tl.program_id(2)

    M = N * OUT0 * OUT1

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_m_c = tl.where(mask_m, offs_m, 0)

    t1 = offs_m_c // OUT1
    o1 = offs_m_c - t1 * OUT1
    bidx = t1 // OUT0
    o0 = t1 - bidx * OUT0
    o0_s = o0 * S0
    o1_s = o1 * S1
    bidx_x = bidx * x_ns

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < C_out_pg
    co_g = pid_g * C_out_pg + offs_n
    offs_n_c = tl.where(mask_n, co_g, 0)

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    ko = tl.arange(0, BLOCK_K)

    for tap in tl.static_range(KVOL):
        ka = tap // K12
        rem = tap % K12
        kb = rem // K2

        i0 = o0_s + (ka * DL0 - P0)
        i1 = o1_s + (kb * DL1 - P1)
        if NOPAD:
            ok_m = mask_m
            base_m = bidx_x + i0 * x_0s + i1 * x_1s
        else:
            v0 = (i0 >= 0) & (i0 < IN0)
            v1 = (i1 >= 0) & (i1 < IN1)
            ok_m = mask_m & v0 & v1
            base_m = bidx_x + tl.where(v0, i0, 0) * x_0s + tl.where(v1, i1, 0) * x_1s
        # Repacked weight row block for this tap: (tap, oc, ic).
        if W_OIHW:
            w_tap = offs_n_c * w_n_stride + ka * w_h_stride + kb * w_w_stride
        else:
            w_tap = tap * (C_out * C_in_pg) + offs_n_c * C_in_pg

        for kbi in tl.static_range(CI_COUNT):
            cstart = kbi * BLOCK_K
            ci = cstart + ko
            if FULL_K:
                at = tl.load(
                    x_ptr + base_m[None, :] + (pid_g * C_in_pg + ci)[:, None] * x_cs,
                    mask=ok_m[None, :],
                    other=0.0,
                )
                if W_OIHW:
                    bt = tl.load(
                        w2_ptr + w_tap[:, None] + ci[None, :] * w_c_stride,
                        mask=mask_n[:, None],
                        other=0.0,
                    )
                else:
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
                if W_OIHW:
                    bt = tl.load(
                        w2_ptr + w_tap[:, None] + ci_c[None, :] * w_c_stride,
                        mask=mask_n[:, None] & cmask[None, :],
                        other=0.0,
                    )
                else:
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
                return (256 if M >= 8192 else 128), bn, 32, 1
            if KDIM // C_in_pg > 16:
                return 256, bn, 32, 1
            return _WIDE_BLOCK_M, bn, 32, 1
        return 64, bn, 32, 1
    block_n = _next_pow2(C_out_pg, 16 if block_k >= 16 else 32, 128)
    if wide_tile and block_n <= 32:
        # Narrow-B small problems pay more for the wide A tile than they save.
        if M < _SMALL_TILE_M and block_n >= 32:
            return (256 if M >= 8192 else _SMALL_BLOCK_M), block_n, 32, 1
        return wide_bm, block_n, 32, 1
    if M >= _WIDE_BLOCK_M_MIN_M and block_n <= 64 and block_k <= 32:
        return _MID_BLOCK_M, block_n, 32, 1
    return 128, block_n, 32, 1


def _use_row_block_conv_forward(
    in_n, in_c_pg, out_c_pg, out_height, out_width, stride_w, dilation_w, in_width
):
    """Pick the row-block transposed-GEMM forward only where its output-width
    axis stays affine (width stride/dilation 1) and the channel tiles are wide
    enough to fold several image rows per dot; elsewhere the flat per-tap
    kernel is faster."""
    if stride_w not in (1, 2) or dilation_w != 1:
        return False
    if stride_w == 2 and in_width % 2:
        return False
    if in_c_pg < 16 or out_c_pg < 16 or out_width < 4:
        return False
    return in_n * out_height * out_width >= 16384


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
    # The tap loop reduces over the input channels and the channel axis is
    # further tiled by BLOCK_K inside the kernel (see the cstart loop), so
    # BLOCK_K only has to be a power of two. fp32 instances with BLOCK_K=128
    # fail ISA assembly on GCU400 (ld.lld: R_DTU_ADDR16_*_ICALL cannot be used
    # against the si8 conversion helper), so that path is capped at 64.
    block_k = _next_pow2(c_in_pg, 8, 64 if x.dtype == torch.float32 else 128)

    grid = (triton.cdiv(m, block_m), triton.cdiv(c_out_pg, block_n), groups)
    conv2d_implicit_gemm_kernel_taps[grid](
        x,
        w,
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
        CI_COUNT=(c_in_pg + block_k - 1) // block_k,
        NOPAD=(padding[0] == 0 and padding[1] == 0),
        W_OIHW=True,
        w_n_stride=int(w.stride(0)),
        w_c_stride=int(w.stride(1)),
        w_h_stride=int(w.stride(2)),
        w_w_stride=int(w.stride(3)),
        num_warps=num_warps,
    )
    return out


def _conv2d_np2(v):
    return 1 << (max(1, int(v)) - 1).bit_length()


def _conv2d_rp_pack(
    groups,
    co_pad,
    ci_pad,
    kw,
    kh,
    kh_pad,
    kh_c,
    block_kw,
    block_ci,
    c_out_pg,
    c_in_pg,
    repack=True,
):
    rp_a = (c_out_pg << 16) | c_in_pg
    rp_b = (
        kw
        | (kh << 4)
        | (kh_pad << 8)
        | (kh_c << 13)
        | (block_kw << 18)
        | (block_ci << 25)
    )
    rp_c = groups | (co_pad << 4) | (ci_pad << 16) | ((1 if repack else 0) << 31)
    return rp_a, rp_b, rp_c


def _conv2d_floor_pow2(v):
    p = 1
    while p * 2 <= v:
        p *= 2
    return p


def _conv2d_alloc_scratch(dev, dt, shape, slack=0, zero=False):
    total = 1
    for d in shape:
        total *= d
    if zero:
        return torch.zeros(total + slack, device=dev, dtype=dt)
    return torch.empty(total + slack, device=dev, dtype=dt)


_BAND_WS_KEY = None
_BAND_WS_BUF = None


def _conv2d_band_scratch(dev, dt, shape, slack, pad_geom):
    global _BAND_WS_KEY, _BAND_WS_BUF
    key = (dev, dt, shape, slack, pad_geom)
    buf = _BAND_WS_BUF
    if _BAND_WS_KEY == key and buf is not None:
        return buf, True
    total = 1
    for d in shape:
        total *= d
    buf = torch.zeros(total + slack, device=dev, dtype=dt)
    _BAND_WS_KEY = key
    _BAND_WS_BUF = buf
    return buf, False


@libentry()
@triton.jit
def _conv2d_fill_kernel(y_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    gstride = tl.num_programs(0)
    nblk = (total + BLOCK - 1) // BLOCK
    offs = tl.arange(0, BLOCK)
    z = tl.zeros((BLOCK,), dtype=y_ptr.dtype.element_ty)
    for b in tl.range(pid, nblk, gstride):
        idx = b * BLOCK + offs
        tl.store(y_ptr + idx, z, mask=idx < total)


@libentry()
@triton.jit
def _conv2d_prep_pad_kernel(x_ptr, y_ptr, NC, HW, HPWP, META: tl.constexpr):
    PH: tl.constexpr = META & 15
    PW: tl.constexpr = (META >> 4) & 15
    BH: tl.constexpr = (META >> 8) & 255
    BW: tl.constexpr = (META >> 16) & 4095
    EXACT: tl.constexpr = (META >> 28) & 1
    N = NC >> 16
    C = NC & 65535
    H = HW >> 16
    W = HW & 65535
    HP = HPWP >> 16
    WP = HPWP & 65535
    pid = tl.program_id(0)
    gstride = tl.num_programs(0)
    h_blocks = (H + BH - 1) // BH
    total = N * C * h_blocks
    bh = tl.arange(0, BH)
    bw = tl.arange(0, BW)
    for t in tl.range(pid, total, gstride):
        hb = t % h_blocks
        pl = t // h_blocks
        h = hb * BH + bh
        src = x_ptr + (pl * H + h)[:, None] * W + bw[None, :]
        dst = y_ptr + ((pl * HP + h + PH) * WP + PW)[:, None] + bw[None, :]
        if EXACT:
            v = tl.load(src)
            tl.store(dst, v)
        else:
            m = (h < H)[:, None] & (bw < W)[None, :]
            v = tl.load(src, mask=m, other=0.0)
            tl.store(dst, v, mask=m)


@libentry()
@triton.jit
def _conv2d_prep_transpose_kernel(
    x_ptr,
    y_ptr,
    w_ptr,
    wr_ptr,
    NC,
    HW,
    HP,
    META: tl.constexpr,
    BW: tl.constexpr,
    WP: tl.constexpr,
    RP_A: tl.constexpr,
    RP_B: tl.constexpr,
    RP_C: tl.constexpr,
):
    PH: tl.constexpr = META & 15
    PW: tl.constexpr = (META >> 4) & 15
    BH: tl.constexpr = (META >> 8) & 255
    BN: tl.constexpr = (META >> 16) & 255
    EXACT: tl.constexpr = (META >> 24) & 1
    N = NC >> 16
    C = NC & 65535
    H = HW >> 16
    W = HW & 65535
    pid = tl.program_id(0)
    gstride = tl.num_programs(0)
    h_blocks = (H + BH - 1) // BH
    n_blocks = (N + BN - 1) // BN
    total = C * h_blocks * n_blocks
    bh = tl.arange(0, BH)
    bn = tl.arange(0, BN)
    bw = tl.arange(0, BW)
    for t in tl.range(pid, total, gstride):
        nb = t % n_blocks
        t2 = t // n_blocks
        hb = t2 % h_blocks
        c = t2 // h_blocks
        h = hb * BH + bh
        n = nb * BN + bn
        src = (
            x_ptr
            + ((n * C + c) * (H * W))[None, :, None]
            + (h * W)[:, None, None]
            + bw[None, None, :]
        )
        dst = (
            y_ptr
            + (((c * HP + h + PH)[:, None, None] * N + n[None, :, None]) * WP)
            + (PW + bw)[None, None, :]
        )
        if EXACT:
            v = tl.load(src)
            tl.store(dst, v)
        else:
            m = (
                (h < H)[:, None, None]
                & (n < N)[None, :, None]
                & (bw < W)[None, None, :]
            )
            v = tl.load(src, mask=m, other=0.0)
            tl.store(dst, v, mask=m)
    _conv2d_repack_loop(w_ptr, wr_ptr, RP_A, RP_B, RP_C, pid, gstride)


@libentry()
@triton.jit
def _conv2d_prep_split16_kernel(
    x_ptr,
    y_ptr,
    w_ptr,
    wr_ptr,
    NC,
    HW2,
    HP,
    META: tl.constexpr,
    WP: tl.constexpr,
    RP_A: tl.constexpr,
    RP_B: tl.constexpr,
    RP_C: tl.constexpr,
):
    PH: tl.constexpr = META & 15
    PW: tl.constexpr = (META >> 4) & 15
    BN: tl.constexpr = (META >> 8) & 255
    BWW: tl.constexpr = (META >> 16) & 255
    NO_FILL: tl.constexpr = (META >> 24) & 1
    N = NC >> 16
    C = NC & 65535
    H = HW2 >> 16
    W2 = HW2 & 65535
    pid = tl.program_id(0)
    gstride = tl.num_programs(0)
    n_blocks = (N + BN - 1) // BN
    total = C * H * n_blocks
    bn = tl.arange(0, BN)
    j0 = tl.arange(0, BWW)
    C_HP_N_WP = C * HP * N * WP
    dp_e: tl.constexpr = PW % 2
    sh_e: tl.constexpr = PW // 2
    dp_o: tl.constexpr = (1 + PW) % 2
    sh_o: tl.constexpr = (1 + PW) // 2
    je = j0 + sh_e
    jo = j0 + sh_o
    for t in tl.range(pid, total, gstride):
        nb = t % n_blocks
        t2 = t // n_blocks
        h = t2 % H
        c = t2 // H
        n = nb * BN + bn
        base_src = ((n * C + c) * H + h) * W2
        word = tl.load(
            x_ptr + base_src[:, None] + j0[None, :],
            mask=(n < N)[:, None] & (j0 < W2)[None, :],
            other=0,
        )
        lo_i = (word & 0xFFFF).to(tl.int16)
        hi_i = ((word >> 16) & 0xFFFF).to(tl.int16)
        ev = tl.cast(lo_i, y_ptr.dtype.element_ty, bitcast=True)
        od = tl.cast(hi_i, y_ptr.dtype.element_ty, bitcast=True)
        base_r = ((c * HP + h + PH) * N + n)[:, None] * WP
        tl.store(
            y_ptr + dp_e * C_HP_N_WP + base_r + je[None, :],
            ev,
            mask=(n < N)[:, None] & (je < WP)[None, :],
        )
        tl.store(
            y_ptr + dp_o * C_HP_N_WP + base_r + jo[None, :],
            od,
            mask=(n < N)[:, None] & (jo < WP)[None, :],
        )
    if NO_FILL:
        wpv = tl.arange(0, WP)
        npad = HP - H
        total_p = C * npad * n_blocks
        z2 = tl.zeros((BN, WP), dtype=y_ptr.dtype.element_ty)
        for t2 in tl.range(pid, total_p, gstride):
            nb2 = t2 % n_blocks
            t3 = t2 // n_blocks
            ri = t3 % npad
            c2 = t3 // npad
            row = ri + (ri >= PH) * H
            n2 = nb2 * BN + bn
            base2 = ((c2 * HP + row) * N + n2) * WP
            m2 = (n2 < N)[:, None] & (wpv >= 0)[None, :]
            tl.store(y_ptr + base2[:, None] + wpv[None, :], z2, mask=m2)
            tl.store(y_ptr + C_HP_N_WP + base2[:, None] + wpv[None, :], z2, mask=m2)
        if PW == 1:
            total_h = C * H * n_blocks
            z1 = tl.zeros((BN,), dtype=y_ptr.dtype.element_ty)
            for t3 in tl.range(pid, total_h, gstride):
                nb3 = t3 % n_blocks
                t4 = t3 // n_blocks
                h3 = t4 % H
                c3 = t4 // H
                n3 = nb3 * BN + bn
                base1 = ((c3 * HP + h3 + PH) * N + n3) * WP
                tl.store(y_ptr + base1, z1, mask=n3 < N)
    _conv2d_repack_loop(w_ptr, wr_ptr, RP_A, RP_B, RP_C, pid, gstride)


@libentry()
@triton.jit
def _conv2d_prep_split16_bh_kernel(
    x_ptr,
    y_ptr,
    w_ptr,
    wr_ptr,
    NC,
    HW2,
    HP,
    PH: tl.constexpr,
    PW: tl.constexpr,
    BN: tl.constexpr,
    BH: tl.constexpr,
    BWW: tl.constexpr,
    WP: tl.constexpr,
    NO_FILL: tl.constexpr,
    RP_A: tl.constexpr,
    RP_B: tl.constexpr,
    RP_C: tl.constexpr,
):
    N = NC >> 16
    C = NC & 65535
    H = HW2 >> 16
    W2 = HW2 & 65535
    pid = tl.program_id(0)
    gstride = tl.num_programs(0)
    n_blocks = (N + BN - 1) // BN
    h_blocks = (H + BH - 1) // BH
    total = C * h_blocks * n_blocks
    bn = tl.arange(0, BN)
    bh = tl.arange(0, BH)
    j0 = tl.arange(0, BWW)
    C_HP_N_WP = C * HP * N * WP
    dp_e: tl.constexpr = PW % 2
    sh_e: tl.constexpr = PW // 2
    dp_o: tl.constexpr = (1 + PW) % 2
    sh_o: tl.constexpr = (1 + PW) // 2
    je = j0 + sh_e
    jo = j0 + sh_o
    for t in tl.range(pid, total, gstride):
        nb = t % n_blocks
        t2 = t // n_blocks
        hb = t2 % h_blocks
        c = t2 // h_blocks
        h0 = hb * BH
        n = nb * BN + bn
        h = h0 + bh
        base_src = ((n[:, None] * C + c) * H + h[None, :]) * W2
        ml = (j0 < W2)[None, None, :] & (h < H)[None, :, None] & (n < N)[:, None, None]
        word = tl.load(
            x_ptr + base_src[:, :, None] + j0[None, None, :], mask=ml, other=0
        )
        lo_i = (word & 0xFFFF).to(tl.int16)
        hi_i = ((word >> 16) & 0xFFFF).to(tl.int16)
        ev = tl.cast(lo_i, y_ptr.dtype.element_ty, bitcast=True)
        od = tl.cast(hi_i, y_ptr.dtype.element_ty, bitcast=True)
        dst = ((c * HP + (h + PH))[None, :, None] * N + n[:, None, None]) * WP
        tl.store(y_ptr + dp_e * C_HP_N_WP + dst + je[None, None, :], ev)
        tl.store(y_ptr + dp_o * C_HP_N_WP + dst + jo[None, None, :], od)
    if NO_FILL:
        wpv = tl.arange(0, WP)
        npad = HP - H
        total_p = C * npad * n_blocks
        z2 = tl.zeros((BN, WP), dtype=y_ptr.dtype.element_ty)
        for t2 in tl.range(pid, total_p, gstride):
            nb2 = t2 % n_blocks
            t3 = t2 // n_blocks
            ri = t3 % npad
            c2 = t3 // npad
            row = ri + (ri >= PH) * H
            n2 = nb2 * BN + bn
            base2 = ((c2 * HP + row) * N + n2) * WP
            m2 = (n2 < N)[:, None] & (wpv >= 0)[None, :]
            tl.store(y_ptr + base2[:, None] + wpv[None, :], z2, mask=m2)
            tl.store(y_ptr + C_HP_N_WP + base2[:, None] + wpv[None, :], z2, mask=m2)
        if PW == 1:
            total_h = C * H * n_blocks
            z1 = tl.zeros((BN,), dtype=y_ptr.dtype.element_ty)
            for t3 in tl.range(pid, total_h, gstride):
                nb3 = t3 % n_blocks
                t4 = t3 // n_blocks
                h3 = t4 % H
                c3 = t4 // H
                n3 = nb3 * BN + bn
                base1 = ((c3 * HP + h3 + PH) * N + n3) * WP
                tl.store(y_ptr + base1, z1, mask=n3 < N)
    _conv2d_repack_loop(w_ptr, wr_ptr, RP_A, RP_B, RP_C, pid, gstride)


@libentry()
@triton.jit
def _conv2d_prep_split_kernel(
    x_ptr,
    y_ptr,
    w_ptr,
    wr_ptr,
    NC,
    HW,
    HP,
    META: tl.constexpr,
    WP: tl.constexpr,
    RP_A: tl.constexpr,
    RP_B: tl.constexpr,
    RP_C: tl.constexpr,
):
    PH: tl.constexpr = META & 15
    PW: tl.constexpr = (META >> 4) & 15
    BN: tl.constexpr = (META >> 8) & 255
    BW: tl.constexpr = (META >> 16) & 4095
    NO_FILL: tl.constexpr = (META >> 28) & 1
    N = NC >> 16
    C = NC & 65535
    H = HW >> 16
    W = HW & 65535
    pid = tl.program_id(0)
    gstride = tl.num_programs(0)
    n_blocks = (N + BN - 1) // BN
    total = C * H * n_blocks
    bn = tl.arange(0, BN)
    bw = tl.arange(0, BW)
    C_HP_N_WP = C * HP * N * WP
    cp = bw + PW
    dp = cp % 2
    d = cp // 2
    for t in tl.range(pid, total, gstride):
        nb = t % n_blocks
        t2 = t // n_blocks
        h = t2 % H
        c = t2 // H
        n = nb * BN + bn
        base_src = ((n * C + c) * H + h) * W
        v = tl.load(
            x_ptr + base_src[:, None] + bw[None, :],
            mask=(n < N)[:, None] & (bw < W)[None, :],
            other=0.0,
        )
        base_r = ((c * HP + h + PH) * N + n)[:, None] * WP
        mb = (n < N)[:, None] & (bw < W)[None, :] & (d < WP)[None, :]
        tl.store(y_ptr + base_r + d[None, :], v, mask=mb & (dp == 0)[None, :])
        tl.store(
            y_ptr + C_HP_N_WP + base_r + d[None, :], v, mask=mb & (dp == 1)[None, :]
        )
    if NO_FILL:
        wpv = tl.arange(0, WP)
        npad = HP - H
        total_p = C * npad * n_blocks
        z2 = tl.zeros((BN, WP), dtype=y_ptr.dtype.element_ty)
        for t2 in tl.range(pid, total_p, gstride):
            nb2 = t2 % n_blocks
            t3 = t2 // n_blocks
            ri = t3 % npad
            c2 = t3 // npad
            row = ri + (ri >= PH) * H
            n2 = nb2 * BN + bn
            base2 = ((c2 * HP + row) * N + n2) * WP
            m2 = (n2 < N)[:, None] & (wpv >= 0)[None, :]
            tl.store(y_ptr + base2[:, None] + wpv[None, :], z2, mask=m2)
            tl.store(y_ptr + C_HP_N_WP + base2[:, None] + wpv[None, :], z2, mask=m2)
        if PW == 1:
            total_h = C * H * n_blocks
            z1 = tl.zeros((BN,), dtype=y_ptr.dtype.element_ty)
            for t3 in tl.range(pid, total_h, gstride):
                nb3 = t3 % n_blocks
                t4 = t3 // n_blocks
                h3 = t4 % H
                c3 = t4 // H
                n3 = nb3 * BN + bn
                base1 = ((c3 * HP + h3 + PH) * N + n3) * WP
                tl.store(y_ptr + base1, z1, mask=n3 < N)
    _conv2d_repack_loop(w_ptr, wr_ptr, RP_A, RP_B, RP_C, pid, gstride)


@triton.jit
def _conv2d_repack_loop(
    w_ptr,
    wr_ptr,
    RP_A: tl.constexpr,
    RP_B: tl.constexpr,
    RP_C: tl.constexpr,
    pid,
    gstride,
):
    C_OUT_PG: tl.constexpr = RP_A >> 16
    C_IN_PG: tl.constexpr = RP_A & 65535
    KW: tl.constexpr = RP_B & 15
    KH: tl.constexpr = (RP_B >> 4) & 15
    KH_PAD: tl.constexpr = (RP_B >> 8) & 31
    KH_C: tl.constexpr = (RP_B >> 13) & 31
    BLOCK_KW: tl.constexpr = (RP_B >> 18) & 127
    BLOCK_CI: tl.constexpr = (RP_B >> 25) & 127
    GROUPS: tl.constexpr = RP_C & 15
    CO_PAD: tl.constexpr = (RP_C >> 4) & 4095
    CI_PAD: tl.constexpr = (RP_C >> 16) & 127
    REPACK: tl.constexpr = (RP_C >> 31) & 1
    if REPACK:
        nrows: tl.constexpr = GROUPS * CO_PAD
        ci = tl.arange(0, BLOCK_CI)
        kh = tl.arange(0, KH_C)
        kw = tl.arange(0, BLOCK_KW)
        for row in tl.range(pid, nrows, gstride):
            g = row // CO_PAD
            co = row % CO_PAD
            co_ok = co < C_OUT_PG
            co_safe = tl.minimum(co, C_OUT_PG - 1)
            src = (
                w_ptr
                + ((g * C_OUT_PG + co_safe) * C_IN_PG + ci[None, None, :]) * (KH * KW)
                + kh[None, :, None] * KW
                + kw[:, None, None]
            )
            m = (
                co_ok
                & (ci[None, None, :] < C_IN_PG)
                & (kh[None, :, None] < KH)
                & (kw[:, None, None] < KW)
            )
            v = tl.load(src, mask=m, other=0.0)
            dst = (
                wr_ptr
                + row * (KW * KH_PAD * CI_PAD)
                + kw[:, None, None] * (KH_PAD * CI_PAD)
                + kh[None, :, None] * CI_PAD
                + ci[None, None, :]
            )
            tl.store(
                dst,
                v,
                mask=(kw[:, None, None] < KW) & (kh[None, :, None] < KH_PAD),
            )


@libentry()
@triton.jit
def _conv2d_repack_weight_fast_kernel(
    w_ptr,
    wr_ptr,
    CO_PACK: tl.constexpr,
    KW: tl.constexpr,
    KH: tl.constexpr,
    CI_PAD: tl.constexpr,
    CO_PAD: tl.constexpr,
    KH_C: tl.constexpr,
    KH_PAD: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_KW: tl.constexpr,
):
    C_OUT_PG: tl.constexpr = CO_PACK >> 16
    C_IN_PG: tl.constexpr = CO_PACK & 65535
    row = tl.program_id(0)
    g = row // CO_PAD
    co = row % CO_PAD
    co_ok = co < C_OUT_PG
    co_safe = tl.minimum(co, C_OUT_PG - 1)
    ci = tl.arange(0, BLOCK_CI)
    kh = tl.arange(0, KH_C)
    kw = tl.arange(0, BLOCK_KW)
    src = (
        w_ptr
        + ((g * C_OUT_PG + co_safe) * C_IN_PG + ci[None, None, :]) * (KH * KW)
        + kh[None, :, None] * KW
        + kw[:, None, None]
    )
    m = (
        co_ok
        & (ci[None, None, :] < C_IN_PG)
        & (kh[None, :, None] < KH)
        & (kw[:, None, None] < KW)
    )
    v = tl.load(src, mask=m, other=0.0)
    dst = (
        wr_ptr
        + row * (KW * KH_PAD * CI_PAD)
        + kw[:, None, None] * (KH_PAD * CI_PAD)
        + kh[None, :, None] * CI_PAD
        + ci[None, None, :]
    )
    tl.store(dst, v, mask=(kw[:, None, None] < KW) & (kh[None, :, None] < KH_PAD))


@triton.jit
def _conv2d_load_chunk_wt(
    wr_ptr,
    row_base,
    kw,
    KHA: tl.constexpr,
    KH: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    ADD: tl.constexpr,
    W_CO_STRIDE: tl.constexpr,
):
    co_local = tl.arange(0, BLOCK_CO)
    w_k = tl.arange(0, KHA * BLOCK_CI)
    off = (
        wr_ptr
        + (row_base + co_local)[:, None] * W_CO_STRIDE
        + kw * (KH * BLOCK_CI)
        + ADD
        + w_k[None, :]
    )
    return tl.load(off)


@libentry()
@triton.jit
def _conv2d_chunk_gemm_kernel(
    x_ptr,
    wr_ptr,
    b_ptr,
    out_ptr,
    HW,
    HP,
    CN,
    META1: tl.constexpr,
    META2: tl.constexpr,
    FLAGS: tl.constexpr,
):
    OUT_H = HW >> 16
    OUT_W = HW & 65535
    C_OUT_PG = CN >> 24
    N_TOTAL = CN & 0xFFFFFF
    KH: tl.constexpr = META1 & 15
    KW: tl.constexpr = (META1 >> 4) & 15
    S_H: tl.constexpr = (META1 >> 8) & 15
    S_W: tl.constexpr = (META1 >> 12) & 15
    KHA: tl.constexpr = (META1 >> 16) & 15
    KHB: tl.constexpr = (META1 >> 20) & 15
    GROUP_C: tl.constexpr = (META1 >> 24) & 15
    COB_C: tl.constexpr = META2 & 15
    BLOCK_CO: tl.constexpr = (META2 >> 4) & 127
    BLOCK_CI: tl.constexpr = (META2 >> 11) & 127
    BWO: tl.constexpr = (META2 >> 18) & 255
    MFOLD: tl.constexpr = (META2 >> 26) & 63
    EVEN_WO: tl.constexpr = FLAGS & 1
    EVEN_CO: tl.constexpr = (FLAGS >> 1) & 1
    HAS_BIAS: tl.constexpr = (FLAGS >> 2) & 1
    PRELOAD: tl.constexpr = (FLAGS >> 3) & 1
    CO_PAD: tl.constexpr = COB_C * BLOCK_CO
    N_OUT: tl.constexpr = MFOLD * BWO
    W_CO_STRIDE: tl.constexpr = KW * KH * BLOCK_CI
    OUT_C = GROUP_C * C_OUT_PG
    WO_BLOCKS = (OUT_W + BWO - 1) // BWO
    N_BLOCKS = (N_TOTAL + MFOLD - 1) // MFOLD
    TOTAL_WORK = OUT_H * WO_BLOCKS * N_BLOCKS * GROUP_C * COB_C
    pid = tl.program_id(0)
    gstride = tl.num_programs(0)
    out_ws = 1
    out_hs = OUT_W
    out_cs = OUT_H * OUT_W
    out_ns = OUT_C * out_cs
    x_ns = BWO
    x_hs = N_TOTAL * x_ns
    x_cs = HP * x_hs
    if S_W == 2:
        x_ps = x_cs * (GROUP_C * BLOCK_CI)
    else:
        x_ps = 0
    co_local = tl.arange(0, BLOCK_CO)
    c_local = tl.arange(0, BLOCK_CI)
    kh_v = tl.arange(0, KHA)
    w_k = tl.arange(0, KHA * BLOCK_CI)
    if KHB > 0:
        kh_v2 = tl.arange(0, KHB)
        w_k2 = tl.arange(0, KHB * BLOCK_CI)
    j_idx = tl.arange(0, N_OUT)
    nf_j = j_idx // BWO
    wo_j = j_idx % BWO
    if PRELOAD:
        if KHA > 0:
            cwt0 = _conv2d_load_chunk_wt(
                wr_ptr, 0, 0, KHA, KH, BLOCK_CI, BLOCK_CO, 0, W_CO_STRIDE
            )
            if KW > 1:
                cwt1 = _conv2d_load_chunk_wt(
                    wr_ptr, 0, 1, KHA, KH, BLOCK_CI, BLOCK_CO, 0, W_CO_STRIDE
                )
            if KW > 2:
                cwt2 = _conv2d_load_chunk_wt(
                    wr_ptr, 0, 2, KHA, KH, BLOCK_CI, BLOCK_CO, 0, W_CO_STRIDE
                )
            if KW > 3:
                cwt3 = _conv2d_load_chunk_wt(
                    wr_ptr, 0, 3, KHA, KH, BLOCK_CI, BLOCK_CO, 0, W_CO_STRIDE
                )
            if KW > 4:
                cwt4 = _conv2d_load_chunk_wt(
                    wr_ptr, 0, 4, KHA, KH, BLOCK_CI, BLOCK_CO, 0, W_CO_STRIDE
                )
        if KHB > 0:
            kwa0 = _conv2d_load_chunk_wt(
                wr_ptr, 0, 0, KHB, KH, BLOCK_CI, BLOCK_CO, KHA * BLOCK_CI, W_CO_STRIDE
            )
            if KW > 1:
                kwa1 = _conv2d_load_chunk_wt(
                    wr_ptr,
                    0,
                    1,
                    KHB,
                    KH,
                    BLOCK_CI,
                    BLOCK_CO,
                    KHA * BLOCK_CI,
                    W_CO_STRIDE,
                )
            if KW > 2:
                kwa2 = _conv2d_load_chunk_wt(
                    wr_ptr,
                    0,
                    2,
                    KHB,
                    KH,
                    BLOCK_CI,
                    BLOCK_CO,
                    KHA * BLOCK_CI,
                    W_CO_STRIDE,
                )
            if KW > 3:
                kwa3 = _conv2d_load_chunk_wt(
                    wr_ptr,
                    0,
                    3,
                    KHB,
                    KH,
                    BLOCK_CI,
                    BLOCK_CO,
                    KHA * BLOCK_CI,
                    W_CO_STRIDE,
                )
            if KW > 4:
                kwa4 = _conv2d_load_chunk_wt(
                    wr_ptr,
                    0,
                    4,
                    KHB,
                    KH,
                    BLOCK_CI,
                    BLOCK_CO,
                    KHA * BLOCK_CI,
                    W_CO_STRIDE,
                )
    for wid in tl.range(pid, TOTAL_WORK, gstride):
        ho = wid % OUT_H
        t = wid // OUT_H
        wo_b = t % WO_BLOCKS
        t = t // WO_BLOCKS
        nb = t % N_BLOCKS
        t = t // N_BLOCKS
        if GROUP_C == 1 and COB_C == 1:
            g = 0
            co_b = 0
        elif GROUP_C == 1:
            g = 0
            co_b = t
        elif COB_C == 1:
            g = t
            co_b = 0
        else:
            g = t % GROUP_C
            co_b = t // GROUP_C
        n_base = nb * MFOLD
        wo0 = wo_b * BWO
        co = co_b * BLOCK_CO + co_local
        co_ok = co < C_OUT_PG
        if EVEN_CO:
            co_safe = co
        else:
            co_safe = tl.minimum(co, C_OUT_PG - 1)
        w_base = (
            wr_ptr
            + (g * CO_PAD + co_b * BLOCK_CO) * W_CO_STRIDE
            + co_local * W_CO_STRIDE
        )
        x_base = x_ptr + (g * BLOCK_CI) * x_cs + (ho * S_H) * x_hs
        acc = tl.zeros((BLOCK_CO, N_OUT), dtype=tl.float32)
        for kw in tl.static_range(KW):
            par = kw % S_W
            sh = kw // S_W
            xb = x_base + par * x_ps + sh
            if KHA > 0:
                off_n = n_base * x_ns + j_idx
                xa = (
                    xb
                    + (kh_v * x_hs)[:, None, None]
                    + (c_local * x_cs)[None, :, None]
                    + off_n[None, None, :]
                )
                xt = tl.load(xa)
                x2 = tl.reshape(xt, (KHA * BLOCK_CI, N_OUT))
                if PRELOAD:
                    if kw == 0:
                        wt = cwt0
                    elif kw == 1:
                        wt = cwt1
                    elif kw == 2:
                        wt = cwt2
                    elif kw == 3:
                        wt = cwt3
                    else:
                        wt = cwt4
                else:
                    wt = tl.load(w_base[:, None] + kw * (KH * BLOCK_CI) + w_k[None, :])
                acc = tl.dot(wt, x2, acc)
            if KHB > 0:
                off_n2 = n_base * x_ns + j_idx
                xa2 = (
                    xb
                    + ((KHA + kh_v2) * x_hs)[:, None, None]
                    + (c_local * x_cs)[None, :, None]
                    + off_n2[None, None, :]
                )
                xt2 = tl.load(xa2)
                x22 = tl.reshape(xt2, (KHB * BLOCK_CI, N_OUT))
                if PRELOAD:
                    if kw == 0:
                        wt2 = kwa0
                    elif kw == 1:
                        wt2 = kwa1
                    elif kw == 2:
                        wt2 = kwa2
                    elif kw == 3:
                        wt2 = kwa3
                    else:
                        wt2 = kwa4
                else:
                    w_off = kw * (KH * BLOCK_CI) + KHA * BLOCK_CI
                    wt2 = tl.load(w_base[:, None] + w_off + w_k2[None, :])
                acc = tl.dot(wt2, x22, acc)
        if HAS_BIAS:
            bv = tl.load(b_ptr + g * C_OUT_PG + co_safe).to(tl.float32)
            if not EVEN_CO:
                bv = tl.where(co_ok, bv, 0.0)
            acc = acc + bv[:, None]
        acc_cast = acc.to(out_ptr.dtype.element_ty)
        col_off = out_ns * (n_base + nf_j) + out_ws * (wo0 + wo_j)
        oa = (
            out_ptr
            + (out_cs * (g * C_OUT_PG + co))[:, None]
            + ho * out_hs
            + col_off[None, :]
        )
        if EVEN_WO:
            if EVEN_CO:
                tl.store(oa, acc_cast)
            else:
                tl.store(oa, acc_cast, mask=co_ok[:, None])
        else:
            wo_ok = (wo0 + wo_j) < OUT_W
            if EVEN_CO:
                tl.store(oa, acc_cast, mask=wo_ok[None, :])
            else:
                tl.store(oa, acc_cast, mask=co_ok[:, None] & wo_ok[None, :])


@triton.jit
def _conv2d_load_band_wt(
    wb_ptr,
    row_base,
    kw,
    M_TOTAL: tl.constexpr,
    K_TOTAL: tl.constexpr,
    K_ROWS: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    KW: tl.constexpr,
):
    m_idx = tl.arange(0, M_TOTAL)
    krow = tl.arange(0, K_ROWS)
    ci = tl.arange(0, BLOCK_CI)
    off = (
        wb_ptr
        + ((row_base + kw) * M_TOTAL + m_idx)[:, None, None] * K_TOTAL
        + (krow * BLOCK_CI)[None, :, None]
        + ci[None, None, :]
    )
    return tl.reshape(tl.load(off), (M_TOTAL, K_TOTAL))


@libentry()
@triton.jit
def _conv2d_band_gemm_kernel(
    x_ptr,
    wb_ptr,
    b_ptr,
    out_ptr,
    HW,
    HPWP,
    CN,
    META1: tl.constexpr,
    META2: tl.constexpr,
    FLAGS: tl.constexpr,
):
    OUT_H = HW >> 16
    OUT_W = HW & 65535
    HP = HPWP >> 16
    WP = HPWP & 65535
    C_OUT_PG = CN >> 24
    N_TOTAL = CN & 0xFFFFFF
    KW: tl.constexpr = (META1 >> 4) & 15
    R: tl.constexpr = (META1 >> 8) & 15
    K_ROWS: tl.constexpr = (META1 >> 12) & 15
    GROUP_C: tl.constexpr = (META1 >> 16) & 15
    COB_C: tl.constexpr = (META1 >> 20) & 15
    BLOCK_CO: tl.constexpr = META2 & 255
    BLOCK_CI: tl.constexpr = (META2 >> 8) & 255
    BWO: tl.constexpr = (META2 >> 16) & 255
    MFOLD: tl.constexpr = (META2 >> 24) & 255
    EVEN_WO: tl.constexpr = FLAGS & 1
    EVEN_CO: tl.constexpr = (FLAGS >> 1) & 1
    HAS_BIAS: tl.constexpr = (FLAGS >> 2) & 1
    FLAT_N: tl.constexpr = (FLAGS >> 3) & 1
    TAIL_N: tl.constexpr = (FLAGS >> 4) & 1
    PRELOAD: tl.constexpr = (FLAGS >> 5) & 1
    TAIL_H: tl.constexpr = (FLAGS >> 6) & 1
    N_OUT: tl.constexpr = MFOLD * BWO
    K_TOTAL: tl.constexpr = K_ROWS * BLOCK_CI
    M_TOTAL: tl.constexpr = R * BLOCK_CO
    OH_BLOCKS = (OUT_H + R - 1) // R
    WO_BLOCKS = (OUT_W + BWO - 1) // BWO
    N_BLOCKS = (N_TOTAL + MFOLD - 1) // MFOLD
    TOTAL_WORK = OH_BLOCKS * WO_BLOCKS * N_BLOCKS * GROUP_C * COB_C
    OUT_C = GROUP_C * C_OUT_PG
    out_ws = 1
    out_hs = OUT_W
    out_cs = OUT_H * OUT_W
    out_ns = OUT_C * out_cs
    if FLAT_N:
        x_ns = BWO
        x_hs = N_TOTAL * BWO
        x_cs = HP * x_hs
    else:
        x_hs = WP
        x_cs = HP * WP
        x_ns = (GROUP_C * BLOCK_CI) * x_cs
    pid = tl.program_id(0)
    gstride = tl.num_programs(0)
    krow = tl.arange(0, K_ROWS)
    ci = tl.arange(0, BLOCK_CI)
    m_idx = tl.arange(0, M_TOTAL)
    j_idx = tl.arange(0, N_OUT)
    rr = m_idx // BLOCK_CO
    co_m = m_idx % BLOCK_CO
    nf_j = j_idx // BWO
    wo_j = j_idx % BWO
    nf_off = tl.arange(0, MFOLD)
    m_off = tl.arange(0, BWO)
    if PRELOAD:
        wt0 = _conv2d_load_band_wt(
            wb_ptr, 0, 0, M_TOTAL, K_TOTAL, K_ROWS, BLOCK_CI, BLOCK_CO, KW
        )
        if KW > 1:
            wt1 = _conv2d_load_band_wt(
                wb_ptr, 0, 1, M_TOTAL, K_TOTAL, K_ROWS, BLOCK_CI, BLOCK_CO, KW
            )
        if KW > 2:
            wt2 = _conv2d_load_band_wt(
                wb_ptr, 0, 2, M_TOTAL, K_TOTAL, K_ROWS, BLOCK_CI, BLOCK_CO, KW
            )
        if KW > 3:
            wt3 = _conv2d_load_band_wt(
                wb_ptr, 0, 3, M_TOTAL, K_TOTAL, K_ROWS, BLOCK_CI, BLOCK_CO, KW
            )
        if KW > 4:
            wt4 = _conv2d_load_band_wt(
                wb_ptr, 0, 4, M_TOTAL, K_TOTAL, K_ROWS, BLOCK_CI, BLOCK_CO, KW
            )
    for wid in tl.range(pid, TOTAL_WORK, gstride):
        ho_b = wid % OH_BLOCKS
        t = wid // OH_BLOCKS
        wo_b = t % WO_BLOCKS
        t = t // WO_BLOCKS
        nb = t % N_BLOCKS
        t = t // N_BLOCKS
        if GROUP_C == 1 and COB_C == 1:
            g = 0
        elif GROUP_C == 1:
            g = 0
        elif COB_C == 1:
            g = t
        else:
            g = t % GROUP_C
        ho_base = ho_b * R
        wo0 = wo_b * BWO
        n_base = nb * MFOLD
        x_base = x_ptr + (g * BLOCK_CI) * x_cs + ho_base * x_hs
        row_k = krow * x_hs
        ci_k = ci * x_cs
        acc = tl.zeros((M_TOTAL, N_OUT), dtype=tl.float32)
        for kw in tl.static_range(KW):
            xb = x_base + kw
            if FLAT_N:
                off_n = n_base * x_ns + j_idx
                xa = (
                    xb
                    + row_k[:, None, None]
                    + ci_k[None, :, None]
                    + off_n[None, None, :]
                )
                xt = tl.load(xa)
                x2 = tl.reshape(xt, (K_TOTAL, N_OUT))
            else:
                xa = (
                    xb
                    + row_k[:, None, None, None]
                    + ci_k[None, :, None, None]
                    + ((n_base + nf_off) * x_ns)[None, None, :, None]
                    + (wo0 + m_off)[None, None, None, :]
                )
                xt = tl.load(xa)
                x2 = tl.reshape(xt, (K_TOTAL, N_OUT))
            if PRELOAD:
                if kw == 0:
                    wt = wt0
                elif kw == 1:
                    wt = wt1
                elif kw == 2:
                    wt = wt2
                elif kw == 3:
                    wt = wt3
                else:
                    wt = wt4
            else:
                wt = _conv2d_load_band_wt(
                    wb_ptr, g * KW, kw, M_TOTAL, K_TOTAL, K_ROWS, BLOCK_CI, BLOCK_CO, KW
                )
            acc = tl.dot(wt, x2, acc)
        if HAS_BIAS:
            co_s = tl.minimum(co_m, C_OUT_PG - 1)
            bv = tl.load(b_ptr + g * C_OUT_PG + co_s)
            if not EVEN_CO:
                bv = tl.where(co_m < C_OUT_PG, bv, 0.0)
            acc = acc + bv.to(tl.float32)[:, None]
        acc_cast = acc.to(out_ptr.dtype.element_ty)
        row_off = out_cs * (g * C_OUT_PG + co_m) + out_hs * (ho_base + rr)
        col_off = out_ns * (n_base + nf_j) + out_ws * (wo0 + wo_j)
        oa = out_ptr + row_off[:, None] + col_off[None, :]
        if EVEN_WO and EVEN_CO and not TAIL_N and not TAIL_H:
            tl.store(oa, acc_cast)
        else:
            cm = (co_m < C_OUT_PG)[:, None] if not EVEN_CO else (co_m >= 0)[:, None]
            if TAIL_H:
                cm = cm & ((ho_base + rr) < OUT_H)[:, None]
            wm = (
                ((wo0 + wo_j) < OUT_W)[None, :] if not EVEN_WO else (wo_j >= 0)[None, :]
            )
            nm = (
                ((n_base + nf_j) < N_TOTAL)[None, :] if TAIL_N else (wo_j >= 0)[None, :]
            )
            tl.store(oa, acc_cast, mask=cm & wm & nm)


@triton.jit
def _conv2d_band_store_one(
    out_ptr,
    b_ptr,
    acc,
    ho_base,
    wo0,
    ho_min,
    wo_min,
    n_cur,
    g,
    OUT_H,
    OUT_W,
    C_OUT_PG,
    OUT_C,
    R: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BWO: tl.constexpr,
    EVEN_WO: tl.constexpr,
    EVEN_CO: tl.constexpr,
    TAIL_H: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SHIFT: tl.constexpr,
):
    out_hs = OUT_W
    out_cs = OUT_H * OUT_W
    out_ns = OUT_C * out_cs
    m_idx = tl.arange(0, R * BLOCK_CO)
    rr = m_idx // BLOCK_CO
    co_m = m_idx % BLOCK_CO
    m_off = tl.arange(0, BWO)
    if HAS_BIAS:
        co_s = tl.minimum(co_m, C_OUT_PG - 1)
        bv = tl.load(b_ptr + g * C_OUT_PG + co_s)
        if not EVEN_CO:
            bv = tl.where(co_m < C_OUT_PG, bv, 0.0)
        acc = acc + bv.to(tl.float32)[:, None]
    acc_cast = acc.to(out_ptr.dtype.element_ty)
    row_off = out_cs * (g * C_OUT_PG + co_m) + out_hs * (ho_base + rr)
    col_off = out_ns * n_cur + wo0 + m_off
    oa = out_ptr + row_off[:, None] + col_off[None, :]
    if EVEN_WO and EVEN_CO and not TAIL_H and not SHIFT:
        tl.store(oa, acc_cast)
    else:
        cm = (co_m < C_OUT_PG)[:, None] if not EVEN_CO else (co_m >= 0)[:, None]
        if TAIL_H:
            cm = cm & ((ho_base + rr) < OUT_H)[:, None]
        if SHIFT:
            cm = cm & ((ho_base + rr) >= ho_min)[:, None]
        wm = ((wo0 + m_off) < OUT_W)[None, :] if not EVEN_WO else (m_off >= 0)[None, :]
        if SHIFT:
            wm = wm & ((wo0 + m_off) >= wo_min)[None, :]
        tl.store(oa, acc_cast, mask=cm & wm)


@libentry()
@triton.jit
def _conv2d_band_gemm_multi_kernel(
    x_ptr,
    wb_ptr,
    b_ptr,
    out_ptr,
    HW,
    HPWP,
    CN,
    META1: tl.constexpr,
    META2: tl.constexpr,
    FLAGS: tl.constexpr,
):
    OUT_H = HW >> 16
    OUT_W = HW & 65535
    HP = HPWP >> 16
    WP = HPWP & 65535
    C_OUT_PG = CN >> 24
    N_TOTAL = CN & 0xFFFFFF
    KW: tl.constexpr = (META1 >> 4) & 15
    R: tl.constexpr = (META1 >> 8) & 15
    K_ROWS: tl.constexpr = (META1 >> 12) & 15
    GROUP_C: tl.constexpr = (META1 >> 16) & 15
    COB_C: tl.constexpr = (META1 >> 20) & 15
    BLOCK_CO: tl.constexpr = META2 & 255
    BLOCK_CI: tl.constexpr = (META2 >> 8) & 255
    BWO: tl.constexpr = (META2 >> 16) & 255
    MFOLD: tl.constexpr = (META2 >> 24) & 255
    EVEN_WO: tl.constexpr = FLAGS & 1
    EVEN_CO: tl.constexpr = (FLAGS >> 1) & 1
    HAS_BIAS: tl.constexpr = (FLAGS >> 2) & 1
    TAIL_H: tl.constexpr = (FLAGS >> 6) & 1
    SHIFT: tl.constexpr = (FLAGS >> 7) & 1
    M_TOTAL: tl.constexpr = R * BLOCK_CO
    K_TOTAL: tl.constexpr = K_ROWS * BLOCK_CI
    OH_BLOCKS = (OUT_H + R - 1) // R
    WO_BLOCKS = (OUT_W + BWO - 1) // BWO
    N_BLOCKS = (N_TOTAL + MFOLD - 1) // MFOLD
    TOTAL_WORK = OH_BLOCKS * WO_BLOCKS * N_BLOCKS * GROUP_C * COB_C
    OUT_C = GROUP_C * C_OUT_PG
    x_hs = WP
    x_cs = HP * WP
    x_ns = (GROUP_C * BLOCK_CI) * x_cs
    pid = tl.program_id(0)
    gstride = tl.num_programs(0)
    krow = tl.arange(0, K_ROWS)
    ci = tl.arange(0, BLOCK_CI)
    m_off = tl.arange(0, BWO)
    for wid in tl.range(pid, TOTAL_WORK, gstride):
        ho_b = wid % OH_BLOCKS
        t = wid // OH_BLOCKS
        wo_b = t % WO_BLOCKS
        t = t // WO_BLOCKS
        nb = t % N_BLOCKS
        t = t // N_BLOCKS
        if GROUP_C == 1 and COB_C == 1:
            g = 0
        elif COB_C == 1:
            g = t
        else:
            g = t % GROUP_C
        ho_base = ho_b * R
        wo0 = wo_b * BWO
        n_base = nb * MFOLD
        if SHIFT:
            ho_rd = tl.minimum(ho_base, HP - K_ROWS)
            wo_rd = tl.minimum(wo0, WP - BWO - (KW - 1))
        else:
            ho_rd = ho_base
            wo_rd = wo0
        x_base = x_ptr + (g * BLOCK_CI) * x_cs + ho_rd * x_hs
        row_k = krow * x_hs
        ci_k = ci * x_cs
        acc0 = tl.zeros((M_TOTAL, BWO), dtype=tl.float32)
        if MFOLD > 1:
            acc1 = tl.zeros((M_TOTAL, BWO), dtype=tl.float32)
        if MFOLD > 2:
            acc2 = tl.zeros((M_TOTAL, BWO), dtype=tl.float32)
        if MFOLD > 3:
            acc3 = tl.zeros((M_TOTAL, BWO), dtype=tl.float32)
        for kw in tl.static_range(KW):
            xb = x_base + kw
            wt = _conv2d_load_band_wt(
                wb_ptr, g * KW, kw, M_TOTAL, K_TOTAL, K_ROWS, BLOCK_CI, BLOCK_CO, KW
            )
            xa0 = (
                xb
                + row_k[:, None, None]
                + ci_k[None, :, None]
                + n_base * x_ns
                + (wo_rd + m_off)[None, None, :]
            )
            x0 = tl.reshape(tl.load(xa0), (K_TOTAL, BWO))
            acc0 = tl.dot(wt, x0, acc0)
            if MFOLD > 1:
                xa1 = (
                    xb
                    + row_k[:, None, None]
                    + ci_k[None, :, None]
                    + (n_base + 1) * x_ns
                    + (wo_rd + m_off)[None, None, :]
                )
                x1 = tl.reshape(tl.load(xa1), (K_TOTAL, BWO))
                acc1 = tl.dot(wt, x1, acc1)
            if MFOLD > 2:
                xa2 = (
                    xb
                    + row_k[:, None, None]
                    + ci_k[None, :, None]
                    + (n_base + 2) * x_ns
                    + (wo_rd + m_off)[None, None, :]
                )
                x2 = tl.reshape(tl.load(xa2), (K_TOTAL, BWO))
                acc2 = tl.dot(wt, x2, acc2)
            if MFOLD > 3:
                xa3 = (
                    xb
                    + row_k[:, None, None]
                    + ci_k[None, :, None]
                    + (n_base + 3) * x_ns
                    + (wo_rd + m_off)[None, None, :]
                )
                x3 = tl.reshape(tl.load(xa3), (K_TOTAL, BWO))
                acc3 = tl.dot(wt, x3, acc3)
        _conv2d_band_store_one(
            out_ptr,
            b_ptr,
            acc0,
            ho_rd,
            wo_rd,
            ho_base,
            wo0,
            n_base,
            g,
            OUT_H,
            OUT_W,
            C_OUT_PG,
            OUT_C,
            R=R,
            BLOCK_CO=BLOCK_CO,
            BWO=BWO,
            EVEN_WO=EVEN_WO,
            EVEN_CO=EVEN_CO,
            TAIL_H=TAIL_H,
            HAS_BIAS=HAS_BIAS,
            SHIFT=SHIFT,
        )
        if MFOLD > 1:
            _conv2d_band_store_one(
                out_ptr,
                b_ptr,
                acc1,
                ho_rd,
                wo_rd,
                ho_base,
                wo0,
                n_base + 1,
                g,
                OUT_H,
                OUT_W,
                C_OUT_PG,
                OUT_C,
                R=R,
                BLOCK_CO=BLOCK_CO,
                BWO=BWO,
                EVEN_WO=EVEN_WO,
                EVEN_CO=EVEN_CO,
                TAIL_H=TAIL_H,
                HAS_BIAS=HAS_BIAS,
                SHIFT=SHIFT,
            )
        if MFOLD > 2:
            _conv2d_band_store_one(
                out_ptr,
                b_ptr,
                acc2,
                ho_rd,
                wo_rd,
                ho_base,
                wo0,
                n_base + 2,
                g,
                OUT_H,
                OUT_W,
                C_OUT_PG,
                OUT_C,
                R=R,
                BLOCK_CO=BLOCK_CO,
                BWO=BWO,
                EVEN_WO=EVEN_WO,
                EVEN_CO=EVEN_CO,
                TAIL_H=TAIL_H,
                HAS_BIAS=HAS_BIAS,
                SHIFT=SHIFT,
            )
        if MFOLD > 3:
            _conv2d_band_store_one(
                out_ptr,
                b_ptr,
                acc3,
                ho_rd,
                wo_rd,
                ho_base,
                wo0,
                n_base + 3,
                g,
                OUT_H,
                OUT_W,
                C_OUT_PG,
                OUT_C,
                R=R,
                BLOCK_CO=BLOCK_CO,
                BWO=BWO,
                EVEN_WO=EVEN_WO,
                EVEN_CO=EVEN_CO,
                TAIL_H=TAIL_H,
                HAS_BIAS=HAS_BIAS,
                SHIFT=SHIFT,
            )


@libentry()
@triton.jit
def _conv2d_band_expand_kernel(
    wr_ptr,
    wb_ptr,
    CO_PACK: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    R: tl.constexpr,
    K_ROWS: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    CO_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    kh = pid % KH
    kw = (pid // KH) % KW
    g = pid // (KH * KW)
    M_TOTAL: tl.constexpr = R * BLOCK_CO
    K_TOTAL: tl.constexpr = K_ROWS * BLOCK_CI
    W_CO_STRIDE: tl.constexpr = KW * KH * BLOCK_CI
    co = tl.arange(0, BLOCK_CO)
    ci = tl.arange(0, BLOCK_CI)
    src = (
        wr_ptr
        + (g * CO_PAD + co)[:, None] * W_CO_STRIDE
        + kw * (KH * BLOCK_CI)
        + kh * BLOCK_CI
        + ci[None, :]
    )
    v = tl.load(src)
    for r in tl.static_range(R):
        dst = (
            wb_ptr
            + ((g * KW + kw) * M_TOTAL + (r * BLOCK_CO + co))[:, None] * K_TOTAL
            + (r + kh) * BLOCK_CI
            + ci[None, :]
        )
        tl.store(dst, v)


def _conv2d_split_cover_ok(in_w, p_w, out_w, kw, s_w, bww_or_bw, wp, is_w16):
    if p_w > 1:
        return False
    shifts = {}
    for k in range(kw):
        par = k % s_w
        sh = k // s_w
        shifts.setdefault(par, []).append(sh)
    for par, sl in shifts.items():
        rmin = min(sl)
        rmax = out_w - 1 + max(sl)
        if is_w16:
            found = False
            for sp in (0, 1):
                dp = (sp + p_w) % 2
                sh = (sp + p_w) // 2
                if dp == par:
                    found = True
                    wmin = sh
                    wmax = min(wp - 1, bww_or_bw - 1 + sh)
                    if wmax < rmax:
                        return False
                    if wmin > rmin and not (
                        p_w == 1 and dp == 0 and rmin == 0 and wmin == 1
                    ):
                        return False
            if not found:
                return False
        else:
            cp_max = p_w + in_w - 1
            cp_min = p_w
            cp_hi = cp_max if cp_max % 2 == par else cp_max - 1
            cp_lo = cp_min if cp_min % 2 == par else cp_min + 1
            if cp_hi < cp_min:
                return False
            wmin = cp_lo // 2
            wmax = cp_hi // 2
            if wmax < rmax:
                return False
            if wmin > rmin and not (p_w == 1 and par == 0 and rmin == 0 and wmin == 1):
                return False
    return True


def _launch_conv2d_affine_gemm(
    input, weight, bias, stride, padding, dilation, groups, out_height, out_width
):
    from flag_gems.runtime.backend._enflame.gcu400.ops.convolution_overrideable import (
        _pad_input_channels,
    )

    x = input
    w = weight
    if x.dim() != 4 or w.dim() != 4:
        return None
    if dilation[0] != 1 or dilation[1] != 1:
        return None
    s_h, s_w = stride
    p_h, p_w = padding
    in_n, in_c, in_h, in_w = x.shape
    out_c, weight_c, weight_h, weight_w = w.shape
    if groups <= 0 or in_c % groups != 0 or out_c % groups != 0:
        return None
    c_in_pg = in_c // groups
    c_out_pg = out_c // groups
    if (
        x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not x.is_contiguous()
        or not w.is_contiguous()
        or not (0 < out_height < 65536)
        or not (0 < out_width < 65536)
        or s_h not in (1, 2)
        or s_w not in (1, 2)
        or p_h > 14
        or p_w > 14
        or c_in_pg <= 0
        or c_out_pg <= 0
        or in_n >= (1 << 24)
    ):
        return None
    out = torch.empty(
        (in_n, out_c, out_height, out_width), device=x.device, dtype=x.dtype
    )
    out_h = out_height
    out_w = out_width
    grid_cap = 48
    nw = 1
    ns = 2
    band_hint = None
    mfold_hint = None
    bwo_hint = None
    R_hint = None
    block_ci = min(64, max(16, _conv2d_np2(c_in_pg)))
    block_co = min(64, max(16, _conv2d_np2(c_out_pg)))
    if block_ci > 64 or block_co > 64 or c_in_pg > 64 or c_out_pg > 128:
        return None
    pad_c = (-c_in_pg) % block_ci
    if c_in_pg + pad_c < 16:
        pad_c += 16 - (c_in_pg + pad_c)
    ci_pad = c_in_pg + pad_c
    if ci_pad != block_ci:
        return None
    co_blocks = triton.cdiv(c_out_pg, block_co)
    if co_blocks > 15 or groups > 15:
        return None
    if out_h >= 65536 or out_w >= 65536 or in_n >= (1 << 24):
        return None
    dtype = x.dtype
    xx = _pad_input_channels(x, groups, c_in_pg, pad_c) if pad_c else x
    c_total = xx.shape[1]
    bkh = _conv2d_np2(weight_h)
    bkw = _conv2d_np2(weight_w)
    pad_kh = weight_h < bkh and bkh <= 15
    if pad_kh:
        kha = bkh
        khb = 0
    else:
        kha = bkh
        if kha > weight_h:
            kha //= 2
            khb = weight_h - kha
        else:
            khb = 0
    kh_dst = bkh if pad_kh else weight_h
    co_pad = co_blocks * block_co
    rp_a, rp_b, rp_c = _conv2d_rp_pack(
        groups,
        co_pad,
        ci_pad,
        weight_w,
        weight_h,
        kh_dst,
        bkh,
        bkw,
        block_ci,
        c_out_pg,
        c_in_pg,
        True,
    )
    wp_valid = in_w + 2 * p_w
    hp_base = in_h + 2 * p_h
    if bwo_hint is not None:
        bwo = bwo_hint
    else:
        bwo = min(128, max(16, _conv2d_np2(out_w)))
    if bwo < 16 or bwo > 128:
        return None
    flat_n = wp_valid <= bwo
    red_valid = (wp_valid + s_w - 1) // s_w
    if s_w == 2:
        if red_valid > bwo:
            return None
        use_transpose = True
    else:
        use_transpose = flat_n
    use_band = (
        (s_h == 1 and s_w == 1 and (not use_transpose or out_w >= 32))
        if band_hint is None
        else band_hint
    )
    if use_band and not (s_h == 1 and s_w == 1 and (not use_transpose or out_w >= 32)):
        return None
    if not use_band and not use_transpose:
        return None
    if band_hint is not None and use_band and s_h != 1:
        return None
    if use_band:
        flat_n = False
        if R_hint is not None:
            R = R_hint
        elif weight_h >= 4 and _conv2d_np2(weight_h + 3) <= 15:
            R = 4
        elif out_h % 2 == 0:
            R = 2
        else:
            R = 1
        if out_h % R != 0 and R != 4:
            R = 1
        k_rows = _conv2d_np2((R - 1) * s_h + weight_h)
        extra_rows = max(0, k_rows - weight_h - (R - 1) * s_h - (s_h - 1))
        oh_blocks = (out_h + R - 1) // R
        hp_alloc = max(hp_base + extra_rows, (oh_blocks - 1) * R + k_rows)
        if k_rows > 15 or R > 15 or weight_h > 15 or weight_w > 15:
            return None
        if mfold_hint is not None:
            mfold = mfold_hint
        else:
            if R >= 4:
                max_n_out = bwo * 2
            elif dtype == torch.float32:
                max_n_out = 128
            else:
                max_n_out = 256
            max_mfold = max(1, max_n_out // bwo)
            mfold = max_mfold
            while mfold > 1 and in_n % mfold != 0:
                mfold //= 2
            if in_n % mfold != 0:
                mfold = 1
        alloc_n = triton.cdiv(in_n, mfold) * mfold
        tail_n = alloc_n != in_n
        nb = alloc_n // mfold
        slack = 8 + ((alloc_n - in_n) * bwo if tail_n and flat_n else 0)
        wp_alloc = ((wp_valid + 15) // 16) * 16
        k_rows_check = _conv2d_np2((R - 1) * s_h + weight_h)
        max_row_read = (oh_blocks - 1) * R + k_rows_check - 1
        wo_blocks_check = (out_w + bwo - 1) // bwo
        max_col_read = (wo_blocks_check - 1) * bwo + (bwo - 1)
        direct_x = (
            pad_c == 0
            and p_h == 0
            and p_w == 0
            and not tail_n
            and hp_alloc == in_h
            and wp_alloc == in_w
            and max_row_read < in_h
            and max_col_read < in_w
        )
        use_multi = not flat_n and not tail_n and mfold > 1 and R >= 4
        shift_x = (
            use_multi
            and not direct_x
            and pad_c == 0
            and p_h == 0
            and p_w == 0
            and k_rows == R - 1 + weight_h
            and in_h >= k_rows
            and in_w >= bwo + weight_w - 1
        )
        if direct_x or shift_x:
            xs = xx
        else:
            xs, reused = _conv2d_band_scratch(
                x.device,
                dtype,
                (in_n, c_total, hp_alloc, wp_alloc),
                slack,
                (p_h, p_w, in_h, in_w),
            )
            fill_needed = (not reused) and not (
                p_h == 0 and p_w == 0 and hp_alloc == in_h and wp_alloc == in_w
            )
            if fill_needed:
                _conv2d_fill_kernel[(grid_cap,)](
                    xs, int(xs.numel()), BLOCK=32768, num_warps=1
                )
            bw = _conv2d_np2(in_w)
            if bw > 4095 or hp_alloc >= 65536 or wp_alloc >= 65536:
                return None
            bh = _conv2d_floor_pow2(min(in_h, max(1, 32768 // bw)))
            if bh > 255:
                bh = 128
            exact = 1 if (in_h % bh == 0 and in_w == bw) else 0
            meta = p_h | (p_w << 4) | (bh << 8) | (bw << 16) | (exact << 28)
            _conv2d_prep_pad_kernel[(grid_cap,)](
                xx,
                xs,
                (in_n << 16) | c_total,
                (in_h << 16) | in_w,
                (hp_alloc << 16) | wp_alloc,
                META=meta,
                num_warps=nw,
                num_stages=1,
            )
        if c_out_pg >= 65536 or c_in_pg >= 65536:
            return None
        co_pad_b = co_blocks * block_co
        if co_blocks != 1:
            return None
        wr_b = torch.empty(
            (groups * co_pad_b, weight_w, weight_h, ci_pad),
            device=x.device,
            dtype=dtype,
        )
        co_pack = (c_out_pg << 16) | c_in_pg
        bkw = _conv2d_np2(weight_w)
        bkh = _conv2d_np2(weight_h)
        if bkw > 64 or bkh > 64:
            return None
        _conv2d_repack_weight_fast_kernel[(groups * co_pad_b,)](
            w,
            wr_b,
            co_pack,
            KW=weight_w,
            KH=weight_h,
            CI_PAD=ci_pad,
            CO_PAD=co_pad_b,
            KH_C=bkh,
            KH_PAD=weight_h,
            BLOCK_CI=block_ci,
            BLOCK_KW=bkw,
            num_warps=1,
            num_stages=1,
        )
        wb = torch.empty(
            (groups, weight_w, R * block_co, k_rows * ci_pad),
            device=x.device,
            dtype=dtype,
        )
        _conv2d_fill_kernel[(grid_cap,)](wb, int(wb.numel()), BLOCK=32768, num_warps=1)
        _conv2d_band_expand_kernel[(groups * weight_w * weight_h,)](
            wr_b,
            wb,
            co_pack,
            KH=weight_h,
            KW=weight_w,
            R=R,
            K_ROWS=k_rows,
            BLOCK_CO=block_co,
            BLOCK_CI=ci_pad,
            CO_PAD=co_pad_b,
            num_warps=1,
            num_stages=1,
        )
        wo_blocks = triton.cdiv(out_w, bwo)
        total_work = oh_blocks * wo_blocks * nb * groups * co_blocks
        grid = (min(grid_cap, total_work),)
        has_bias = bias is not None and int(bias.numel()) > 0
        b_ptr = bias if has_bias else out
        even_wo = 1 if (out_w % bwo == 0) else 0
        even_co = 1 if (c_out_pg % block_co == 0) else 0
        preload = (
            groups == 1
            and co_blocks == 1
            and total_work > grid[0]
            and (even_wo == 1 or dtype == torch.float32 or mfold == 1)
            and weight_w * R * block_co * k_rows * ci_pad * w.element_size()
            <= 192 * 1024
        )
        flags = (
            even_wo
            | (even_co << 1)
            | ((1 if has_bias else 0) << 2)
            | ((1 if flat_n else 0) << 3)
            | ((1 if tail_n else 0) << 4)
            | ((1 if preload else 0) << 5)
            | ((1 if out_h % R != 0 else 0) << 6)
            | ((1 if shift_x else 0) << 7)
        )
        m1 = (
            weight_h
            | (weight_w << 4)
            | (R << 8)
            | (k_rows << 12)
            | (groups << 16)
            | (co_blocks << 20)
        )
        m2 = block_co | (block_ci << 8) | (bwo << 16) | (mfold << 24)
        if use_multi:
            _conv2d_band_gemm_multi_kernel[grid](
                xs,
                wb,
                b_ptr,
                out,
                (out_h << 16) | out_w,
                ((in_h << 16) | in_w) if shift_x else ((hp_alloc << 16) | wp_alloc),
                (c_out_pg << 24) | in_n,
                META1=m1,
                META2=m2,
                FLAGS=flags,
                num_warps=nw,
                num_stages=ns,
            )
        else:
            _conv2d_band_gemm_kernel[grid](
                xs,
                wb,
                b_ptr,
                out,
                (out_h << 16) | out_w,
                (hp_alloc << 16) | wp_alloc,
                (c_out_pg << 24) | in_n,
                META1=m1,
                META2=m2,
                FLAGS=flags,
                num_warps=nw,
                num_stages=ns,
            )
        return out
    if s_w == 2:
        hp_alloc = hp_base
        wp = bwo
        bn = max(2, _conv2d_floor_pow2(min(in_n, 64)))
        use_w16 = in_w % 2 == 0 and dtype in (torch.float16, torch.bfloat16)
        if use_w16:
            w2 = in_w // 2
            bww = _conv2d_np2(w2)
            no_fill = _conv2d_split_cover_ok(
                in_w, p_w, out_w, weight_w, s_w, bww, wp, True
            ) and (hp_alloc >= in_h + 2 * p_h or hp_alloc == in_h + 2 * p_h)
        else:
            bw = max(2, _conv2d_np2(in_w))
            no_fill = _conv2d_split_cover_ok(
                in_w, p_w, out_w, weight_w, s_w, bw, wp, False
            )
        if hp_alloc != in_h + 2 * p_h:
            no_fill = False
        bh_split = 0
        if use_w16 and w2 > 0 and bww > w2 and bww == wp and in_n % bn == 0:
            bh_split = 4
            while bh_split > 1 and bh_split * bn * bww > 32768:
                bh_split //= 2
            if bh_split > 1:
                bh_split = min(bh_split, _conv2d_floor_pow2(in_h))
            if bh_split > 1:
                hp_alloc = max(hp_alloc, p_h + triton.cdiv(in_h, bh_split) * bh_split)
            else:
                bh_split = 0
        hp_alloc = max(hp_alloc, (out_h - 1) * s_h + kha + khb)
        if red_valid > bwo or hp_alloc >= 65536 or in_w >= 65536:
            return None
        xs = _conv2d_alloc_scratch(
            x.device,
            dtype,
            (2, c_total, hp_alloc, in_n, wp),
            slack=8,
            zero=(not no_fill),
        )
        wr = torch.empty(
            (groups * co_pad, weight_w, kh_dst, ci_pad), device=x.device, dtype=dtype
        )
        nfbit = 1 if no_fill else 0
        if use_w16:
            if bww > 255 or bn > 255 or s_w > 15:
                return None
            xx_w = xx.view(torch.int32)
            if bh_split > 1:
                _conv2d_prep_split16_bh_kernel[(grid_cap,)](
                    xx_w,
                    xs,
                    w,
                    wr,
                    (in_n << 16) | c_total,
                    (in_h << 16) | w2,
                    hp_alloc,
                    PH=p_h,
                    PW=p_w,
                    BN=bn,
                    BH=bh_split,
                    BWW=bww,
                    WP=wp,
                    NO_FILL=nfbit,
                    RP_A=rp_a,
                    RP_B=rp_b,
                    RP_C=rp_c,
                    num_warps=nw,
                    num_stages=1,
                )
            else:
                meta = p_h | (p_w << 4) | (bn << 8) | (bww << 16) | (nfbit << 24)
                _conv2d_prep_split16_kernel[(grid_cap,)](
                    xx_w,
                    xs,
                    w,
                    wr,
                    (in_n << 16) | c_total,
                    (in_h << 16) | w2,
                    hp_alloc,
                    META=meta,
                    WP=wp,
                    RP_A=rp_a,
                    RP_B=rp_b,
                    RP_C=rp_c,
                    num_warps=nw,
                    num_stages=1,
                )
        else:
            if bw > 4095 or bn > 255:
                return None
            meta = p_h | (p_w << 4) | (bn << 8) | (bw << 16) | (nfbit << 28)
            _conv2d_prep_split_kernel[(grid_cap,)](
                xx,
                xs,
                w,
                wr,
                (in_n << 16) | c_total,
                (in_h << 16) | in_w,
                hp_alloc,
                META=meta,
                WP=wp,
                RP_A=rp_a,
                RP_B=rp_b,
                RP_C=rp_c,
                num_warps=nw,
                num_stages=1,
            )
    else:
        if not use_transpose:
            return None
        hp_alloc = hp_base
        wp = bwo
        hp_alloc = max(hp_alloc, (out_h - 1) * s_h + kha + khb)
        if hp_alloc >= 65536 or in_w >= 65536:
            return None
        need_fill = not (p_h == 0 and p_w == 0 and hp_alloc == in_h)
        xs = _conv2d_alloc_scratch(
            x.device,
            dtype,
            (c_total, hp_alloc, in_n, wp),
            slack=8,
            zero=need_fill,
        )
        wr = torch.empty(
            (groups * co_pad, weight_w, kh_dst, ci_pad), device=x.device, dtype=dtype
        )
        bw = _conv2d_np2(in_w)
        if bw > 255:
            return None
        bn = max(2, _conv2d_floor_pow2(min(in_n, 64)))
        tile_budget = 32768 if dtype == torch.float32 else 65536
        bh = min(128, _conv2d_np2(in_h))
        while bh > 1 and bh * bn * bw > tile_budget:
            bh //= 2
        if bh > 255 or bn > 255:
            return None
        exact = 1 if (in_h % bh == 0 and in_w == bw and in_n % bn == 0) else 0
        meta = p_h | (p_w << 4) | (bh << 8) | (bn << 16) | (exact << 24)
        _conv2d_prep_transpose_kernel[(grid_cap,)](
            xx,
            xs,
            w,
            wr,
            (in_n << 16) | c_total,
            (in_h << 16) | in_w,
            hp_alloc,
            META=meta,
            BW=bw,
            WP=wp,
            RP_A=rp_a,
            RP_B=rp_b,
            RP_C=rp_c,
            num_warps=nw,
            num_stages=1,
        )
    if weight_h > 15 or weight_w > 15 or block_ci > 64 or block_co > 64:
        return None
    if bkw > 64 or bkh > 64:
        return None
    if mfold_hint is not None:
        mfold = mfold_hint
    else:
        max_mfold = max(1, 256 // bwo)
        mfold = max_mfold
        while mfold > 1 and in_n % mfold != 0:
            mfold //= 2
        if in_n % mfold != 0:
            mfold = 1
        wo_est = triton.cdiv(out_w, bwo)
        base_work = out_h * wo_est * (in_n // mfold) * groups * co_blocks
        mf2 = mfold * 2
        if base_work <= 128 and mf2 <= in_n and in_n % mf2 == 0:
            if out_h * wo_est * (in_n // mf2) * groups * co_blocks >= grid_cap:
                mfold = mf2
        while mfold > 1 and in_n % (mfold // 2) == 0:
            work_now = out_h * wo_est * (in_n // mfold) * groups * co_blocks
            if work_now > 16:
                break
            mfold //= 2
    nb = in_n // mfold
    wo_blocks = triton.cdiv(out_w, bwo)
    total_work = out_h * wo_blocks * nb * groups * co_blocks
    grid = (min(grid_cap, total_work),)
    has_bias = bias is not None and int(bias.numel()) > 0
    b_ptr = bias if has_bias else out
    preload = (
        groups == 1
        and co_blocks == 1
        and total_work > grid[0]
        and weight_w * (kha + khb) * block_co * ci_pad * w.element_size() < 160 * 1024
    )
    even_wo = 1 if (out_w % bwo == 0) else 0
    even_co = 1 if (c_out_pg % block_co == 0) else 0
    flags = (
        even_wo
        | (even_co << 1)
        | ((1 if has_bias else 0) << 2)
        | ((1 if preload else 0) << 3)
    )
    m1 = (
        kh_dst
        | (weight_w << 4)
        | (s_h << 8)
        | (s_w << 12)
        | (kha << 16)
        | (khb << 20)
        | (groups << 24)
    )
    m2 = co_blocks | (block_co << 4) | (block_ci << 11) | (bwo << 18) | (mfold << 26)
    _conv2d_chunk_gemm_kernel[grid](
        xs,
        wr,
        b_ptr,
        out,
        (out_h << 16) | out_w,
        hp_alloc,
        (c_out_pg << 24) | in_n,
        META1=m1,
        META2=m2,
        FLAGS=flags,
        num_warps=nw,
        num_stages=ns,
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

        output = _launch_conv2d_affine_gemm(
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
        if output is None and _use_row_block_conv_forward(
            in_n,
            int(input.shape[1]) // groups,
            out_c // groups,
            out_height,
            out_width,
            stride_width,
            dilation_width,
            input_width,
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
        elif output is None:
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
            out = Conv2d.apply(input, weight, bias, stride, padding, dilation, groups)
            if oh == ih and ow == iw:
                return out
            return out[..., (oh - ih) :, (ow - iw) :]
        elif padding == "valid":
            return Conv2d.apply(input, weight, bias, stride, 0, dilation, groups)
        else:
            raise ValueError(
                f"Unsupported padding string: {padding}, only'valild'/'same' are allowed."
            )
    else:
        return Conv2d.apply(input, weight, bias, stride, padding, dilation, groups)
