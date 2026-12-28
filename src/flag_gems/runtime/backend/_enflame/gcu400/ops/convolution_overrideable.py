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

import torch
import triton
import triton.language as tl

from flag_gems.ops.conv2d import conv2d_output_size
from flag_gems.utils import libentry

from .constant_pad_nd import constant_pad_nd
from .conv3d import conv3d
from .conv_transpose1d import conv_transpose1d
from .conv_transpose2d import conv_transpose2d
from .conv_transpose3d import conv_transpose3d

logger = logging.getLogger(__name__)

# tl.dot requires every operand dimension >= 16.
_MIN_DOT_DIM = 16

# ---------------------------------------------------------------------------
# GCU400 forward kernel: row-block transposed implicit GEMM over a repacked
# weight.
#
# The historical flat-(n, ho, wo) im2col kernel ran at ~0.1 TFLOPS on GCU400
# because its 2D input tiles decompose the flat position index with div/mod;
# a div/mod (or any non mul/add op) inside a load's offset expression drops
# the tile off the vectorized affine load path and every element becomes a
# scalar DSM gather (~1.7-2.4 ns/element/SP).  The kernel below keeps every
# address vector a plain arange expression:
#
#   * one program = ROWS_PER_CTA output image rows (n, ho) x BLOCK_WO output
#     columns x BLOCK_CO output channels (grid: row-blocks x wo-blocks x
#     group*co-blocks);
#   * X_t[BLOCK_CI, BLOCK_WO] is loaded per (h, w) tap and per row: channels
#     on axis 0, the W-contiguous output-column axis LAST (stride
#     m_stride_sw, passed as a constexpr so stride-1 stays provable);
#   * the weight is repacked host-side to (KH*KW, out_c, CI_pad) by an own
#     Triton kernel, so the per-tap W_t[BLOCK_CO, BLOCK_CI] slab is a
#     contiguous 2D tile (channel stride 1) instead of the stride-KH*KW
#     gather of the OIHW layout; each tap's slab is loaded once and reused
#     by the ROWS_PER_CTA dots of the row block (weight traffic /ROWS);
#   * accum_r[BLOCK_CO, BLOCK_WO] += tl.dot(W_t, X_t_r) per tap and row, fp32
#     accumulator, ieee dot (allow_tf32=False keeps the fp32 gate green);
#   * num_warps=1: a single warp keeps the MMA pipeline ownership intact
#     (w2/w4 split the operand tiles across warps and serialize the dot
#     issue path; measured -21% on the core shapes).
#
# The host zero-pads the per-group channel dim of the input only (to the
# BLOCK_CI multiple, via the FlagGems constant_pad_nd op); the weight repack
# kernel zero-fills its own channel pad lanes, so both operands stay dense
# on the K axis.  Spatial bounds are handled by a host-side zero pad with a
# fast 3D-tile window-copy kernel: a load mask with interior false lanes (or
# any non mul/add op in the offset expression) drops the tile to per-element
# predicated loads on this backend, and GCU touches the address of masked
# lanes, so in-kernel boundary masks would both degrade vectorization and
# read out of the allocation.
#
# Measured (bench kernel mode, do_bench median w1000/r100, GCU400/L600,
# fp16, vs the previous single-row OIHW-gather revision):
#   (16,32,24,24)x24k3:    0.262 -> 0.073 ms
#   (32,64,64,64)x32k3:    2.25  -> 0.43 ms
#   (32,64,128,128)x32k3:  4.61  -> 0.96 ms
#   (32,64,64,64)x32k5:    5.16  -> 0.98 ms
# ---------------------------------------------------------------------------

# Output rows folded into the dot N axis per program (see the kernel body).
_CONV_NUM_WARPS = 1
_CONV_NUM_STAGES = 2
# Target byte extent of the dot N axis per row block.  Anchored in bytes rather
# than elements so the fp32 path, whose operand tiles are twice as wide per
# element, folds half as many rows and stays inside the DSM budget.
_TARGET_DOT_BYTES = 2048


def _select_forward_config(out_width, out_c_per_group, weight_c):
    """Deterministic tile choice for the transposed im2col kernel."""
    if out_width >= 5:
        block_wo = min(256, max(4, triton.next_power_of_2(out_width)))
    else:
        block_wo = min(256, max(_MIN_DOT_DIM, triton.next_power_of_2(out_width)))
    block_co = min(64, max(_MIN_DOT_DIM, triton.next_power_of_2(out_c_per_group)))
    block_ci = min(64, max(_MIN_DOT_DIM, triton.next_power_of_2(weight_c)))
    return block_wo, block_ci, block_co


def _pick_rows(block_wo, block_ci, block_co, out_height, target_n):
    """Rows folded into the dot N axis; bounded by target_n for the DSM
    budget; tail rows are masked and the padded input covers them."""
    if block_co > 32:
        target_n = max(1, target_n // 2)
    max_rows = max(1, target_n // block_wo)
    rows = 1
    r = 1
    while r <= max_rows:
        blocks = (out_height + r - 1) // r
        if blocks * r * 8 <= out_height * 9:
            rows = r
        r *= 2
    return rows


@libentry()
@triton.jit
def _conv2d_forward_kernel(
    input_pointer,
    weight_pointer,  # repacked (KH*KW, out_c, CI_PAD), contiguous
    output_pointer,
    bias_pointer,
    out_c: tl.constexpr,
    out_height: tl.constexpr,
    out_width: tl.constexpr,
    in_h_pad: tl.constexpr,
    in_w_pad: tl.constexpr,
    weight_c: tl.constexpr,
    weight_height: tl.constexpr,
    weight_width: tl.constexpr,
    stride_height: tl.constexpr,
    stride_width: tl.constexpr,
    dilation_height: tl.constexpr,
    dilation_width: tl.constexpr,
    groups: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    WORD_SPLIT: tl.constexpr,
    PREFETCH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    CO_BLOCKS_PER_GROUP: tl.constexpr,
    X_SHIFT: tl.constexpr,
    SPLIT_N: tl.constexpr,
    PARITY_SPLIT: tl.constexpr,
    EVEN_ROWS: tl.constexpr,
    BAND: tl.constexpr = False,
    BAND_N: tl.constexpr = 1,
    BAND_KROWS: tl.constexpr = 1,
    MFOLD: tl.constexpr = 1,
    BAND_NHWC: tl.constexpr = False,
):
    out_per_group_c: tl.constexpr = out_c // groups
    out_pg_pad: tl.constexpr = ((out_per_group_c + BLOCK_CO - 1) // BLOCK_CO) * BLOCK_CO
    half_word: tl.constexpr = WORD_SPLIT or PARITY_SPLIT
    row_unit: tl.constexpr = in_w_pad // 2 if WORD_SPLIT else in_w_pad
    input_w_width: tl.constexpr = in_w_pad // (2 if half_word else 1)
    input_n_stride: tl.constexpr = groups * weight_c * in_h_pad * row_unit
    input_c_stride: tl.constexpr = in_h_pad * row_unit
    input_height_stride: tl.constexpr = row_unit
    input_width_stride: tl.constexpr = 1
    weight_t_stride: tl.constexpr = groups * out_pg_pad * weight_c
    weight_co_stride: tl.constexpr = weight_c
    output_width_stride: tl.constexpr = 1
    output_height_stride: tl.constexpr = out_width
    output_c_stride: tl.constexpr = out_height * out_width
    output_n_stride: tl.constexpr = out_c * out_height * out_width
    m_stride_sw: tl.constexpr = 1 if half_word else stride_width
    base_shift: tl.constexpr = 0 if PARITY_SPLIT else X_SHIFT
    EVEN_WO: tl.constexpr = (out_width % BLOCK_WO) == 0
    EVEN_CO: tl.constexpr = (out_per_group_c % BLOCK_CO) == 0

    if BAND_NHWC:
        M_TOTAL: tl.constexpr = ROWS * BLOCK_CO
        N_OUT_B: tl.constexpr = MFOLD * BLOCK_WO
        K_TOTAL_B: tl.constexpr = BAND_KROWS * BLOCK_CI
        OH_BLOCKS: tl.constexpr = (out_height + ROWS - 1) // ROWS
        WO_BLOCKS: tl.constexpr = (out_width + BLOCK_WO - 1) // BLOCK_WO
        N_BLOCKS: tl.constexpr = (BAND_N + MFOLD - 1) // MFOLD
        TOTAL_WORK: tl.constexpr = OH_BLOCKS * WO_BLOCKS * N_BLOCKS
        EVEN_WO_B: tl.constexpr = (out_width % BLOCK_WO) == 0
        EVEN_N_B: tl.constexpr = (BAND_N % MFOLD) == 0
        EVEN_R_B: tl.constexpr = (out_height % ROWS) == 0
        EVEN_C_B: tl.constexpr = (out_per_group_c % BLOCK_CO) == 0
        # Input is channels-last [N, in_h_pad, in_w_pad, groups*weight_c]; the
        # per-row contiguous segment spans the channel axis, so each kw shift
        # stays aligned and the tile loads without the strided NCHW gather.
        x_w: tl.constexpr = groups * weight_c
        x_h: tl.constexpr = in_w_pad * x_w
        x_n: tl.constexpr = in_h_pad * x_h

        pid_b = tl.program_id(0)
        gstride_b = tl.num_programs(0)
        krow_v = tl.arange(0, BAND_KROWS)
        ci_v = tl.arange(0, BLOCK_CI)
        nf_v = tl.arange(0, MFOLD)
        m_v = tl.arange(0, BLOCK_WO)
        m_idx = tl.arange(0, M_TOTAL)
        k_idx = tl.arange(0, K_TOTAL_B)
        rr = m_idx // BLOCK_CO
        co_m = m_idx % BLOCK_CO
        co_safe = tl.minimum(co_m, out_per_group_c - 1)
        nf_j = tl.arange(0, N_OUT_B) // BLOCK_WO
        wo_j = tl.arange(0, N_OUT_B) % BLOCK_WO
        if groups == 1:
            g_b = 0
        else:
            g_b = tl.program_id(1)
        nf_o = (nf_v * x_n)[:, None, None, None]
        wj_o = (m_v * x_w)[None, :, None, None]
        kr_o = (krow_v * x_h)[None, None, :, None]
        ci_o = ci_v[None, None, None, :]
        w_base_off = (g_b * M_TOTAL + m_idx)[:, None] * K_TOTAL_B + k_idx[None, :]
        w_stride_b = groups * M_TOTAL * K_TOTAL_B
        if weight_width <= 3:
            wt0 = tl.load(weight_pointer + w_base_off)
            if weight_width > 1:
                wt1 = tl.load(weight_pointer + w_stride_b + w_base_off)
            if weight_width > 2:
                wt2 = tl.load(weight_pointer + 2 * w_stride_b + w_base_off)

        for wid in tl.range(pid_b, TOTAL_WORK, gstride_b):
            ho_b = wid % OH_BLOCKS
            t_a = wid // OH_BLOCKS
            wo_b = t_a % WO_BLOCKS
            nb = t_a // WO_BLOCKS
            ho_base = ho_b * ROWS
            wo0 = wo_b * BLOCK_WO
            n_base = nb * MFOLD
            x_base = (
                input_pointer
                + n_base * x_n
                + ho_base * x_h
                + wo0 * x_w
                + g_b * weight_c
            )
            acc_b = tl.zeros((M_TOTAL, N_OUT_B), dtype=tl.float32)
            for kw in tl.static_range(weight_width):
                xt = tl.load(
                    x_base + kw * dilation_width * x_w + nf_o + wj_o + kr_o + ci_o
                )
                x2 = tl.reshape(xt, (N_OUT_B, K_TOTAL_B))
                if weight_width <= 3:
                    if kw == 0:
                        wt = wt0
                    elif kw == 1:
                        wt = wt1
                    else:
                        wt = wt2
                else:
                    wt = tl.load(weight_pointer + kw * w_stride_b + w_base_off)
                acc_b = tl.dot(wt, tl.trans(x2), acc_b, allow_tf32=False)
            if HAS_BIAS:
                bv = tl.load(bias_pointer + g_b * out_per_group_c + co_safe).to(
                    tl.float32
                )
                if not EVEN_C_B:
                    bv = tl.where(co_m < out_per_group_c, bv, 0.0)
                acc_b = acc_b + bv[:, None]
            acc_cast = acc_b.to(output_pointer.dtype.element_ty)
            out_off = (
                output_c_stride * (g_b * out_per_group_c + co_m)
                + output_height_stride * (ho_base + rr)
            )[:, None] + (output_n_stride * (n_base + nf_j) + (wo0 + wo_j))[None, :]
            oa = output_pointer + out_off
            if EVEN_WO_B and EVEN_C_B and EVEN_N_B and EVEN_R_B:
                tl.store(oa, acc_cast)
            else:
                cm = (
                    (co_m < out_per_group_c)[:, None]
                    if not EVEN_C_B
                    else (co_m >= 0)[:, None]
                )
                if not EVEN_R_B:
                    cm = cm & ((ho_base + rr) < out_height)[:, None]
                wm = (
                    ((wo0 + wo_j) < out_width)[None, :]
                    if not EVEN_WO_B
                    else (wo_j >= 0)[None, :]
                )
                nm = (
                    ((n_base + nf_j) < BAND_N)[None, :]
                    if not EVEN_N_B
                    else (wo_j >= 0)[None, :]
                )
                tl.store(oa, acc_cast, mask=cm & wm & nm)
    elif BAND:
        M_TOTAL: tl.constexpr = ROWS * BLOCK_CO
        N_OUT_B: tl.constexpr = MFOLD * BLOCK_WO
        K_TOTAL_B: tl.constexpr = BAND_KROWS * BLOCK_CI
        OH_BLOCKS: tl.constexpr = (out_height + ROWS - 1) // ROWS
        WO_BLOCKS: tl.constexpr = (out_width + BLOCK_WO - 1) // BLOCK_WO
        N_BLOCKS: tl.constexpr = (BAND_N + MFOLD - 1) // MFOLD
        TOTAL_WORK: tl.constexpr = OH_BLOCKS * WO_BLOCKS * N_BLOCKS
        EVEN_WO_B: tl.constexpr = (out_width % BLOCK_WO) == 0
        EVEN_N_B: tl.constexpr = (BAND_N % MFOLD) == 0
        EVEN_R_B: tl.constexpr = (out_height % ROWS) == 0
        EVEN_C_B: tl.constexpr = (out_per_group_c % BLOCK_CO) == 0

        pid_b = tl.program_id(0)
        gstride_b = tl.num_programs(0)
        krow_v = tl.arange(0, BAND_KROWS)
        ci_v = tl.arange(0, BLOCK_CI)
        nf_v = tl.arange(0, MFOLD)
        m_v = tl.arange(0, BLOCK_WO)
        m_idx = tl.arange(0, M_TOTAL)
        k_idx = tl.arange(0, K_TOTAL_B)
        rr = m_idx // BLOCK_CO
        co_m = m_idx % BLOCK_CO
        co_safe = tl.minimum(co_m, out_per_group_c - 1)
        nf_j = tl.arange(0, N_OUT_B) // BLOCK_WO
        wo_j = tl.arange(0, N_OUT_B) % BLOCK_WO
        if groups == 1:
            g_b = 0
        else:
            g_b = tl.program_id(1)
        # x tile [BAND_KROWS, BLOCK_CI, MFOLD, BLOCK_WO] keeps every offset affine
        row_k = (krow_v * input_height_stride)[:, None, None, None]
        ci_k = (ci_v * input_c_stride)[None, :, None, None]
        m_v4 = m_v[None, None, None, :]
        w_base_off = (g_b * M_TOTAL + m_idx)[:, None] * K_TOTAL_B + k_idx[None, :]
        w_stride_b = groups * M_TOTAL * K_TOTAL_B
        if weight_width <= 3:
            wt0 = tl.load(weight_pointer + w_base_off)
            if weight_width > 1:
                wt1 = tl.load(weight_pointer + w_stride_b + w_base_off)
            if weight_width > 2:
                wt2 = tl.load(weight_pointer + 2 * w_stride_b + w_base_off)

        for wid in tl.range(pid_b, TOTAL_WORK, gstride_b):
            ho_b = wid % OH_BLOCKS
            t_a = wid // OH_BLOCKS
            wo_b = t_a % WO_BLOCKS
            nb = t_a // WO_BLOCKS
            ho_base = ho_b * ROWS
            wo0 = wo_b * BLOCK_WO
            n_base = nb * MFOLD
            x_base = (
                input_pointer
                + g_b * weight_c * input_c_stride
                + ho_base * input_height_stride
                + wo0
            )
            n_off = ((n_base + nf_v) * input_n_stride)[None, None, :, None]
            acc_b = tl.zeros((M_TOTAL, N_OUT_B), dtype=tl.float32)
            for kw in tl.static_range(weight_width):
                xa = x_base + kw * dilation_width + row_k + ci_k + n_off + m_v4
                xt = tl.load(xa)
                x2 = tl.reshape(xt, (K_TOTAL_B, N_OUT_B))
                if weight_width <= 3:
                    if kw == 0:
                        wt = wt0
                    elif kw == 1:
                        wt = wt1
                    else:
                        wt = wt2
                else:
                    w_off = ((kw * groups + g_b) * M_TOTAL + m_idx)[
                        :, None
                    ] * K_TOTAL_B + k_idx[None, :]
                    wt = tl.load(weight_pointer + w_off)
                acc_b = tl.dot(wt, x2, acc_b, allow_tf32=False)
            if HAS_BIAS:
                bv = tl.load(bias_pointer + g_b * out_per_group_c + co_safe).to(
                    tl.float32
                )
                if not EVEN_C_B:
                    bv = tl.where(co_m < out_per_group_c, bv, 0.0)
                acc_b = acc_b + bv[:, None]
            acc_cast = acc_b.to(output_pointer.dtype.element_ty)
            out_off = (
                output_c_stride * (g_b * out_per_group_c + co_m)
                + output_height_stride * (ho_base + rr)
            )[:, None] + (output_n_stride * (n_base + nf_j) + (wo0 + wo_j))[None, :]
            oa = output_pointer + out_off
            if EVEN_WO_B and EVEN_C_B and EVEN_N_B and EVEN_R_B:
                tl.store(oa, acc_cast)
            else:
                cm = (
                    (co_m < out_per_group_c)[:, None]
                    if not EVEN_C_B
                    else (co_m >= 0)[:, None]
                )
                if not EVEN_R_B:
                    cm = cm & ((ho_base + rr) < out_height)[:, None]
                wm = (
                    ((wo0 + wo_j) < out_width)[None, :]
                    if not EVEN_WO_B
                    else (wo_j >= 0)[None, :]
                )
                nm = (
                    ((n_base + nf_j) < BAND_N)[None, :]
                    if not EVEN_N_B
                    else (wo_j >= 0)[None, :]
                )
                tl.store(oa, acc_cast, mask=cm & wm & nm)
    else:
        pid_row = tl.program_id(0)
        pid_wo = tl.program_id(1)
        pid_co = tl.program_id(2)

        wo0 = pid_wo * BLOCK_WO
        m_off = tl.arange(0, BLOCK_WO)
        wo_ok = (wo0 + m_off) < out_width

        pid_group = pid_co // CO_BLOCKS_PER_GROUP
        pid_cob = pid_co % CO_BLOCKS_PER_GROUP
        co = pid_cob * BLOCK_CO + tl.arange(0, BLOCK_CO)
        co_ok = co < out_per_group_c

        # Row-block tiling: ROWS consecutive output rows of the same image are folded
        # into the dot N axis (host guarantees out_height % ROWS == 0), so one tap
        # issues one wide dot instead of ROWS narrow dots.
        row_blocks = (out_height + ROWS - 1) // ROWS
        n = pid_row // row_blocks
        ho0 = (pid_row - n * row_blocks) * ROWS
        r_off = tl.arange(0, ROWS)
        row_ok = (ho0 + r_off) < out_height
        x_row_stride = input_height_stride * stride_height

        x_base = (
            input_pointer
            + input_n_stride * n
            + input_c_stride * pid_group * weight_c
            + x_row_stride * ho0
            + m_stride_sw * wo0
            - base_shift
        )
        w_base = weight_pointer + (weight_t_stride // groups) * pid_group

        CI_COUNT: tl.constexpr = (weight_c + BLOCK_CI - 1) // BLOCK_CI
        c_vec0 = tl.arange(0, BLOCK_CI)
        N_OUT: tl.constexpr = ROWS * BLOCK_WO
        if SPLIT_N == 2:
            TAPS_S: tl.constexpr = weight_height * weight_width
            HALF_ROWS: tl.constexpr = ROWS // 2
            N_HALF: tl.constexpr = HALF_ROWS * BLOCK_WO
            r_half = tl.arange(0, HALF_ROWS)
            sp_row_ok_lo = (ho0 + r_half) < out_height
            sp_row_ok_hi = (ho0 + r_half + HALF_ROWS) < out_height
            sp_off_r_lo = (x_row_stride * r_half)[None, :, None]
            sp_off_r_hi = (x_row_stride * (r_half + HALF_ROWS))[None, :, None]
            sp_off_m = (m_stride_sw * m_off)[None, None, :]
            sp_off_c0 = (input_c_stride * c_vec0)[:, None, None]
            sp_w_c0 = c_vec0[None, :]
            sp_acc_lo = tl.zeros((BLOCK_CO, N_HALF), dtype=tl.float32)
            sp_acc_hi = tl.zeros((BLOCK_CO, N_HALF), dtype=tl.float32)
            sp_xv_lo = tl.load((x_base + sp_off_c0) + sp_off_r_lo + sp_off_m)
            sp_wv = tl.load((w_base + weight_co_stride * co)[:, None] + sp_w_c0)
            sp_x_cur = tl.reshape(sp_xv_lo, (BLOCK_CI, N_HALF))
            sp_w_cur = sp_wv
            for t in tl.static_range(0, TAPS_S - 1):
                sh = t // weight_width
                sw = t % weight_width
                sp_x_hw = (
                    x_base
                    + input_height_stride * (sh * dilation_height)
                    + input_width_stride * (sw * dilation_width)
                )
                sp_xv_hi = tl.load((sp_x_hw + sp_off_c0) + sp_off_r_hi + sp_off_m)
                sp_acc_lo += tl.dot(sp_w_cur, sp_x_cur, allow_tf32=False)
                tnh = (t + 1) // weight_width
                tnw = (t + 1) % weight_width
                sp_x_hw_n = (
                    x_base
                    + input_height_stride * (tnh * dilation_height)
                    + input_width_stride * (tnw * dilation_width)
                )
                sp_xv_lo_n = tl.load((sp_x_hw_n + sp_off_c0) + sp_off_r_lo + sp_off_m)
                sp_wv_n = tl.load(
                    (w_base + weight_t_stride * (t + 1) + weight_co_stride * co)[
                        :, None
                    ]
                    + sp_w_c0
                )
                sp_acc_hi += tl.dot(
                    sp_w_cur, tl.reshape(sp_xv_hi, (BLOCK_CI, N_HALF)), allow_tf32=False
                )
                sp_x_cur = tl.reshape(sp_xv_lo_n, (BLOCK_CI, N_HALF))
                sp_w_cur = sp_wv_n
            lh = (TAPS_S - 1) // weight_width
            lw = (TAPS_S - 1) % weight_width
            sp_x_hw_l = (
                x_base
                + input_height_stride * (lh * dilation_height)
                + input_width_stride * (lw * dilation_width)
            )
            sp_xv_hi_l = tl.load((sp_x_hw_l + sp_off_c0) + sp_off_r_hi + sp_off_m)
            sp_acc_lo += tl.dot(sp_w_cur, sp_x_cur, allow_tf32=False)
            sp_acc_hi += tl.dot(
                sp_w_cur, tl.reshape(sp_xv_hi_l, (BLOCK_CI, N_HALF)), allow_tf32=False
            )
            if HAS_BIAS:
                bias_vec_s = bias_pointer + (pid_group * out_per_group_c) + co
                bias_s = tl.load(bias_vec_s, mask=co_ok).to(tl.float32)
                sp_acc_lo = sp_acc_lo + bias_s[:, None]
                sp_acc_hi = sp_acc_hi + bias_s[:, None]
            sp_acc3_lo = tl.reshape(sp_acc_lo, (BLOCK_CO, HALF_ROWS, BLOCK_WO))
            sp_acc3_hi = tl.reshape(sp_acc_hi, (BLOCK_CO, HALF_ROWS, BLOCK_WO))
            sp_out_base = (
                output_pointer
                + output_n_stride * n
                + output_height_stride * ho0
                + output_width_stride * wo0
                + output_c_stride * (pid_group * out_per_group_c)
            )
            sp_co_off = sp_out_base + (output_c_stride * co)[:, None, None]
            sp_out_lo = (
                sp_co_off
                + (output_height_stride * r_half)[None, :, None]
                + (output_width_stride * m_off)[None, None, :]
            )
            sp_out_hi = (
                sp_co_off
                + (output_height_stride * (r_half + HALF_ROWS))[None, :, None]
                + (output_width_stride * m_off)[None, None, :]
            )
            if EVEN_WO and EVEN_CO:
                if EVEN_ROWS:
                    tl.store(sp_out_lo, sp_acc3_lo)
                    tl.store(sp_out_hi, sp_acc3_hi)
                else:
                    tl.store(sp_out_lo, sp_acc3_lo, mask=sp_row_ok_lo[None, :, None])
                    tl.store(sp_out_hi, sp_acc3_hi, mask=sp_row_ok_hi[None, :, None])
            elif EVEN_WO:
                if EVEN_ROWS:
                    sp_mco = co_ok[:, None, None]
                    tl.store(sp_out_lo, sp_acc3_lo, mask=sp_mco)
                    tl.store(sp_out_hi, sp_acc3_hi, mask=sp_mco)
                else:
                    sp_mco = co_ok[:, None, None]
                    tl.store(
                        sp_out_lo,
                        sp_acc3_lo,
                        mask=sp_mco & sp_row_ok_lo[None, :, None],
                    )
                    tl.store(
                        sp_out_hi,
                        sp_acc3_hi,
                        mask=sp_mco & sp_row_ok_hi[None, :, None],
                    )
            elif EVEN_CO:
                sp_mwo = wo_ok[None, None, :]
                if EVEN_ROWS:
                    tl.store(sp_out_lo, sp_acc3_lo, mask=sp_mwo)
                    tl.store(sp_out_hi, sp_acc3_hi, mask=sp_mwo)
                else:
                    tl.store(
                        sp_out_lo,
                        sp_acc3_lo,
                        mask=sp_mwo & sp_row_ok_lo[None, :, None],
                    )
                    tl.store(
                        sp_out_hi,
                        sp_acc3_hi,
                        mask=sp_mwo & sp_row_ok_hi[None, :, None],
                    )
            else:
                sp_mboth = co_ok[:, None, None] & wo_ok[None, None, :]
                if EVEN_ROWS:
                    tl.store(sp_out_lo, sp_acc3_lo, mask=sp_mboth)
                    tl.store(sp_out_hi, sp_acc3_hi, mask=sp_mboth)
                else:
                    tl.store(
                        sp_out_lo,
                        sp_acc3_lo,
                        mask=sp_mboth & sp_row_ok_lo[None, :, None],
                    )
                    tl.store(
                        sp_out_hi,
                        sp_acc3_hi,
                        mask=sp_mboth & sp_row_ok_hi[None, :, None],
                    )
        else:
            accum = tl.zeros((BLOCK_CO, N_OUT), dtype=tl.float32)
            if PREFETCH:
                # Small-tile double buffering: issue the next tap's DMA before this dot.
                TAPS: tl.constexpr = weight_height * weight_width
                x_off_r = (x_row_stride * r_off)[None, :, None]
                x_off_m = (m_stride_sw * m_off)[None, None, :]
                x_off_c0 = (input_c_stride * c_vec0)[:, None, None]
                w_off_c0 = c_vec0[None, :]
                if PARITY_SPLIT:
                    x_base0 = (
                        x_base
                        + input_width_stride * (X_SHIFT // 2 - X_SHIFT)
                        + input_w_width * (X_SHIFT % 2)
                    )
                else:
                    x_base0 = x_base
                x_p0 = (x_base0 + x_off_c0) + x_off_r + x_off_m
                if WORD_SPLIT:
                    xw_p0 = tl.load(x_p0)
                    xv_p0 = (
                        (xw_p0 & 0xFFFF)
                        .to(tl.int16)
                        .to(weight_pointer.dtype.element_ty, bitcast=True)
                    )
                else:
                    xv_p0 = tl.load(x_p0)
                wv_p0 = tl.load((w_base + weight_co_stride * co)[:, None] + w_off_c0)
                x_cur = tl.reshape(xv_p0, (BLOCK_CI, N_OUT))
                w_cur = wv_p0
                for idx in tl.static_range(1, TAPS):
                    h = idx // weight_width
                    w = idx % weight_width
                    if PARITY_SPLIT:
                        tap_s = w * dilation_width + X_SHIFT
                        x_hw_n = (
                            x_base
                            + input_height_stride * (h * dilation_height)
                            + input_width_stride * (tap_s // 2 - X_SHIFT)
                            + input_w_width * (tap_s % 2)
                        )
                    elif WORD_SPLIT:
                        x_hw_n = (
                            x_base
                            + input_height_stride * (h * dilation_height)
                            + input_width_stride * ((w * dilation_width) // 2)
                        )
                    else:
                        x_hw_n = (
                            x_base
                            + input_height_stride * (h * dilation_height)
                            + input_width_stride * (w * dilation_width)
                        )
                    x_pn = (x_hw_n + x_off_c0) + x_off_r + x_off_m
                    if WORD_SPLIT:
                        xw_pn = tl.load(x_pn)
                        shift_n = ((w * dilation_width) % 2) * 16
                        xv_pn = (
                            ((xw_pn >> shift_n) & 0xFFFF)
                            .to(tl.int16)
                            .to(weight_pointer.dtype.element_ty, bitcast=True)
                        )
                    else:
                        xv_pn = tl.load(x_pn)
                    wv_pn = tl.load(
                        (w_base + weight_t_stride * idx + weight_co_stride * co)[
                            :, None
                        ]
                        + w_off_c0
                    )
                    accum += tl.dot(w_cur, x_cur, allow_tf32=False)
                    x_cur = tl.reshape(xv_pn, (BLOCK_CI, N_OUT))
                    w_cur = wv_pn
                accum += tl.dot(w_cur, x_cur, allow_tf32=False)
            else:
                for h in tl.static_range(weight_height):
                    for w in tl.static_range(weight_width):
                        t = h * weight_width + w
                        if PARITY_SPLIT:
                            tap_s = w * dilation_width + X_SHIFT
                            x_hw = (
                                x_base
                                + input_height_stride * (h * dilation_height)
                                + input_width_stride * (tap_s // 2 - X_SHIFT)
                                + input_w_width * (tap_s % 2)
                            )
                        elif WORD_SPLIT:
                            # Stride-2 input is read as int32 word pairs; tap column = wo + tap // 2.
                            x_hw = (
                                x_base
                                + input_height_stride * (h * dilation_height)
                                + input_width_stride * ((w * dilation_width) // 2)
                            )
                        else:
                            x_hw = (
                                x_base
                                + input_height_stride * (h * dilation_height)
                                + input_width_stride * (w * dilation_width)
                            )
                        for cb in tl.static_range(CI_COUNT):
                            c_vec = cb * BLOCK_CI + c_vec0
                            w_ptr = (
                                w_base + weight_t_stride * t + weight_co_stride * co
                            )[:, None] + c_vec[None, :]
                            wv = tl.load(w_ptr)
                            x_ptr = (
                                (x_hw + input_c_stride * c_vec)[:, None, None]
                                + (x_row_stride * r_off)[None, :, None]
                                + (m_stride_sw * m_off)[None, None, :]
                            )
                            # Host padding covers tail lanes, so the unmasked tile load stays in bounds.
                            if WORD_SPLIT:
                                xw = tl.load(x_ptr)
                                shift = ((w * dilation_width) % 2) * 16
                                xbits = (xw >> shift) & 0xFFFF
                                xv = xbits.to(tl.int16).to(
                                    weight_pointer.dtype.element_ty, bitcast=True
                                )
                            else:
                                xv = tl.load(x_ptr)
                            accum += tl.dot(
                                wv, tl.reshape(xv, (BLOCK_CI, N_OUT)), allow_tf32=False
                            )

            if HAS_BIAS:
                bias_vec = bias_pointer + (pid_group * out_per_group_c) + co
                bias = tl.load(bias_vec, mask=co_ok).to(tl.float32)
                accum = accum + bias[:, None]

            acc3 = tl.reshape(accum, (BLOCK_CO, ROWS, BLOCK_WO))
            out_base = (
                output_pointer
                + output_n_stride * n
                + output_height_stride * ho0
                + output_width_stride * wo0
                + output_c_stride * (pid_group * out_per_group_c)
            )
            out_ptr = (
                out_base
                + (output_c_stride * co)[:, None, None]
                + (output_height_stride * r_off)[None, :, None]
                + (output_width_stride * m_off)[None, None, :]
            )
            if EVEN_WO and EVEN_CO:
                if EVEN_ROWS:
                    tl.store(out_ptr, acc3)
                else:
                    tl.store(out_ptr, acc3, mask=row_ok[None, :, None])
            elif EVEN_WO:
                if EVEN_ROWS:
                    tl.store(out_ptr, acc3, mask=co_ok[:, None, None])
                else:
                    tl.store(
                        out_ptr,
                        acc3,
                        mask=co_ok[:, None, None] & row_ok[None, :, None],
                    )
            elif EVEN_CO:
                if EVEN_ROWS:
                    tl.store(out_ptr, acc3, mask=wo_ok[None, None, :])
                else:
                    tl.store(
                        out_ptr,
                        acc3,
                        mask=wo_ok[None, None, :] & row_ok[None, :, None],
                    )
            else:
                if EVEN_ROWS:
                    tl.store(
                        out_ptr,
                        acc3,
                        mask=co_ok[:, None, None] & wo_ok[None, None, :],
                    )
                else:
                    tl.store(
                        out_ptr,
                        acc3,
                        mask=co_ok[:, None, None]
                        & wo_ok[None, None, :]
                        & row_ok[None, :, None],
                    )


def _pair(value):
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return int(value[0]), int(value[0])
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _pad_input_channels(input, groups, weight_c, pad_c):
    """Zero-pad the per-group channel dim of the input to a multiple of the
    tile width, via the FlagGems constant_pad_nd op (no aten compute).

    The padded channels are zeros, so every padded K lane contributes zero
    and the convolution result is unchanged.  The weight needs no separate
    pad: the repack kernel zero-fills its own channel pad lanes.
    """
    if pad_c <= 0:
        return input
    if groups == 1:
        return constant_pad_nd(input, [0, 0, 0, 0, 0, pad_c])
    in_n, in_c, in_h, in_w = input.shape
    input = input.reshape(in_n, groups, weight_c, in_h, in_w)
    input = constant_pad_nd(input, [0, 0, 0, 0, 0, pad_c])
    return input.reshape(in_n, groups * (weight_c + pad_c), in_h, in_w)


@libentry()
@triton.jit
def _weight_repack_kernel(
    w_pointer,
    wr_pointer,
    out_pg,
    out_pg_pad,
    weight_c,
    w_n_stride,
    w_c_stride,
    w_h_stride,
    w_w_stride,
    groups,
    KW: tl.constexpr,
    CI_PAD: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    KVOL: tl.constexpr = 1,
    PAIR_LAYOUT: tl.constexpr = False,
    BAND: tl.constexpr = False,
    KH: tl.constexpr = 1,
    BAND_R: tl.constexpr = 1,
    BAND_KROWS: tl.constexpr = 1,
):
    # One program per (tap, group): copy the (out_pg, weight_c) tap slab of the
    # OIHW weight into the per-tap padded slot with a contiguous channel axis,
    # zero filling both the channel and output-row pad lanes.
    pid = tl.program_id(0)
    co = tl.arange(0, BLOCK_CO)
    ci = tl.arange(0, BLOCK_CI)
    if BAND:
        M_TOTAL: tl.constexpr = BAND_R * BLOCK_CO
        K_TOTAL: tl.constexpr = BAND_KROWS * BLOCK_CI
        r = pid % BAND_R
        t1 = pid // BAND_R
        kh = t1 % KH
        t2 = t1 // KH
        g = t2 % groups
        kw = t2 // groups
        src = (
            w_pointer
            + (g * out_pg + co)[:, None] * w_n_stride
            + ci[None, :] * w_c_stride
            + kh * w_h_stride
            + kw * w_w_stride
        )
        val = tl.load(
            src, mask=(co[:, None] < out_pg) & (ci[None, :] < weight_c), other=0.0
        )
        dst = (
            wr_pointer
            + ((kw * groups + g) * M_TOTAL + (r * BLOCK_CO + co))[:, None] * K_TOTAL
            + ((r + kh) * BLOCK_CI + ci)[None, :]
        )
        tl.store(
            dst,
            val,
            mask=((r + kh) < BAND_KROWS) & (ci[None, :] < BLOCK_CI),
        )
    else:
        g = pid % groups
        t = pid // groups
        kh = t // KW
        kw = t % KW
        src = (
            w_pointer
            + (g * out_pg + co)[:, None] * w_n_stride
            + ci[None, :] * w_c_stride
            + kh * w_h_stride
            + kw * w_w_stride
        )
        val = tl.load(
            src, mask=(co[:, None] < out_pg) & (ci[None, :] < weight_c), other=0.0
        )
        dst = (
            wr_pointer
            + (t * groups + g) * (out_pg_pad * CI_PAD)
            + co[:, None] * CI_PAD
            + ci[None, :]
        )
        tl.store(dst, val, mask=(co[:, None] < out_pg_pad) & (ci[None, :] < CI_PAD))


_MAX_PAD_BLOCK_W = 8192
# 256KB tile budget keeps the copy kernel at the 48-way concurrency threshold.
_PAD_TILE_BYTES = 262144


@libentry()
@triton.jit
def _pad_window_copy_kernel(
    src_pointer,
    dst_pointer,
    planes_total,
    in_h,
    in_w,
    out_w,
    pad_top,
    col_start,
    h_blocks,
    copy_programs,
    extra_h,
    w_pointer,
    wr_pointer,
    wr_out_pg,
    wr_out_pg_pad,
    wr_weight_c,
    w_n_stride,
    w_c_stride,
    w_h_stride,
    w_w_stride,
    wr_groups,
    KW: tl.constexpr,
    CI_PAD: tl.constexpr,
    R_BLOCK_CO: tl.constexpr,
    R_BLOCK_CI: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    PARITY: tl.constexpr,
    PAR_BLOCK_R: tl.constexpr,
    C_IN_H: tl.constexpr,
    BAND: tl.constexpr = False,
    KH: tl.constexpr = 1,
    BAND_R: tl.constexpr = 1,
    BAND_KROWS: tl.constexpr = 1,
    NHWC_PAD: tl.constexpr = False,
    NHWC_C: tl.constexpr = 1,
    NHWC_W_BLOCKS: tl.constexpr = 1,
    NHWC_C_BLOCKS: tl.constexpr = 1,
):
    # Copy the H x W window of BLOCK_P (n, c) planes into the zero-filled
    # padded planes at (pad_top, pad_left).  3D (plane, row, col) tiles keep
    # both sides affine with uniform strides and tail-only masks; one plane
    # per program was latency-bound (measured 159us for a 17MB copy), while
    # the 3D plane-block form runs the same copy at ~3x the throughput.
    # Extra programs past copy_programs repack the weight in the same launch.
    pid = tl.program_id(0)
    if pid < copy_programs:
        if NHWC_PAD:
            # Fused NCHW -> channels-last transpose-pad: tile [h, w, c]
            # writes the padded [N, out_h, out_w, C] layout the band GEMM reads.
            cb = pid % NHWC_C_BLOCKS
            t_n1 = pid // NHWC_C_BLOCKS
            wb = t_n1 % NHWC_W_BLOCKS
            t_n2 = t_n1 // NHWC_W_BLOCKS
            hb = t_n2 % h_blocks
            nb = t_n2 // h_blocks
            c_v = cb * BLOCK_P + tl.arange(0, BLOCK_P)
            h_v = hb * BLOCK_H + tl.arange(0, BLOCK_H)
            w_v = wb * BLOCK_W + tl.arange(0, BLOCK_W)
            src = (
                src_pointer
                + (nb * NHWC_C + c_v)[None, None, :] * (in_h * in_w)
                + h_v[:, None, None] * in_w
                + w_v[None, :, None]
            )
            dst = (
                dst_pointer
                + nb * ((in_h + 2 * pad_top + extra_h) * out_w * NHWC_C)
                + (h_v + pad_top)[:, None, None] * (out_w * NHWC_C)
                + (col_start + w_v)[None, :, None] * NHWC_C
                + c_v[None, None, :]
            )
            m_n = (
                (h_v < in_h)[:, None, None]
                & (w_v < in_w)[None, :, None]
                & (c_v < NHWC_C)[None, None, :]
            )
            v_n = tl.load(src, mask=m_n)
            tl.store(dst, v_n, mask=m_n)
        elif PARITY:
            # Even/odd columns land in two contiguous half-width planes so the
            # stride-2 main kernel reads every tap with unit column stride.
            rr = pid * PAR_BLOCK_R + tl.arange(0, PAR_BLOCK_R)
            kk = tl.arange(0, BLOCK_W // 2)
            hw2 = out_w // 2
            plane = rr // C_IN_H
            row = rr % C_IN_H
            me = (rr[:, None] < planes_total * in_h) & (2 * kk[None, :] < in_w)
            mo = (rr[:, None] < planes_total * in_h) & (2 * kk[None, :] + 1 < in_w)
            src_row = src_pointer + rr[:, None] * in_w
            ve = tl.load(src_row + (2 * kk)[None, :], mask=me, other=0.0)
            vo = tl.load(src_row + (2 * kk + 1)[None, :], mask=mo, other=0.0)
            dbase = (
                dst_pointer
                + plane[:, None] * ((in_h + 2 * pad_top + extra_h) * out_w)
                + (row[:, None] + pad_top) * out_w
            )
            tl.store(dbase + kk[None, :], ve, mask=me & (kk < hw2)[None, :])
            tl.store(dbase + hw2 + kk[None, :], vo, mask=mo & (kk < hw2)[None, :])
        else:
            pb = pid // h_blocks
            hb = pid % h_blocks
            p = pb * BLOCK_P + tl.arange(0, BLOCK_P)
            r = hb * BLOCK_H + tl.arange(0, BLOCK_H)
            c = tl.arange(0, BLOCK_W)
            src = (
                src_pointer
                + p[:, None, None] * (in_h * in_w)
                + r[None, :, None] * in_w
                + c[None, None, :]
            )
            dst = (
                dst_pointer
                + p[:, None, None] * ((in_h + 2 * pad_top + extra_h) * out_w)
                + (r + pad_top)[None, :, None] * out_w
                + (col_start + c)[None, None, :]
            )
            m = (
                (p < planes_total)[:, None, None]
                & (r < in_h)[None, :, None]
                & (c < in_w)[None, None, :]
            )
            v = tl.load(src, mask=m)
            tl.store(dst, v, mask=m)
    else:
        rpid = pid - copy_programs
        rco = tl.arange(0, R_BLOCK_CO)
        rci = tl.arange(0, R_BLOCK_CI)
        if BAND:
            M_TOTAL: tl.constexpr = BAND_R * R_BLOCK_CO
            K_TOTAL: tl.constexpr = BAND_KROWS * R_BLOCK_CI
            br = rpid % BAND_R
            bt1 = rpid // BAND_R
            bkh = bt1 % KH
            bt2 = bt1 // KH
            rg = bt2 % wr_groups
            rkw = bt2 // wr_groups
            rsrc = (
                w_pointer
                + (rg * wr_out_pg + rco)[:, None] * w_n_stride
                + rci[None, :] * w_c_stride
                + bkh * w_h_stride
                + rkw * w_w_stride
            )
            rval = tl.load(
                rsrc,
                mask=(rco[:, None] < wr_out_pg) & (rci[None, :] < wr_weight_c),
                other=0.0,
            )
            rdst = (
                wr_pointer
                + ((rkw * wr_groups + rg) * M_TOTAL + (br * R_BLOCK_CO + rco))[:, None]
                * K_TOTAL
                + ((br + bkh) * R_BLOCK_CI + rci)[None, :]
            )
            tl.store(
                rdst,
                rval,
                mask=((br + bkh) < BAND_KROWS) & (rci[None, :] < R_BLOCK_CI),
            )
        else:
            rg = rpid % wr_groups
            rt = rpid // wr_groups
            rkh = rt // KW
            rkw = rt % KW
            rsrc = (
                w_pointer
                + (rg * wr_out_pg + rco)[:, None] * w_n_stride
                + rci[None, :] * w_c_stride
                + rkh * w_h_stride
                + rkw * w_w_stride
            )
            rval = tl.load(
                rsrc,
                mask=(rco[:, None] < wr_out_pg) & (rci[None, :] < wr_weight_c),
                other=0.0,
            )
            rdst = (
                wr_pointer
                + (rt * wr_groups + rg) * (wr_out_pg_pad * CI_PAD)
                + rco[:, None] * CI_PAD
                + rci[None, :]
            )
            tl.store(
                rdst,
                rval,
                mask=(rco[:, None] < wr_out_pg_pad) & (rci[None, :] < CI_PAD),
            )


def _launch_weight_repack(repack):
    (
        weight,
        weight_repacked,
        out_per_group,
        out_pg_pad,
        weight_c,
        groups,
        weight_width,
        weight_c_padded,
        r_block_co,
        r_block_ci,
        taps,
    ) = repack
    _weight_repack_kernel[(taps * groups,)](
        weight,
        weight_repacked,
        out_per_group,
        out_pg_pad,
        weight_c,
        *weight.stride(),
        groups,
        KW=weight_width,
        CI_PAD=weight_c_padded,
        BLOCK_CO=r_block_co,
        BLOCK_CI=r_block_ci,
        num_warps=4,
        num_stages=2,
    )


_PAD_SCRATCH_KEY = None
_PAD_SCRATCH = None


def _get_pad_scratch(key, numel, shape, guard, device, dtype):
    global _PAD_SCRATCH_KEY, _PAD_SCRATCH
    if _PAD_SCRATCH_KEY == key:
        return _PAD_SCRATCH
    buf = torch.zeros(numel, device=device, dtype=dtype)
    padded = buf[guard:].view(*shape) if guard else buf.view(*shape)
    _PAD_SCRATCH_KEY = key
    _PAD_SCRATCH = padded
    return padded


def _launch_band_repack(band_repack):
    (
        weight,
        weight_repacked,
        out_per_group,
        weight_c,
        groups,
        weight_width,
        band_bco,
        band_bci,
        band_r,
        band_krows,
        band_kh,
    ) = band_repack
    _weight_repack_kernel[(band_r * band_kh * groups * weight_width,)](
        weight,
        weight_repacked,
        out_per_group,
        out_per_group,
        weight_c,
        *weight.stride(),
        groups,
        KW=weight_width,
        CI_PAD=band_bci,
        BLOCK_CO=band_bco,
        BLOCK_CI=band_bci,
        BAND=True,
        KH=band_kh,
        BAND_R=band_r,
        BAND_KROWS=band_krows,
        num_warps=4,
        num_stages=2,
    )


_NHWC_PAD_GEOM_CACHE = {}


def _select_nhwc_pad_config(in_n, in_c, in_h, in_w, elem_size):
    key = (in_n, in_c, in_h, in_w, elem_size)
    geom = _NHWC_PAD_GEOM_CACHE.get(key)
    if geom is not None:
        return geom
    block_w = min(128, max(16, triton.next_power_of_2(in_w)))
    block_h = 16 if elem_size == 2 else 8
    if block_h > triton.next_power_of_2(in_h):
        block_h = triton.next_power_of_2(in_h)
    block_c = min(64, max(16, triton.next_power_of_2(in_c)))
    h_blocks = triton.cdiv(in_h, block_h)
    w_blocks = triton.cdiv(in_w, block_w)
    c_blocks = triton.cdiv(in_c, block_c)
    total_tiles = in_n * h_blocks * w_blocks * c_blocks
    copy_grid = min(48, total_tiles)
    geom = (block_w, block_h, block_c, w_blocks, c_blocks, total_tiles, copy_grid)
    if len(_NHWC_PAD_GEOM_CACHE) >= 512:
        _NHWC_PAD_GEOM_CACHE.clear()
    _NHWC_PAD_GEOM_CACHE[key] = geom
    return geom


def _pad_spatial_nhwc(input, padding_h, padding_w, w_target, extra_h, band_repack):
    """Channels-last padded copy [N, out_h, w_target, C] via the fused
    transpose-pad branch of _pad_window_copy_kernel."""
    in_n, in_c, in_h, in_w = input.shape
    out_h = in_h + 2 * padding_h + extra_h
    (
        block_w,
        block_h,
        block_c,
        w_blocks,
        c_blocks,
        total_tiles,
        copy_grid,
    ) = _select_nhwc_pad_config(in_n, in_c, in_h, in_w, input.element_size())
    padded = _get_pad_scratch(
        (
            input.device,
            input.shape,
            input.dtype,
            "nhwc",
            padding_h,
            padding_w,
            w_target,
            extra_h,
        ),
        in_n * out_h * w_target * in_c,
        (in_n, out_h, w_target, in_c),
        0,
        input.device,
        input.dtype,
    )
    (
        weight,
        weight_repacked,
        out_per_group,
        weight_c,
        groups,
        weight_width,
        band_bco,
        band_bci,
        band_r,
        band_krows,
        band_kh,
    ) = band_repack
    grid = (copy_grid + band_r * band_kh * groups * weight_width,)
    _pad_window_copy_kernel[grid](
        input,
        padded,
        in_n * in_c,
        in_h,
        in_w,
        w_target,
        padding_h,
        padding_w,
        total_tiles,
        copy_grid,
        extra_h,
        weight,
        weight_repacked,
        out_per_group,
        out_per_group,
        weight_c,
        *weight.stride(),
        groups,
        KW=weight_width,
        CI_PAD=band_bci,
        R_BLOCK_CO=band_bco,
        R_BLOCK_CI=band_bci,
        BLOCK_P=block_c,
        BLOCK_H=block_h,
        BLOCK_W=block_w,
        PARITY=False,
        PAR_BLOCK_R=1,
        C_IN_H=in_h,
        BAND=True,
        KH=band_kh,
        BAND_R=band_r,
        BAND_KROWS=band_krows,
        NHWC_PAD=True,
        NHWC_C=in_c,
        NHWC_W_BLOCKS=w_blocks,
        NHWC_C_BLOCKS=c_blocks,
        num_warps=1,
        num_stages=2,
    )
    return padded, out_h, w_target, 0


def _pad_spatial(
    input,
    padding_h,
    padding_w,
    min_width=0,
    repack=None,
    left_pad_removed=False,
    parity_layout=False,
    extra_h=0,
    pad_only=False,
    band_repack=None,
    nhwc=False,
):
    """Spatially zero-pad H/W so every conv tap stays in bounds (the kernel
    then needs no width/height masks) and the padded W extent is a multiple
    of 16 elements.  Implemented as a zero allocation (factory) plus the
    3D-tile window copy kernel; the generic constant_pad_nd path is ~20x
    slower here (per-element predication).  Returns
    (padded_or_same_input, padded_h, padded_w, x_shift).
    """
    in_n, in_c, in_h, in_w = input.shape
    elem_size = input.element_size()
    if nhwc and input.is_contiguous() and band_repack is not None:
        w_target = ((in_w + 2 * padding_w + 15) // 16) * 16
        if min_width > w_target:
            w_target = ((min_width + 15) // 16) * 16
        return _pad_spatial_nhwc(
            input, padding_h, padding_w, w_target, extra_h, band_repack
        )
    geom_key = (
        input.shape,
        elem_size,
        padding_h,
        padding_w,
        min_width,
        left_pad_removed,
        parity_layout,
        extra_h,
    )
    geom = _PAD_GEOM_CACHE.get(geom_key)
    if geom is None:
        w_target = ((in_w + 2 * padding_w + 15) // 16) * 16
        # Lanes of the dot tile past out_width are masked but still issue address
        # calculations, so the padded plane must cover min_width to stay allocated.
        if min_width > w_target:
            w_target = ((min_width + 15) // 16) * 16
        block_w = triton.next_power_of_2(in_w)
        out_h = in_h + 2 * padding_h + extra_h
        block_h = min(64, max(1, triton.next_power_of_2(in_h)))
        planes_total = in_n * in_c
        plane_elems = _PAD_TILE_BYTES // elem_size
        block_p = max(1, min(32, max(8, plane_elems // (block_h * block_w))))
        if parity_layout:
            rows_total = planes_total * in_h
            target = triton.next_power_of_2(triton.cdiv(rows_total, 24))
            max_r = min(512, max(1, plane_elems // max(1, block_w)))
            par_block_r = 1
            while par_block_r * 2 <= max_r and par_block_r < target:
                par_block_r *= 2
            h_blocks = 1
            copy_programs = triton.cdiv(rows_total, par_block_r)
        else:
            par_block_r = 1
            h_blocks = (in_h + block_h - 1) // block_h
            copy_programs = (planes_total + block_p - 1) // block_p * h_blocks
        geom = (
            w_target,
            block_w,
            out_h,
            block_h,
            planes_total,
            block_p,
            h_blocks,
            copy_programs,
            par_block_r,
        )
        if len(_PAD_GEOM_CACHE) >= 512:
            _PAD_GEOM_CACHE.clear()
        _PAD_GEOM_CACHE[geom_key] = geom
    (
        w_target,
        block_w,
        out_h,
        block_h,
        planes_total,
        block_p,
        h_blocks,
        copy_programs,
        par_block_r,
    ) = geom
    if (
        padding_h == 0
        and padding_w == 0
        and extra_h == 0
        and input.is_contiguous()
        and w_target == in_w
        and not parity_layout
    ):
        if repack is not None and not pad_only:
            _launch_weight_repack(repack)
        if band_repack is not None:
            _launch_band_repack(band_repack)
        return input, in_h, in_w, 0
    if not input.is_contiguous() or block_w > _MAX_PAD_BLOCK_W:
        pad_w_right = w_target - in_w - padding_w
        padded = constant_pad_nd(
            input, [padding_w, pad_w_right, padding_h, padding_h + extra_h]
        )
        if repack is not None and not pad_only:
            _launch_weight_repack(repack)
        if band_repack is not None:
            _launch_band_repack(band_repack)
        return padded, out_h, w_target, 0
    if left_pad_removed:
        guard = 16 if padding_w <= 16 else triton.next_power_of_2(padding_w)
        padded = _get_pad_scratch(
            (
                input.device,
                input.shape,
                input.dtype,
                padding_h,
                padding_w,
                w_target,
                guard,
                left_pad_removed,
                parity_layout,
                extra_h,
            ),
            in_n * in_c * out_h * w_target + guard,
            (in_n, in_c, out_h, w_target),
            guard,
            input.device,
            input.dtype,
        )
        copy_pad_left = 0
        x_shift = padding_w
    else:
        padded = _get_pad_scratch(
            (
                input.device,
                input.shape,
                input.dtype,
                padding_h,
                padding_w,
                w_target,
                0,
                left_pad_removed,
                parity_layout,
                extra_h,
            ),
            in_n * in_c * out_h * w_target,
            (in_n, in_c, out_h, w_target),
            0,
            input.device,
            input.dtype,
        )
        copy_pad_left = padding_w
        x_shift = 0
    if repack is not None or pad_only or band_repack is not None:
        band_kwargs = {}
        if band_repack is not None:
            (
                weight,
                weight_repacked,
                out_per_group,
                weight_c,
                groups,
                weight_width,
                r_block_co,
                r_block_ci,
                band_r,
                band_krows,
                band_kh,
            ) = band_repack
            out_pg_pad = out_per_group
            weight_c_padded = r_block_ci
            taps = band_kh * weight_width
            grid = (copy_programs + band_r * band_kh * groups * weight_width,)
            band_kwargs = dict(
                BAND=True,
                KH=band_kh,
                BAND_R=band_r,
                BAND_KROWS=band_krows,
            )
        elif repack is not None:
            (
                weight,
                weight_repacked,
                out_per_group,
                out_pg_pad,
                weight_c,
                groups,
                weight_width,
                weight_c_padded,
                r_block_co,
                r_block_ci,
                taps,
            ) = repack
            grid = (copy_programs + taps * groups,)
        else:
            weight = input
            weight_repacked = padded
            out_per_group = 1
            out_pg_pad = 1
            weight_c = 1
            groups = 1
            weight_width = 1
            weight_c_padded = 1
            r_block_co = 16
            r_block_ci = 16
            grid = (copy_programs,)
        _pad_window_copy_kernel[grid](
            input,
            padded,
            planes_total,
            in_h,
            in_w,
            w_target,
            padding_h,
            copy_pad_left,
            h_blocks,
            copy_programs,
            extra_h,
            weight,
            weight_repacked,
            out_per_group,
            out_pg_pad,
            weight_c,
            *weight.stride(),
            groups,
            KW=weight_width,
            CI_PAD=weight_c_padded,
            R_BLOCK_CO=r_block_co,
            R_BLOCK_CI=r_block_ci,
            BLOCK_P=block_p,
            BLOCK_H=block_h,
            BLOCK_W=block_w,
            PARITY=parity_layout,
            PAR_BLOCK_R=par_block_r,
            C_IN_H=in_h,
            **band_kwargs,
            num_warps=1,
            num_stages=2,
        )
    return padded, out_h, w_target, x_shift


_FWD_PLAN_CACHE = {}
_PAD_GEOM_CACHE = {}


def _get_forward_plan(
    in_shape, w_shape, stride_hw, pad_hw, dil_hw, groups, elem_size, in_contig=True
):
    key = (in_shape, w_shape, stride_hw, pad_hw, dil_hw, groups, elem_size, in_contig)
    plan = _FWD_PLAN_CACHE.get(key)
    if plan is not None:
        return plan
    in_n, _, input_height, input_width = in_shape
    out_c, weight_c, weight_height, weight_width = w_shape
    stride_height, stride_width = stride_hw
    padding_height, padding_width = pad_hw
    dilation_height, dilation_width = dil_hw
    out_height = conv2d_output_size(
        input_height, weight_height, stride_height, padding_height, dilation_height
    )
    out_width = conv2d_output_size(
        input_width, weight_width, stride_width, padding_width, dilation_width
    )
    block_wo, block_ci, block_co = _select_forward_config(
        out_width, out_c // groups, weight_c
    )
    pad_c = block_ci - weight_c % block_ci if weight_c % block_ci else 0
    if weight_c + pad_c < _MIN_DOT_DIM:
        pad_c += _MIN_DOT_DIM - (weight_c + pad_c)
    weight_c_padded = weight_c + pad_c
    last_wo0 = ((out_width - 1) // block_wo) * block_wo
    min_read_w = (
        last_wo0
        + (block_wo - 1) * stride_width
        + (weight_width - 1) * dilation_width
        + 1
    )
    if not (stride_width == 2 and elem_size == 2):
        min_read_w = max(
            min_read_w,
            last_wo0
            + (block_wo - 1) * stride_width
            + (weight_width - 1) * dilation_width
            - padding_width
            + 1,
            input_width + padding_width,
        )
    taps = weight_height * weight_width
    out_per_group = out_c // groups
    out_pg_pad = triton.cdiv(out_per_group, block_co) * block_co
    r_block_co = max(_MIN_DOT_DIM, triton.next_power_of_2(out_pg_pad))
    r_block_ci = max(_MIN_DOT_DIM, triton.next_power_of_2(weight_c_padded))
    co_blocks_per_group = triton.cdiv(out_per_group, block_co)
    parity_split = (
        stride_width == 2
        and elem_size == 4
        and in_contig
        and triton.next_power_of_2(input_width) >= 2
        and triton.next_power_of_2(input_width) <= _MAX_PAD_BLOCK_W
    )
    target_n = max(1, _TARGET_DOT_BYTES // elem_size)
    rows_per_cta = _pick_rows(block_wo, block_ci, block_co, out_height, target_n)
    if block_wo * rows_per_cta < _MIN_DOT_DIM:
        rows_per_cta = _MIN_DOT_DIM // block_wo
    grid = (
        in_n * triton.cdiv(out_height, rows_per_cta),
        triton.cdiv(out_width, block_wo),
        groups * co_blocks_per_group,
    )
    plan = (
        out_height,
        out_width,
        block_wo,
        block_ci,
        block_co,
        pad_c,
        weight_c_padded,
        min_read_w,
        taps,
        out_per_group,
        out_pg_pad,
        r_block_co,
        r_block_ci,
        co_blocks_per_group,
        rows_per_cta,
        grid,
        out_c,
        weight_c,
        weight_height,
        weight_width,
        parity_split,
    )
    if len(_FWD_PLAN_CACHE) >= 512:
        _FWD_PLAN_CACHE.clear()
    _FWD_PLAN_CACHE[key] = plan
    return plan


def _select_band_config(
    in_n,
    weight_c,
    out_per_group,
    out_height,
    out_width,
    weight_height,
    weight_width,
    stride_hw,
    dil_hw,
    groups,
    elem_size,
    block_co,
    block_ci,
):
    """Pick a band-GEMM tiling (KH folded into K over R output rows) or None."""
    if stride_hw != (1, 1) or dil_hw != (1, 1):
        return None
    if elem_size not in (2, 4):
        return None
    if weight_height > 5 or weight_width > 5:
        return None
    if weight_c != block_ci or out_per_group > block_co:
        return None
    if out_height % 2 != 0:
        return None
    if in_n * out_height * out_width < 16384:
        return None
    r = 2 if weight_height <= 3 else 4
    if out_height % r != 0:
        return None
    k_rows = triton.next_power_of_2(r - 1 + weight_height)
    m_total = r * block_co
    k_total = k_rows * block_ci
    if m_total > 128 or k_total > 512:
        return None
    bwo = min(128, max(_MIN_DOT_DIM, triton.next_power_of_2(out_width)))
    n_cap = 128 if (elem_size == 4 or m_total > 64) else 256
    if elem_size == 4 and m_total > 64:
        n_cap = 64
    max_mfold = max(1, n_cap // bwo)
    if elem_size == 2:
        max_mfold = min(max_mfold, 2)
    oh_blocks = out_height // r
    wo_blocks = (out_width + bwo - 1) // bwo
    mfold = 1
    cand = min(in_n, max_mfold)
    while cand >= 1:
        if in_n % cand == 0:
            work = oh_blocks * wo_blocks * (in_n // cand) * groups
            if work >= 48 or cand == 1:
                mfold = cand
                break
        cand //= 2
    total_work = oh_blocks * wo_blocks * (in_n // mfold)
    return (
        r,
        k_rows,
        block_co,
        block_ci,
        bwo,
        mfold,
        (min(48, total_work), groups),
        (weight_width, groups, m_total, k_total),
    )


def _conv2d_forward(input, weight, bias, stride, padding, dilation, groups, out=None):
    """2D forward convolution: row-block transposed implicit GEMM over a
    repacked weight (see the module comment above)."""
    stride_height, stride_width = _pair(stride)
    padding_height, padding_width = _pair(padding)
    dilation_height, dilation_width = _pair(dilation)
    (
        out_height,
        out_width,
        block_wo,
        block_ci,
        block_co,
        pad_c,
        weight_c_padded,
        min_read_w,
        taps,
        out_per_group,
        out_pg_pad,
        r_block_co,
        r_block_ci,
        co_blocks_per_group,
        rows_per_cta,
        grid,
        out_c,
        weight_c,
        weight_height,
        weight_width,
        parity_split,
    ) = _get_forward_plan(
        input.shape,
        weight.shape,
        (stride_height, stride_width),
        (padding_height, padding_width),
        (dilation_height, dilation_width),
        groups,
        input.element_size(),
        input.is_contiguous(),
    )
    in_n = input.shape[0]
    band_cfg = None
    if pad_c == 0 and input.is_contiguous() and weight.is_contiguous():
        band_cfg = _select_band_config(
            in_n,
            weight_c,
            out_per_group,
            out_height,
            out_width,
            weight_height,
            weight_width,
            (stride_height, stride_width),
            (dilation_height, dilation_width),
            groups,
            input.element_size(),
            block_co,
            block_ci,
        )
    if band_cfg is not None:
        (
            band_r,
            band_krows,
            band_bco,
            band_bci,
            band_bwo,
            band_mfold,
            band_grid,
            band_wshape,
        ) = band_cfg
        oh_blocks = out_height // band_r
        band_extra_h = max(
            0,
            (oh_blocks - 1) * band_r
            + band_krows
            - (input.shape[2] + 2 * padding_height),
        )
        band_wo_blocks = (out_width + band_bwo - 1) // band_bwo
        band_min_read_w = band_wo_blocks * band_bwo + weight_width - 1
        band_nhwc = input.element_size() == 2 and groups == 1
        weight_repacked = torch.zeros(
            band_wshape, device=input.device, dtype=weight.dtype
        )
        band_rp = (
            weight,
            weight_repacked,
            out_per_group,
            weight_c,
            groups,
            weight_width,
            band_bco,
            band_bci,
            band_r,
            band_krows,
            weight_height,
        )
        band_in, in_h_pad, in_w_pad, _ = _pad_spatial(
            input,
            padding_height,
            padding_width,
            band_min_read_w,
            repack=None,
            left_pad_removed=False,
            parity_layout=False,
            extra_h=band_extra_h,
            pad_only=True,
            band_repack=band_rp,
            nhwc=band_nhwc,
        )
        output_dtype = band_in.dtype
        if out is not None and (
            tuple(out.shape) == (in_n, out_c, out_height, out_width)
            and out.dtype == output_dtype
            and out.device == band_in.device
            and out.is_contiguous()
        ):
            output = out
        else:
            output = torch.empty(
                (in_n, out_c, out_height, out_width),
                device=band_in.device,
                dtype=output_dtype,
            )
        has_bias = bias is not None
        bias_arg = bias if has_bias else output
        _conv2d_forward_kernel[band_grid](
            band_in,
            weight_repacked,
            output,
            bias_arg,
            out_c,
            out_height,
            out_width,
            in_h_pad,
            in_w_pad,
            weight_c,
            weight_height,
            weight_width,
            stride_height,
            stride_width,
            dilation_height,
            dilation_width,
            groups,
            ROWS=band_r,
            BLOCK_WO=band_bwo,
            BLOCK_CI=band_bci,
            BLOCK_CO=band_bco,
            WORD_SPLIT=False,
            PREFETCH=False,
            HAS_BIAS=has_bias,
            CO_BLOCKS_PER_GROUP=1,
            X_SHIFT=0,
            SPLIT_N=1,
            PARITY_SPLIT=False,
            EVEN_ROWS=True,
            BAND=not band_nhwc,
            BAND_NHWC=band_nhwc,
            BAND_N=in_n,
            BAND_KROWS=band_krows,
            MFOLD=band_mfold,
            num_warps=_CONV_NUM_WARPS,
            num_stages=1,
        )
        return output
    if pad_c:
        input = _pad_input_channels(input, groups, weight_c, pad_c)
    # Repack the weight to (KH*KW, out_c, CI_pad): every per-tap (CO, CI)
    # slab becomes a contiguous tile and the channel pad lanes are zeros.
    weight_repacked = torch.empty(
        (taps, groups * out_pg_pad, weight_c_padded),
        device=input.device,
        dtype=weight.dtype,
    )
    repack = (
        weight,
        weight_repacked,
        out_per_group,
        out_pg_pad,
        weight_c,
        groups,
        weight_width,
        weight_c_padded,
        r_block_co,
        r_block_ci,
        taps,
    )
    left_pad_removed = not (stride_width == 2 and input.element_size() == 2)
    row_blocks = triton.cdiv(out_height, rows_per_cta)
    extra_h = (row_blocks * rows_per_cta - out_height) * stride_height
    even_rows = out_height % rows_per_cta == 0
    input, in_h_pad, in_w_pad, x_shift = _pad_spatial(
        input,
        padding_height,
        padding_width,
        min_read_w,
        repack=repack,
        left_pad_removed=left_pad_removed,
        parity_layout=parity_split,
        extra_h=extra_h,
    )

    output_dtype = input.dtype
    if out is not None and (
        tuple(out.shape) == (in_n, out_c, out_height, out_width)
        and out.dtype == output_dtype
        and out.device == input.device
        and out.is_contiguous()
    ):
        output = out
    else:
        output = torch.empty(
            (in_n, out_c, out_height, out_width),
            device=input.device,
            dtype=output_dtype,
        )

    word_split = (
        stride_width == 2
        and input.is_contiguous()
        and input.element_size() == 2
        and in_w_pad % 2 == 0
    )
    x_arg = input.view(torch.int32) if word_split else input

    n_out = rows_per_cta * block_wo
    prefetch = weight_c_padded <= block_ci and (
        n_out <= 256
        or (input.element_size() == 4 and n_out <= 512)
        or (not word_split and rows_per_cta % 2 == 0 and n_out >= 512)
    )
    split_n = (
        2
        if prefetch
        and not word_split
        and not parity_split
        and rows_per_cta % 2 == 0
        and n_out >= 512
        else 1
    )
    has_bias = bias is not None
    bias_arg = bias if has_bias else output

    _conv2d_forward_kernel[grid](
        x_arg,
        weight_repacked,
        output,
        bias_arg,
        out_c,
        out_height,
        out_width,
        in_h_pad,
        in_w_pad,
        weight_c_padded,
        weight_height,
        weight_width,
        stride_height,
        stride_width,
        dilation_height,
        dilation_width,
        groups,
        ROWS=rows_per_cta,
        BLOCK_WO=block_wo,
        BLOCK_CI=block_ci,
        BLOCK_CO=block_co,
        WORD_SPLIT=word_split,
        PREFETCH=prefetch,
        HAS_BIAS=has_bias,
        CO_BLOCKS_PER_GROUP=co_blocks_per_group,
        X_SHIFT=x_shift,
        SPLIT_N=split_n,
        PARITY_SPLIT=parity_split,
        EVEN_ROWS=even_rows,
        num_warps=_CONV_NUM_WARPS,
        # fp32 wide-tap loops regress with two-stage pipelining on GCU400.
        num_stages=(
            1
            if input.element_size() == 4 and weight_height * weight_width >= 16
            else _CONV_NUM_STAGES
        ),
    )
    return output


def _convolution_overrideable_impl(
    input,
    weight,
    bias,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    out=None,
):
    """Generic convolution dispatch backed by FlagGems Triton conv kernels.

    Mirrors ``aten::convolution_overrideable``: the spatial rank is inferred
    from ``weight.ndim - 2`` and the call is routed to the matching FlagGems
    Triton implementation.
    """
    spatial_dims = weight.ndim - 2
    assert spatial_dims in (1, 2, 3), (
        f"convolution_overrideable only supports 1D/2D/3D convolutions, "
        f"received weight with shape {tuple(weight.shape)}"
    )

    if transposed:
        if spatial_dims == 1:
            return conv_transpose1d(
                input, weight, bias, stride, padding, output_padding, groups, dilation
            )
        if spatial_dims == 2:
            return conv_transpose2d(
                input, weight, bias, stride, padding, output_padding, groups, dilation
            )
        if spatial_dims == 3:
            return conv_transpose3d(
                input, weight, bias, stride, padding, output_padding, groups, dilation
            )
        raise NotImplementedError(
            "convolution_overrideable only supports 1D/2D/3D transposed convolutions."
        )

    if spatial_dims == 1:
        # Reuse the 2D Triton kernel by promoting the single spatial axis.
        stride_w = _pair(stride)[0]
        padding_w = _pair(padding)[0]
        dilation_w = _pair(dilation)[0]
        return _conv2d_forward(
            input.unsqueeze(-1),
            weight.unsqueeze(-1),
            bias,
            (stride_w, 1),
            (padding_w, 0),
            (dilation_w, 1),
            groups,
            out=None if out is None else out.unsqueeze(-1),
        ).squeeze(-1)
    if spatial_dims == 2:
        return _conv2d_forward(
            input, weight, bias, stride, padding, dilation, groups, out=out
        )
    return conv3d(input, weight, bias, stride, padding, dilation, groups)


def convolution_overrideable(
    input,
    weight,
    bias,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
):
    logger.debug("GEMS_ENFLAME_GCU400 CONVOLUTION_OVERRIDEABLE")
    return _convolution_overrideable_impl(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    )


def convolution_overrideable_out(
    input,
    weight,
    bias,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    *,
    out,
):
    logger.debug("GEMS_ENFLAME_GCU400 CONVOLUTION_OVERRIDEABLE_OUT")
    result = _convolution_overrideable_impl(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        out=out,
    )
    if result.data_ptr() != out.data_ptr():
        out.copy_(result)
    return out
