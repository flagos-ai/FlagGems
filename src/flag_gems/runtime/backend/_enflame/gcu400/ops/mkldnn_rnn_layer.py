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
import sys

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def mkldnn_rnn_layer_forward_kernel(
    input_ptr,
    w_ih_ptr,
    w_hh_ptr,
    b_ih_ptr,
    b_hh_ptr,
    hx_ptr,
    cx_ptr,
    output_ptr,
    hy_ptr,
    cy_ptr,
    seq_len,
    batch_size,
    input_size,
    hidden_size,
    s_in_t,
    s_in_b,
    s_in_k,
    s_wih_r,
    s_wih_c,
    s_whh_r,
    s_whh_c,
    s_bih,
    s_bhh,
    s_hx_b,
    s_hx_h,
    s_cx_b,
    s_cx_h,
    s_out_t,
    s_out_b,
    s_out_h,
    s_hy_b,
    s_hy_h,
    s_cy_b,
    s_cy_h,
    REVERSE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_IN: tl.constexpr,
    SPLIT_IN: tl.constexpr,
    IN_CHUNK: tl.constexpr,
):
    """Single-layer unidirectional LSTM forward (oneDNN mkldnn_rnn_layer, mode=2).

    Grid: (batch_size,) — one program per batch element, all time steps run
    sequentially inside the program. All accumulation is done in fp32 to match
    the oneDNN reference regardless of the input dtype.

    Gate layout follows PyTorch/oneDNN packing i, f, g, o:
      i = sigmoid(W_i x + U_i h + b_i)   (input gate)
      f = sigmoid(W_f x + U_f h + b_f)   (forget gate)
      g = tanh   (W_g x + U_g h + b_g)   (cell candidate)
      o = sigmoid(W_o x + U_o h + b_o)   (output gate)
      c' = f * c + i * g
      h' = o * tanh(c')

    SPLIT_IN (gcu400): the compiler accounts every weight tile (at load dtype)
    plus every fp32 product temporary against the DSM budget. Preloading the
    four (BLOCK_H, BLOCK_IN) input-side tiles together with their products
    crosses the 917504B hardware limit for large fp32 shapes (fp32 with
    H == IN == 128 requires 1069056B). In that mode the input-side reduction
    runs over IN_CHUNK-wide tiles inside a runtime loop so the chunk buffers
    are allocated once per load site and reused across iterations, while the
    hidden-side tiles keep their preloaded form.
    """
    b = tl.program_id(0)
    if b >= batch_size:
        return

    h_ids = tl.arange(0, BLOCK_H)
    hmask = h_ids < hidden_size

    hstate = tl.load(hx_ptr + b * s_hx_b + h_ids * s_hx_h, mask=hmask, other=0.0).to(
        tl.float32
    )
    cstate = tl.load(cx_ptr + b * s_cx_b + h_ids * s_cx_h, mask=hmask, other=0.0).to(
        tl.float32
    )

    # Gate row offsets into the packed (4H, *) weight/bias tensors.
    r0 = 0 * hidden_size + h_ids
    r1 = 1 * hidden_size + h_ids
    r2 = 2 * hidden_size + h_ids
    r3 = 3 * hidden_size + h_ids

    # Bias (i, f, g, o) is time-invariant — load once outside the time loop.
    b0 = tl.load(b_ih_ptr + r0 * s_bih, mask=hmask, other=0.0).to(tl.float32) + tl.load(
        b_hh_ptr + r0 * s_bhh, mask=hmask, other=0.0
    ).to(tl.float32)
    b1 = tl.load(b_ih_ptr + r1 * s_bih, mask=hmask, other=0.0).to(tl.float32) + tl.load(
        b_hh_ptr + r1 * s_bhh, mask=hmask, other=0.0
    ).to(tl.float32)
    b2 = tl.load(b_ih_ptr + r2 * s_bih, mask=hmask, other=0.0).to(tl.float32) + tl.load(
        b_hh_ptr + r2 * s_bhh, mask=hmask, other=0.0
    ).to(tl.float32)
    b3 = tl.load(b_ih_ptr + r3 * s_bih, mask=hmask, other=0.0).to(tl.float32) + tl.load(
        b_hh_ptr + r3 * s_bhh, mask=hmask, other=0.0
    ).to(tl.float32)

    # Input-to-hidden weight tiles (4H, IN) are time-invariant too — but only
    # the packed (non-split) path can afford them side by side with their fp32
    # product temporaries inside the gcu400 DSM budget.
    if SPLIT_IN:
        chunk_ids = tl.arange(0, IN_CHUNK)
    else:
        in_ids = tl.arange(0, BLOCK_IN)
        inmask = in_ids < input_size
        w0 = tl.load(
            w_ih_ptr + r0[:, None] * s_wih_r + in_ids[None, :] * s_wih_c,
            mask=hmask[:, None] & inmask[None, :],
            other=0.0,
        ).to(tl.float32)
        w1 = tl.load(
            w_ih_ptr + r1[:, None] * s_wih_r + in_ids[None, :] * s_wih_c,
            mask=hmask[:, None] & inmask[None, :],
            other=0.0,
        ).to(tl.float32)
        w2 = tl.load(
            w_ih_ptr + r2[:, None] * s_wih_r + in_ids[None, :] * s_wih_c,
            mask=hmask[:, None] & inmask[None, :],
            other=0.0,
        ).to(tl.float32)
        w3 = tl.load(
            w_ih_ptr + r3[:, None] * s_wih_r + in_ids[None, :] * s_wih_c,
            mask=hmask[:, None] & inmask[None, :],
            other=0.0,
        ).to(tl.float32)

    # Hidden-to-hidden weight tiles (4H, H).
    wh0 = tl.load(
        w_hh_ptr + r0[:, None] * s_whh_r + h_ids[None, :] * s_whh_c,
        mask=hmask[:, None] & hmask[None, :],
        other=0.0,
    ).to(tl.float32)
    wh1 = tl.load(
        w_hh_ptr + r1[:, None] * s_whh_r + h_ids[None, :] * s_whh_c,
        mask=hmask[:, None] & hmask[None, :],
        other=0.0,
    ).to(tl.float32)
    wh2 = tl.load(
        w_hh_ptr + r2[:, None] * s_whh_r + h_ids[None, :] * s_whh_c,
        mask=hmask[:, None] & hmask[None, :],
        other=0.0,
    ).to(tl.float32)
    wh3 = tl.load(
        w_hh_ptr + r3[:, None] * s_whh_r + h_ids[None, :] * s_whh_c,
        mask=hmask[:, None] & hmask[None, :],
        other=0.0,
    ).to(tl.float32)

    for step in range(0, seq_len):
        # reverse=True consumes the sequence back-to-front (used by the
        # reverse direction of a bidirectional layer).
        t = seq_len - 1 - step if REVERSE else step

        if SPLIT_IN:
            # Hidden-side contribution and bias first; the input side is then
            # accumulated over IN_CHUNK-wide tiles so only four chunk tiles
            # and their products are ever materialized.
            pre0 = b0 + tl.sum(wh0 * hstate[None, :], axis=1)
            pre1 = b1 + tl.sum(wh1 * hstate[None, :], axis=1)
            pre2 = b2 + tl.sum(wh2 * hstate[None, :], axis=1)
            pre3 = b3 + tl.sum(wh3 * hstate[None, :], axis=1)
            for k0 in range(0, input_size, IN_CHUNK):
                k_ids = k0 + chunk_ids
                kmask = k_ids < input_size
                xk = tl.load(
                    input_ptr + t * s_in_t + b * s_in_b + k_ids * s_in_k,
                    mask=kmask,
                    other=0.0,
                ).to(tl.float32)
                wk0 = tl.load(
                    w_ih_ptr + r0[:, None] * s_wih_r + k_ids[None, :] * s_wih_c,
                    mask=hmask[:, None] & kmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                wk1 = tl.load(
                    w_ih_ptr + r1[:, None] * s_wih_r + k_ids[None, :] * s_wih_c,
                    mask=hmask[:, None] & kmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                wk2 = tl.load(
                    w_ih_ptr + r2[:, None] * s_wih_r + k_ids[None, :] * s_wih_c,
                    mask=hmask[:, None] & kmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                wk3 = tl.load(
                    w_ih_ptr + r3[:, None] * s_wih_r + k_ids[None, :] * s_wih_c,
                    mask=hmask[:, None] & kmask[None, :],
                    other=0.0,
                ).to(tl.float32)
                pre0 += tl.sum(wk0 * xk[None, :], axis=1)
                pre1 += tl.sum(wk1 * xk[None, :], axis=1)
                pre2 += tl.sum(wk2 * xk[None, :], axis=1)
                pre3 += tl.sum(wk3 * xk[None, :], axis=1)
        else:
            x = tl.load(
                input_ptr + t * s_in_t + b * s_in_b + in_ids * s_in_k,
                mask=inmask,
                other=0.0,
            ).to(tl.float32)

            pre0 = (
                tl.sum(w0 * x[None, :], axis=1)
                + tl.sum(wh0 * hstate[None, :], axis=1)
                + b0
            )
            pre1 = (
                tl.sum(w1 * x[None, :], axis=1)
                + tl.sum(wh1 * hstate[None, :], axis=1)
                + b1
            )
            pre2 = (
                tl.sum(w2 * x[None, :], axis=1)
                + tl.sum(wh2 * hstate[None, :], axis=1)
                + b2
            )
            pre3 = (
                tl.sum(w3 * x[None, :], axis=1)
                + tl.sum(wh3 * hstate[None, :], axis=1)
                + b3
            )

        i_gate = tl.sigmoid(pre0)
        f_gate = tl.sigmoid(pre1)
        # tanh(x) == 2 * sigmoid(2x) - 1 — avoids a dedicated tl.tanh intrinsic.
        g_gate = 2.0 * tl.sigmoid(2.0 * pre2) - 1.0
        o_gate = tl.sigmoid(pre3)

        cstate = f_gate * cstate + i_gate * g_gate
        hstate = o_gate * (2.0 * tl.sigmoid(2.0 * cstate) - 1.0)

        tl.store(
            output_ptr + t * s_out_t + b * s_out_b + h_ids * s_out_h,
            hstate,
            mask=hmask,
        )

    tl.store(hy_ptr + b * s_hy_b + h_ids * s_hy_h, hstate, mask=hmask)
    tl.store(cy_ptr + b * s_cy_b + h_ids * s_cy_h, cstate, mask=hmask)


@libentry()
@triton.jit
def lstm_input_projection_kernel(
    x_ptr,
    w_ih_ptr,
    b_ih_ptr,
    b_hh_ptr,
    gx_ptr,
    seq_len,
    batch_size,
    input_size,
    num_gates,
    s_x_row,
    s_x_k,
    s_w_r,
    s_w_c,
    s_b,
    gx_row_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Input-side projection of every time step in one batched GEMM.

    gx[t, b, :] = (x[t, b, :] @ w_ih^T) + b_ih + b_hh, accumulated in fp32 and
    written as (seq_len * batch_size, 4 * hidden_size) fp32 rows. Rows are
    independent of the recurrence, so they can be tiled freely over both the
    row (t, b) axis and the gate-column axis; the recurrent kernel then only
    has to handle the hidden-to-hidden term.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    total_rows = seq_len * batch_size
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < total_rows
    # (t, b) is flattened into a single row axis: with a contiguous (T, N, K)
    # input the row pitch is exactly stride(1), so the tile stays a plain
    # contiguous 2-D block instead of an indexed gather.
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < num_gates

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, input_size, BLOCK_K):
        k_ids = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_ids < input_size
        x_tile = tl.load(
            x_ptr + rows[:, None] * s_x_row + k_ids[None, :] * s_x_k,
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w_tile = tl.load(
            w_ih_ptr + cols[None, :] * s_w_r + k_ids[:, None] * s_w_c,
            mask=col_mask[None, :] & k_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.dot(x_tile, w_tile, input_precision="ieee")

    bias = tl.load(b_ih_ptr + cols * s_b, mask=col_mask, other=0.0).to(
        tl.float32
    ) + tl.load(b_hh_ptr + cols * s_b, mask=col_mask, other=0.0).to(tl.float32)
    acc += bias[None, :]

    tl.store(
        gx_ptr + rows[:, None] * gx_row_stride + cols[None, :],
        acc,
        mask=row_mask[:, None] & col_mask[None, :],
    )


@libentry()
@triton.jit
def lstm_recurrent_kernel(
    gx_ptr,
    w_hh_ptr,
    hx_ptr,
    cx_ptr,
    output_ptr,
    hy_ptr,
    cy_ptr,
    seq_len,
    batch_size,
    hidden_size,
    s_w_r,
    s_w_c,
    s_hx_b,
    s_hx_h,
    s_cx_b,
    s_cx_h,
    s_out_t,
    s_out_b,
    s_out_h,
    s_hy_b,
    s_hy_h,
    s_cy_b,
    s_cy_h,
    gx_row_stride,
    REVERSE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Hidden-side recurrence step loop for the split LSTM path.

    One program per batch element walks the sequence in order and only adds
    the hidden-to-hidden term (4 tiles of (BLOCK_H, BLOCK_H)) to the
    pre-computed input projection, so the DSM footprint no longer depends on
    input_size.
    """
    b = tl.program_id(0)
    if b >= batch_size:
        return

    h_ids = tl.arange(0, BLOCK_H)
    h_mask = h_ids < hidden_size

    hstate = tl.load(hx_ptr + b * s_hx_b + h_ids * s_hx_h, mask=h_mask, other=0.0).to(
        tl.float32
    )
    cstate = tl.load(cx_ptr + b * s_cx_b + h_ids * s_cx_h, mask=h_mask, other=0.0).to(
        tl.float32
    )

    r0 = 0 * hidden_size + h_ids
    r1 = 1 * hidden_size + h_ids
    r2 = 2 * hidden_size + h_ids
    r3 = 3 * hidden_size + h_ids

    wh0 = tl.load(
        w_hh_ptr + r0[:, None] * s_w_r + h_ids[None, :] * s_w_c,
        mask=h_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    wh1 = tl.load(
        w_hh_ptr + r1[:, None] * s_w_r + h_ids[None, :] * s_w_c,
        mask=h_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    wh2 = tl.load(
        w_hh_ptr + r2[:, None] * s_w_r + h_ids[None, :] * s_w_c,
        mask=h_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    wh3 = tl.load(
        w_hh_ptr + r3[:, None] * s_w_r + h_ids[None, :] * s_w_c,
        mask=h_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    for step in range(0, seq_len):
        t = seq_len - 1 - step if REVERSE else step
        row_offset = (t * batch_size + b) * gx_row_stride

        pre0 = tl.load(gx_ptr + row_offset + r0, mask=h_mask, other=0.0) + tl.sum(
            wh0 * hstate[None, :], axis=1
        )
        pre1 = tl.load(gx_ptr + row_offset + r1, mask=h_mask, other=0.0) + tl.sum(
            wh1 * hstate[None, :], axis=1
        )
        pre2 = tl.load(gx_ptr + row_offset + r2, mask=h_mask, other=0.0) + tl.sum(
            wh2 * hstate[None, :], axis=1
        )
        pre3 = tl.load(gx_ptr + row_offset + r3, mask=h_mask, other=0.0) + tl.sum(
            wh3 * hstate[None, :], axis=1
        )

        i_gate = tl.sigmoid(pre0)
        f_gate = tl.sigmoid(pre1)
        g_gate = 2.0 * tl.sigmoid(2.0 * pre2) - 1.0
        o_gate = tl.sigmoid(pre3)

        cstate = f_gate * cstate + i_gate * g_gate
        hstate = o_gate * (2.0 * tl.sigmoid(2.0 * cstate) - 1.0)

        tl.store(
            output_ptr + t * s_out_t + b * s_out_b + h_ids * s_out_h,
            hstate,
            mask=h_mask,
        )

    tl.store(hy_ptr + b * s_hy_b + h_ids * s_hy_h, hstate, mask=h_mask)
    tl.store(cy_ptr + b * s_cy_b + h_ids * s_cy_h, cstate, mask=h_mask)


@libentry()
@triton.jit
def lstm_recurrent_batch_kernel(
    gx_ptr,
    w_hh_ptr,
    hx_ptr,
    cx_ptr,
    output_ptr,
    hy_ptr,
    cy_ptr,
    seq_len,
    batch_size,
    hidden_size,
    s_w_r,
    s_w_c,
    s_hx_b,
    s_hx_h,
    s_cx_b,
    s_cx_h,
    s_out_t,
    s_out_b,
    s_out_h,
    s_hy_b,
    s_hy_h,
    s_cy_b,
    s_cy_h,
    gx_row_stride,
    BLOCK_B: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Whole-batch recurrence: one (B,H)x(H,H) dot per gate and time step.

    Only pays off when the batch fills BLOCK_B (no padding waste) and the
    hidden size is wide enough for the matmul form to beat the per-row
    multiply-reduce form; the caller picks between the two.
    """
    b_ids = tl.arange(0, BLOCK_B)
    b_mask = b_ids < batch_size
    h_ids = tl.arange(0, BLOCK_H)
    h_mask = h_ids < hidden_size
    hmask2 = b_mask[:, None] & h_mask[None, :]

    r0 = 0 * hidden_size + h_ids
    r1 = 1 * hidden_size + h_ids
    r2 = 2 * hidden_size + h_ids
    r3 = 3 * hidden_size + h_ids

    wt_mask = h_mask[:, None] & h_mask[None, :]
    # wt[g][k, j] = w_hh[g * H + j, k] so that (B, K) x (K, J) is a plain dot.
    wt0 = tl.load(
        w_hh_ptr + r0[None, :] * s_w_r + h_ids[:, None] * s_w_c,
        mask=wt_mask,
        other=0.0,
    ).to(tl.float32)
    wt1 = tl.load(
        w_hh_ptr + r1[None, :] * s_w_r + h_ids[:, None] * s_w_c,
        mask=wt_mask,
        other=0.0,
    ).to(tl.float32)
    wt2 = tl.load(
        w_hh_ptr + r2[None, :] * s_w_r + h_ids[:, None] * s_w_c,
        mask=wt_mask,
        other=0.0,
    ).to(tl.float32)
    wt3 = tl.load(
        w_hh_ptr + r3[None, :] * s_w_r + h_ids[:, None] * s_w_c,
        mask=wt_mask,
        other=0.0,
    ).to(tl.float32)

    hstate = tl.load(
        hx_ptr + b_ids[:, None] * s_hx_b + h_ids[None, :] * s_hx_h,
        mask=hmask2,
        other=0.0,
    ).to(tl.float32)
    cstate = tl.load(
        cx_ptr + b_ids[:, None] * s_cx_b + h_ids[None, :] * s_cx_h,
        mask=hmask2,
        other=0.0,
    ).to(tl.float32)

    for step in range(0, seq_len):
        row_offset = (step * batch_size + b_ids) * gx_row_stride
        pre0 = tl.dot(hstate, wt0, input_precision="ieee") + tl.load(
            gx_ptr + row_offset[:, None] + r0[None, :], mask=hmask2, other=0.0
        )
        pre1 = tl.dot(hstate, wt1, input_precision="ieee") + tl.load(
            gx_ptr + row_offset[:, None] + r1[None, :], mask=hmask2, other=0.0
        )
        pre2 = tl.dot(hstate, wt2, input_precision="ieee") + tl.load(
            gx_ptr + row_offset[:, None] + r2[None, :], mask=hmask2, other=0.0
        )
        pre3 = tl.dot(hstate, wt3, input_precision="ieee") + tl.load(
            gx_ptr + row_offset[:, None] + r3[None, :], mask=hmask2, other=0.0
        )

        i_gate = tl.sigmoid(pre0)
        f_gate = tl.sigmoid(pre1)
        g_gate = 2.0 * tl.sigmoid(2.0 * pre2) - 1.0
        o_gate = tl.sigmoid(pre3)
        cstate = f_gate * cstate + i_gate * g_gate
        hstate = o_gate * (2.0 * tl.sigmoid(2.0 * cstate) - 1.0)

        tl.store(
            output_ptr
            + step * s_out_t
            + b_ids[:, None] * s_out_b
            + h_ids[None, :] * s_out_h,
            hstate,
            mask=hmask2,
        )

    tl.store(
        hy_ptr + b_ids[:, None] * s_hy_b + h_ids[None, :] * s_hy_h,
        hstate,
        mask=hmask2,
    )
    tl.store(
        cy_ptr + b_ids[:, None] * s_cy_b + h_ids[None, :] * s_cy_h,
        cstate,
        mask=hmask2,
    )


def _mkldnn_rnn_layer_forward_split(
    input,
    w_ih,
    w_hh,
    b_ih,
    b_hh,
    hx,
    cx,
    reverse,
    hidden_size,
    input_size,
    seq_len,
    batch_size,
    output,
    hy,
    cy,
):
    """Split LSTM forward: parallel input projection + sequential recurrence."""
    num_gates = 4 * hidden_size
    gx = torch.empty(
        (seq_len * batch_size, num_gates), dtype=torch.float32, device=input.device
    )

    # Wide tiles keep the projection close to peak GEMM throughput on GCU400
    # (measured 2.6x faster than 64-wide tiles on the 16x128 shape).
    BLOCK_M = 128
    BLOCK_N = min(256, triton.next_power_of_2(num_gates))
    BLOCK_K = min(64, max(16, triton.next_power_of_2(input_size)))
    grid_proj = (
        triton.cdiv(seq_len * batch_size, BLOCK_M),
        triton.cdiv(num_gates, BLOCK_N),
    )

    BLOCK_H = triton.next_power_of_2(hidden_size)
    if hidden_size >= 64:
        num_warps_rec = 8
    elif hidden_size >= 16:
        num_warps_rec = 4
    else:
        num_warps_rec = 2

    # A whole-batch dot only wins once the batch already fills its power-of-two
    # block (no padding waste) and the hidden width is large; measured on
    # gcu400 at batch 16 / hidden 128 it is ~1.3x faster than the per-row form,
    # while at batch <= 8 the per-row form wins.
    use_batch_dot = batch_size >= 16 and hidden_size >= 64

    with runtime.torch_device_fn.device(input.device):
        lstm_input_projection_kernel[grid_proj](
            input,
            w_ih,
            b_ih,
            b_hh,
            gx,
            seq_len,
            batch_size,
            input_size,
            num_gates,
            input.stride(1),
            input.stride(2),
            w_ih.stride(0),
            w_ih.stride(1),
            b_ih.stride(0),
            gx.stride(0),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        if use_batch_dot:
            lstm_recurrent_batch_kernel[(1,)](
                gx,
                w_hh,
                hx,
                cx,
                output,
                hy,
                cy,
                seq_len,
                batch_size,
                hidden_size,
                w_hh.stride(0),
                w_hh.stride(1),
                hx.stride(0),
                hx.stride(1),
                cx.stride(0),
                cx.stride(1),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                hy.stride(0),
                hy.stride(1),
                cy.stride(0),
                cy.stride(1),
                gx.stride(0),
                BLOCK_B=triton.next_power_of_2(batch_size),
                BLOCK_H=BLOCK_H,
                num_warps=num_warps_rec,
            )
            return

        lstm_recurrent_kernel[(batch_size,)](
            gx,
            w_hh,
            hx,
            cx,
            output,
            hy,
            cy,
            seq_len,
            batch_size,
            hidden_size,
            w_hh.stride(0),
            w_hh.stride(1),
            hx.stride(0),
            hx.stride(1),
            cx.stride(0),
            cx.stride(1),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            hy.stride(0),
            hy.stride(1),
            cy.stride(0),
            cy.stride(1),
            gx.stride(0),
            REVERSE=reverse,
            BLOCK_H=BLOCK_H,
            num_warps=num_warps_rec,
        )


def _mkldnn_rnn_layer_forward(
    input,
    w_ih,
    w_hh,
    b_ih,
    b_hh,
    hx,
    cx,
    reverse,
    hidden_size,
    has_biases,
):
    """Launch the Triton LSTM kernel for a single unidirectional layer."""
    seq_len, batch_size, input_size = input.shape

    input = input.contiguous()
    w_ih = w_ih.contiguous()
    w_hh = w_hh.contiguous()
    hx = hx.contiguous()
    cx = cx.contiguous()

    if has_biases:
        b_ih = b_ih.contiguous()
        b_hh = b_hh.contiguous()
    else:
        # oneDNN always applies both bias vectors; emulate no-bias by zeros.
        b_ih = torch.zeros(4 * hidden_size, dtype=input.dtype, device=input.device)
        b_hh = torch.zeros(4 * hidden_size, dtype=input.dtype, device=input.device)

    output = torch.empty(
        (seq_len, batch_size, hidden_size), dtype=input.dtype, device=input.device
    )
    hy = torch.empty((batch_size, hidden_size), dtype=input.dtype, device=input.device)
    cy = torch.empty((batch_size, hidden_size), dtype=input.dtype, device=input.device)

    # Split path: the input-side projection is a pure batched GEMM over
    # (t, b), so it is hoisted out of the recurrence into its own tiled kernel
    # (tl.dot over >= 16-wide K blocks). Only meaningful for shapes wide enough
    # to amortise the extra launch; narrower ones keep the fused single kernel.
    if input_size >= 16 and hidden_size >= 16:
        _mkldnn_rnn_layer_forward_split(
            input,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            hx,
            cx,
            reverse,
            hidden_size,
            input_size,
            seq_len,
            batch_size,
            output,
            hy,
            cy,
        )
        return output, hy, cy

    BLOCK_H = triton.next_power_of_2(hidden_size)
    BLOCK_IN = triton.next_power_of_2(input_size)

    # gcu400 DSM budget: the compiler accounts every weight tile (at the load
    # dtype) plus every fp32 product temporary against the 917504B hardware
    # limit. The packed form (preloaded (BLOCK_H, BLOCK_IN) tiles + products)
    # is kept whenever it fits; otherwise the input-side reduction switches to
    # IN_CHUNK-wide tiles reused across a runtime chunk loop (SPLIT_IN). The
    # estimate below mirrors that accounting (calibrated on the packed kernel:
    # fp32 H=IN=128 predicts/observed 1069056B > 917504B).
    GCU400_DSM_BUDGET = 917504
    elem_bytes = input.element_size()
    packed_dsm = (
        4 * BLOCK_H * BLOCK_IN * elem_bytes
        + 4 * BLOCK_H * BLOCK_H * elem_bytes
        + 4 * BLOCK_H * BLOCK_IN * 4
        + 4 * BLOCK_H * BLOCK_H * 4
        + 32768
    )
    SPLIT_IN = packed_dsm > GCU400_DSM_BUDGET
    IN_CHUNK = min(64, BLOCK_IN)

    # Warp count scales with hidden width: wider gate vectors profit from more
    # warps, while narrow ones are launch-bound and prefer fewer.
    if hidden_size >= 64:
        num_warps = 8
    elif hidden_size >= 16:
        num_warps = 4
    else:
        num_warps = 2

    grid = (batch_size,)
    with runtime.torch_device_fn.device(input.device):
        launch_kwargs = {"num_warps": num_warps}
        if SPLIT_IN:
            # Keep the chunk loop single-buffered: software pipelining would
            # clone the chunk tiles per stage and push the peak back over the
            # DSM budget.
            launch_kwargs["num_stages"] = 1
        mkldnn_rnn_layer_forward_kernel[grid](
            input,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            hx,
            cx,
            output,
            hy,
            cy,
            seq_len,
            batch_size,
            input_size,
            hidden_size,
            input.stride(0),
            input.stride(1),
            input.stride(2),
            w_ih.stride(0),
            w_ih.stride(1),
            w_hh.stride(0),
            w_hh.stride(1),
            b_ih.stride(0),
            b_hh.stride(0),
            hx.stride(0),
            hx.stride(1),
            cx.stride(0),
            cx.stride(1),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            hy.stride(0),
            hy.stride(1),
            cy.stride(0),
            cy.stride(1),
            REVERSE=reverse,
            BLOCK_H=BLOCK_H,
            BLOCK_IN=BLOCK_IN,
            SPLIT_IN=SPLIT_IN,
            IN_CHUNK=IN_CHUNK,
            **launch_kwargs,
        )

    return output, hy, cy


class MkldnnRnnLayerFunction(torch.autograd.Function):
    """Autograd for a single-layer unidirectional LSTM (oneDNN mkldnn_rnn_layer).

    Forward  → Triton kernel (fast).
    Backward → recompute the forward in native PyTorch, then let autograd
               differentiate it. The Triton kernel is opaque to autograd, so
               the graph is reconstructed from native ops for the backward.
    """

    @staticmethod
    def forward(
        ctx,
        input,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        hx,
        cx,
        reverse,
        hidden_size,
        has_biases,
    ):
        logger.debug("GEMS_ENFLAME_GCU400 MKLDNN_RNN_LAYER_FUNCTION_FORWARD")

        output, hy, cy = _mkldnn_rnn_layer_forward(
            input,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            hx,
            cx,
            reverse,
            hidden_size,
            has_biases,
        )

        ctx.save_for_backward(input, w_ih, w_hh, b_ih, b_hh, hx, cx)
        ctx.reverse = reverse
        ctx.hidden_size = hidden_size
        ctx.has_biases = has_biases

        # workspace is an opaque oneDNN buffer only consumed by the (unsupported)
        # mkldnn_rnn_layer_backward; expose an empty placeholder to satisfy the
        # 4-tensor schema.
        workspace = torch.empty(0, dtype=input.dtype, device=input.device)
        return output, hy, cy, workspace

    @staticmethod
    def backward(ctx, grad_output, grad_hy, grad_cy, grad_workspace):
        logger.debug("GEMS_ENFLAME_GCU400 MKLDNN_RNN_LAYER_FUNCTION_BACKWARD")

        input, w_ih, w_hh, b_ih, b_hh, hx, cx = ctx.saved_tensors
        reverse = ctx.reverse
        has_biases = ctx.has_biases

        seq_len = input.shape[0]

        # The recompute must stay inside the autograd graph: the FlagGems Triton
        # ops launch raw kernels and return tensors without ``grad_fn``, which
        # made ``torch.autograd.grad`` below raise "element 0 of tensors does
        # not require grad". Use the aten equivalents (differentiable on this
        # device) for the backward-only recompute; the forward path keeps the
        # Triton kernels.
        with torch.enable_grad():
            h = hx.clone()
            c = cx.clone()
            outputs = []
            steps = range(seq_len - 1, -1, -1) if reverse else range(seq_len)
            for t_idx in steps:
                xt = input[t_idx]
                gates = (
                    torch.addmm(b_ih, xt, w_ih.t())
                    if has_biases
                    else torch.mm(xt, w_ih.t())
                )
                gates = gates + (
                    torch.addmm(b_hh, h, w_hh.t())
                    if has_biases
                    else torch.mm(h, w_hh.t())
                )
                i_g, f_g, g_g, o_g = gates.chunk(4, dim=1)
                i_g = torch.sigmoid(i_g)
                f_g = torch.sigmoid(f_g)
                g_g = torch.tanh(g_g)
                o_g = torch.sigmoid(o_g)
                c = f_g * c + i_g * g_g
                h = o_g * torch.tanh(c)
                outputs.append(h)

            if reverse:
                outputs = outputs[::-1]
            output_native = torch.stack(outputs, dim=0)
            hy_native = h
            cy_native = c

            inputs = [input, w_ih, w_hh, hx, cx]
            if has_biases:
                inputs += [b_ih, b_hh]

            grads = torch.autograd.grad(
                outputs=[output_native, hy_native, cy_native],
                inputs=inputs,
                grad_outputs=[
                    grad_output.reshape(output_native.shape),
                    grad_hy.reshape(hy_native.shape),
                    grad_cy.reshape(cy_native.shape),
                ],
                retain_graph=False,
                allow_unused=True,
            )

        grad_input = grads[0]
        grad_w_ih = grads[1]
        grad_w_hh = grads[2]
        grad_hx = grads[3]
        grad_cx = grads[4]
        if has_biases:
            grad_b_ih = grads[5]
            grad_b_hh = grads[6]
        else:
            grad_b_ih = None
            grad_b_hh = None

        return (
            grad_input,
            grad_w_ih,
            grad_w_hh,
            grad_b_ih,
            grad_b_hh,
            grad_hx,
            grad_cx,
            None,  # reverse
            None,  # hidden_size
            None,  # has_biases
        )


def mkldnn_rnn_layer(
    input,
    weight0,
    weight1,
    weight2,
    weight3,
    hx_,
    cx_,
    reverse,
    batch_sizes,
    mode,
    hidden_size,
    num_layers,
    has_biases,
    bidirectional,
    batch_first,
    train,
):
    """Single-layer unidirectional LSTM layer (oneDNN mkldnn_rnn_layer, mode=2).

    Mirrors ``torch.mkldnn_rnn_layer``: ``weight0/weight1`` are the input- and
    hidden-to-hidden weights ``(4H, input)`` / ``(4H, H)`` and ``weight2/weight3``
    the corresponding biases ``(4H,)``. Returns ``(output, hy, cy, workspace)``;
    the oneDNN ``workspace`` is opaque and only consumed by the backward pass, so
    an empty placeholder is returned. Multi-layer, bidirectional, packed
    (``batch_sizes``), ``batch_first`` and non-LSTM ``mode`` all raise
    ``NotImplementedError``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 MKLDNN_RNN_LAYER")

    if mode != 2:
        raise NotImplementedError("GEMS MKLDNN_RNN_LAYER only supports LSTM (mode=2)")
    if num_layers != 1 or bidirectional:
        raise NotImplementedError(
            "GEMS MKLDNN_RNN_LAYER only supports single-layer unidirectional"
        )
    if batch_first:
        raise NotImplementedError(
            "GEMS MKLDNN_RNN_LAYER only supports batch_first=False (T, N, *) layout"
        )
    if batch_sizes is not None and len(batch_sizes) > 0:
        raise NotImplementedError(
            "GEMS MKLDNN_RNN_LAYER does not support packed sequences (batch_sizes)"
        )

    # ``train`` is part of the 16-arg aten schema but does not change the result
    # here: a single-layer LSTM has no dropout, so the forward output is
    # train-independent, and backward is supplied by MkldnnRnnLayerFunction
    # rather than a oneDNN train-mode reserve/workspace.
    del train

    return MkldnnRnnLayerFunction.apply(
        input,
        weight0,
        weight1,
        weight2,
        weight3,
        hx_,
        cx_,
        reverse,
        hidden_size,
        has_biases,
    )


# ---------------------------------------------------------------------------
# Generic-module rebinding (bench / direct-import routing)
#
# SpecOpRegistrar only replaces the top-level ``flag_gems.mkldnn_rnn_layer``
# entry. ``flag_gems.ops.mkldnn_rnn_layer`` (the ops-package attribute, used by
# the benchmark) and ``from flag_gems.ops.mkldnn_rnn_layer import
# mkldnn_rnn_layer`` (used by the direct-wrapper tests) keep resolving to the
# generic implementation, which makes vendor-side fixes invisible to them.
# Rebind both to this copy, mirroring the std_mean (submodule) and div
# (package) precedents. The generic module is always loaded first
# (``flag_gems/__init__`` imports it before registering the backend), so the
# lookups below run after it exists; when it is absent the rebinding is a
# no-op and behaviour is unchanged.
_generic_mkldnn_rnn_module = sys.modules.get("flag_gems.ops.mkldnn_rnn_layer")
if (
    _generic_mkldnn_rnn_module is not None
    and _generic_mkldnn_rnn_module is not sys.modules.get(__name__)
):
    _generic_mkldnn_rnn_module.mkldnn_rnn_layer = mkldnn_rnn_layer

_generic_ops_package = sys.modules.get("flag_gems.ops")
if _generic_ops_package is not None:
    _generic_ops_package.mkldnn_rnn_layer = mkldnn_rnn_layer
