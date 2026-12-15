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

"""Single-step LSTM cell (``aten::lstm_cell``) in Triton.

    gates     = linear(input, w_ih, b_ih) + linear(hx[0], w_hh, b_hh)
    i, f, g, o = gates.chunk(4, dim=1)
    cy        = sigmoid(f) * hx[1] + sigmoid(i) * tanh(g)
    hy        = sigmoid(o) * tanh(cy)

ATen runs the two ``linear`` calls and then ``_thnn_fused_lstm_cell``, so both
``(batch, 4 * hidden)`` gate matrices plus a workspace tensor are materialized
in global memory.  Here one program computes all eight gate slices for its
``(BLOCK_B, BLOCK_H)`` output tile in registers: the four slices of a linear
share the same activation operand tile, so each reduced GEMM reads ``input`` /
``hx[0]`` once and only the weight tiles differ.  Only ``hy`` and ``cy`` are
written, and the backward workspace is never built.

The arithmetic reproduces ATen's rounding boundaries rather than being more
accurate than ATen, which is what the accuracy tests compare against.  ATen
calls ``matmul`` without the bias and hands both bias vectors to the fused
kernel, so each GEMM rounds to the input dtype on its own and the biases are
then added in accumulator precision with no rounding in between.  The gate
chain runs in that same precision and only the two stores round.  Accumulation
is fp32, or fp64 for double input, so for fp32 and fp64 the whole path is exact
in the input precision.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import tl_extra_shim
from flag_gems.utils.libentry import libentry

logger = logging.getLogger(__name__)

_tanh = tl_extra_shim.tanh


@triton.jit
def _round(value, ROUND_DTYPE: tl.constexpr, ACC_DTYPE: tl.constexpr):
    """Round an accumulator through the input dtype, as an eager op would."""
    if ROUND_DTYPE == ACC_DTYPE:
        return value
    else:
        return value.to(ROUND_DTYPE).to(ACC_DTYPE)


@triton.jit
def _gate_dots(acc_i, acc_f, acc_g, acc_o, a, wi, wf, wg, wo, ACC_DTYPE: tl.constexpr):
    """Add the four gate contractions of one k tile onto the accumulators."""
    acc_i = tl.dot(a, wi, acc_i, input_precision="ieee", out_dtype=ACC_DTYPE)
    acc_f = tl.dot(a, wf, acc_f, input_precision="ieee", out_dtype=ACC_DTYPE)
    acc_g = tl.dot(a, wg, acc_g, input_precision="ieee", out_dtype=ACC_DTYPE)
    acc_o = tl.dot(a, wo, acc_o, input_precision="ieee", out_dtype=ACC_DTYPE)
    return acc_i, acc_f, acc_g, acc_o


@triton.jit
def _zero_k_columns(tile, k_mask):
    """Zero the rejected k columns of an activation tile.

    ``tl.load(..., mask=..., other=0.0)`` does not reliably zero the lanes its
    mask rejects on this backend: a rejected lane keeps whatever the address
    arithmetic touched (past the end of the tensor, or memory left behind by an
    earlier allocation). On the k axis such junk is multiplied by a weight and
    summed into the *valid* output elements of the tile, which is how a f16
    ``(3, 129, 65)`` cell intermittently produced NaN in its last hidden column.
    An explicit select in registers removes the dependency on ``other``.
    """
    return tl.where(k_mask[None, :], tile, tl.zeros_like(tile))


@triton.jit
def _zero_k_rows(tile, k_mask):
    """Zero the rejected k rows of a weight tile, see ``_zero_k_columns``."""
    return tl.where(k_mask[:, None], tile, tl.zeros_like(tile))


@libentry()
@triton.jit
def _lstm_cell_kernel(
    x_ptr,
    h_ptr,
    c_ptr,
    w_ih_ptr,
    w_hh_ptr,
    b_ih_ptr,
    b_hh_ptr,
    hy_ptr,
    cy_ptr,
    B,
    I,
    H,
    s_xb,
    s_xk,
    s_hb,
    s_hk,
    s_cb,
    s_ck,
    s_wi_n,
    s_wi_k,
    s_wh_n,
    s_wh_k,
    s_ob,
    s_on,
    HAS_BIH: tl.constexpr,
    HAS_BHH: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    ROUND_DTYPE: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offs_b = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_n = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    b_mask = offs_b < B
    n_mask = offs_n < H

    # Gate order in the packed weight / bias layout is input, forget, cell,
    # output.
    row_i = offs_n
    row_f = offs_n + H
    row_g = offs_n + 2 * H
    row_o = offs_n + 3 * H

    acc_i = tl.zeros((BLOCK_B, BLOCK_H), dtype=ACC_DTYPE)
    acc_f = tl.zeros((BLOCK_B, BLOCK_H), dtype=ACC_DTYPE)
    acc_g = tl.zeros((BLOCK_B, BLOCK_H), dtype=ACC_DTYPE)
    acc_o = tl.zeros((BLOCK_B, BLOCK_H), dtype=ACC_DTYPE)

    # ---- linear(input, w_ih, b_ih) ---------------------------------------
    # A whole k tile has every k lane valid, so its junk can only land on the
    # output rows or columns that the store masks off and the fast masked load
    # is kept; only the remainder is forced to an exact zero on the k axis.
    k_full_end = (I // BLOCK_K) * BLOCK_K
    for k0 in range(0, k_full_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        w_off = offs_k[:, None] * s_wi_k
        x = tl.load(
            x_ptr + offs_b[:, None] * s_xb + offs_k[None, :] * s_xk,
            mask=b_mask[:, None],
            other=0.0,
        )
        wi = tl.load(
            w_ih_ptr + row_i[None, :] * s_wi_n + w_off, mask=n_mask[None, :], other=0.0
        )
        wf = tl.load(
            w_ih_ptr + row_f[None, :] * s_wi_n + w_off, mask=n_mask[None, :], other=0.0
        )
        wg = tl.load(
            w_ih_ptr + row_g[None, :] * s_wi_n + w_off, mask=n_mask[None, :], other=0.0
        )
        wo = tl.load(
            w_ih_ptr + row_o[None, :] * s_wi_n + w_off, mask=n_mask[None, :], other=0.0
        )
        acc_i, acc_f, acc_g, acc_o = _gate_dots(
            acc_i, acc_f, acc_g, acc_o, x, wi, wf, wg, wo, ACC_DTYPE
        )
    if k_full_end < I:
        offs_k = k_full_end + tl.arange(0, BLOCK_K)
        k_mask = offs_k < I
        w_off = offs_k[:, None] * s_wi_k
        w_mask = k_mask[:, None] & n_mask[None, :]
        x = tl.load(
            x_ptr + offs_b[:, None] * s_xb + offs_k[None, :] * s_xk,
            mask=b_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        x = _zero_k_columns(x, k_mask)
        wi = _zero_k_rows(
            tl.load(w_ih_ptr + row_i[None, :] * s_wi_n + w_off, mask=w_mask, other=0.0),
            k_mask,
        )
        wf = _zero_k_rows(
            tl.load(w_ih_ptr + row_f[None, :] * s_wi_n + w_off, mask=w_mask, other=0.0),
            k_mask,
        )
        wg = _zero_k_rows(
            tl.load(w_ih_ptr + row_g[None, :] * s_wi_n + w_off, mask=w_mask, other=0.0),
            k_mask,
        )
        wo = _zero_k_rows(
            tl.load(w_ih_ptr + row_o[None, :] * s_wi_n + w_off, mask=w_mask, other=0.0),
            k_mask,
        )
        acc_i, acc_f, acc_g, acc_o = _gate_dots(
            acc_i, acc_f, acc_g, acc_o, x, wi, wf, wg, wo, ACC_DTYPE
        )
    gate_i = _round(acc_i, ROUND_DTYPE, ACC_DTYPE)
    gate_f = _round(acc_f, ROUND_DTYPE, ACC_DTYPE)
    gate_g = _round(acc_g, ROUND_DTYPE, ACC_DTYPE)
    gate_o = _round(acc_o, ROUND_DTYPE, ACC_DTYPE)

    # ---- linear(hx[0], w_hh, b_hh) ---------------------------------------
    acc_i = tl.zeros((BLOCK_B, BLOCK_H), dtype=ACC_DTYPE)
    acc_f = tl.zeros((BLOCK_B, BLOCK_H), dtype=ACC_DTYPE)
    acc_g = tl.zeros((BLOCK_B, BLOCK_H), dtype=ACC_DTYPE)
    acc_o = tl.zeros((BLOCK_B, BLOCK_H), dtype=ACC_DTYPE)
    k_full_end = (H // BLOCK_K) * BLOCK_K
    for k0 in range(0, k_full_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        w_off = offs_k[:, None] * s_wh_k
        hx = tl.load(
            h_ptr + offs_b[:, None] * s_hb + offs_k[None, :] * s_hk,
            mask=b_mask[:, None],
            other=0.0,
        )
        wi = tl.load(
            w_hh_ptr + row_i[None, :] * s_wh_n + w_off, mask=n_mask[None, :], other=0.0
        )
        wf = tl.load(
            w_hh_ptr + row_f[None, :] * s_wh_n + w_off, mask=n_mask[None, :], other=0.0
        )
        wg = tl.load(
            w_hh_ptr + row_g[None, :] * s_wh_n + w_off, mask=n_mask[None, :], other=0.0
        )
        wo = tl.load(
            w_hh_ptr + row_o[None, :] * s_wh_n + w_off, mask=n_mask[None, :], other=0.0
        )
        acc_i, acc_f, acc_g, acc_o = _gate_dots(
            acc_i, acc_f, acc_g, acc_o, hx, wi, wf, wg, wo, ACC_DTYPE
        )
    if k_full_end < H:
        offs_k = k_full_end + tl.arange(0, BLOCK_K)
        k_mask = offs_k < H
        w_off = offs_k[:, None] * s_wh_k
        w_mask = k_mask[:, None] & n_mask[None, :]
        hx = tl.load(
            h_ptr + offs_b[:, None] * s_hb + offs_k[None, :] * s_hk,
            mask=b_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        hx = _zero_k_columns(hx, k_mask)
        wi = _zero_k_rows(
            tl.load(w_hh_ptr + row_i[None, :] * s_wh_n + w_off, mask=w_mask, other=0.0),
            k_mask,
        )
        wf = _zero_k_rows(
            tl.load(w_hh_ptr + row_f[None, :] * s_wh_n + w_off, mask=w_mask, other=0.0),
            k_mask,
        )
        wg = _zero_k_rows(
            tl.load(w_hh_ptr + row_g[None, :] * s_wh_n + w_off, mask=w_mask, other=0.0),
            k_mask,
        )
        wo = _zero_k_rows(
            tl.load(w_hh_ptr + row_o[None, :] * s_wh_n + w_off, mask=w_mask, other=0.0),
            k_mask,
        )
        acc_i, acc_f, acc_g, acc_o = _gate_dots(
            acc_i, acc_f, acc_g, acc_o, hx, wi, wf, wg, wo, ACC_DTYPE
        )
    gate_i += _round(acc_i, ROUND_DTYPE, ACC_DTYPE)
    gate_f += _round(acc_f, ROUND_DTYPE, ACC_DTYPE)
    gate_g += _round(acc_g, ROUND_DTYPE, ACC_DTYPE)
    gate_o += _round(acc_o, ROUND_DTYPE, ACC_DTYPE)

    # The fused ATen kernel adds both biases to the two rounded gate matrices in
    # accumulator precision, so there is no rounding between the adds.
    if HAS_BIH:
        gate_i += tl.load(b_ih_ptr + row_i, mask=n_mask, other=0.0).to(ACC_DTYPE)[
            None, :
        ]
        gate_f += tl.load(b_ih_ptr + row_f, mask=n_mask, other=0.0).to(ACC_DTYPE)[
            None, :
        ]
        gate_g += tl.load(b_ih_ptr + row_g, mask=n_mask, other=0.0).to(ACC_DTYPE)[
            None, :
        ]
        gate_o += tl.load(b_ih_ptr + row_o, mask=n_mask, other=0.0).to(ACC_DTYPE)[
            None, :
        ]
    if HAS_BHH:
        gate_i += tl.load(b_hh_ptr + row_i, mask=n_mask, other=0.0).to(ACC_DTYPE)[
            None, :
        ]
        gate_f += tl.load(b_hh_ptr + row_f, mask=n_mask, other=0.0).to(ACC_DTYPE)[
            None, :
        ]
        gate_g += tl.load(b_hh_ptr + row_g, mask=n_mask, other=0.0).to(ACC_DTYPE)[
            None, :
        ]
        gate_o += tl.load(b_hh_ptr + row_o, mask=n_mask, other=0.0).to(ACC_DTYPE)[
            None, :
        ]

    c_prev = tl.load(
        c_ptr + offs_b[:, None] * s_cb + offs_n[None, :] * s_ck,
        mask=b_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(ACC_DTYPE)

    cy = tl.sigmoid(gate_f) * c_prev + tl.sigmoid(gate_i) * _tanh(gate_g)
    hy = tl.sigmoid(gate_o) * _tanh(cy)

    out_mask = b_mask[:, None] & n_mask[None, :]
    out_off = offs_b[:, None] * s_ob + offs_n[None, :] * s_on
    tl.store(hy_ptr + out_off, hy.to(hy_ptr.dtype.element_ty), mask=out_mask)
    tl.store(cy_ptr + out_off, cy.to(cy_ptr.dtype.element_ty), mask=out_mask)


def _block(value, limit):
    """Smallest power of two at least ``value``, clamped to [16, limit].

    16 is ``tl.dot``'s minimum tile extent. The upper clamps are per-axis: the
    batch and hidden clamps keep the four gate accumulators of one program
    inside the register/DSM budget while still giving a wide layer enough work
    per program. The previous clamps were ``(16, 32)``, i.e. a 16x32 tile, so
    every core case ran with at most 512 accumulator elements per program.
    Sweeping tiles on the core cases (bit-identical output, ``err=0``) gives
    ``(32, 64)``: ``(batch=128, hidden=512)`` 0.4105 -> 0.0768 ms (5.3x) and
    ``(batch=64, hidden=256)`` 0.0806 -> 0.0395 ms (2.0x). ``(64, 128)`` is
    faster on the widest case in a quiet run but loses on the narrower ones and
    is far more sensitive to whatever else is resident on the device, so the
    clamps stop at ``(32, 64)``.
    """
    return max(16, min(limit, triton.next_power_of_2(max(int(value), 1))))


def _check_cell_args(name, input, hx, w_ih, w_hh, b_ih, b_hh, gates):
    """Reproduce the ATen shape/dtype contract for a single RNN cell.

    Without these checks a malformed call flows into the kernel and produces a
    finite but meaningless result where ATen raises.
    """
    if input.dim() < 2:
        # ATen reads ``input.size(1)`` before any explicit check.
        raise IndexError(
            "Dimension out of range (expected to be in range of [-1, 0], but got 1)"
        )
    if input.dim() > 2 or input.shape[1] != w_ih.shape[1]:
        raise RuntimeError(
            "input has inconsistent input_size: got %d expected %d"
            % (input.shape[1], w_ih.shape[1])
        )
    if hx.shape[0] != input.shape[0]:
        raise RuntimeError(
            "Input batch size %d doesn't match hidden0 batch size %d"
            % (input.shape[0], hx.shape[0])
        )
    if hx.dim() != 2:
        raise RuntimeError("hidden0 is expected to be 2-D, got %d-D instead" % hx.dim())
    if hx.shape[1] != w_hh.shape[1]:
        raise RuntimeError(
            "hidden0 has inconsistent hidden_size: got %d, expected %d"
            % (hx.shape[1], w_hh.shape[1])
        )
    hidden_size = w_hh.shape[1]
    if w_ih.shape[0] != gates * hidden_size or w_hh.shape[0] != gates * hidden_size:
        raise RuntimeError(
            "%s: expected weight matrices with %d rows, got w_ih with %d and "
            "w_hh with %d" % (name, gates * hidden_size, w_ih.shape[0], w_hh.shape[0])
        )
    for label, bias in (("b_ih", b_ih), ("b_hh", b_hh)):
        if bias is None:
            continue
        if bias.dim() != 1 or bias.shape[0] != gates * hidden_size:
            raise RuntimeError(
                "Expected tensor for argument '%s' to have %d elements; but it "
                "actually has %d elements" % (label, gates * hidden_size, bias.numel())
            )
    for label, tensor in (
        ("hx", hx),
        ("w_ih", w_ih),
        ("w_hh", w_hh),
        ("b_ih", b_ih),
        ("b_hh", b_hh),
    ):
        if tensor is not None and tensor.dtype != input.dtype:
            raise RuntimeError(
                "expected %s and %s to have the same dtype, but got: %s != %s"
                % ("input", label, input.dtype, tensor.dtype)
            )
    if input.is_complex():
        raise RuntimeError('"%s" not implemented for complex dtypes' % name)


_ACC_DTYPE = {
    torch.float16: tl.float32,
    torch.bfloat16: tl.float32,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}
_ROUND_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}


def lstm_cell(input, hx, w_ih, w_hh, b_ih=None, b_hh=None):
    """Single LSTM cell step.

    Args:
        input: Input of shape ``(batch, input_size)``.
        hx: Two-element sequence holding the hidden and cell state, each of
            shape ``(batch, hidden_size)``.
        w_ih: Input-hidden weights of shape ``(4 * hidden_size, input_size)``.
        w_hh: Hidden-hidden weights of shape ``(4 * hidden_size, hidden_size)``.
        b_ih: Optional input-hidden bias of shape ``(4 * hidden_size,)``.
        b_hh: Optional hidden-hidden bias of shape ``(4 * hidden_size,)``.

    Returns:
        A ``(hy, cy)`` tuple, each of shape ``(batch, hidden_size)``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 LSTM_CELL")
    if len(hx) != 2:
        raise RuntimeError("lstm_cell expects two hidden states")
    h_prev, c_prev = hx[0], hx[1]
    _check_cell_args("lstm_cell", input, h_prev, w_ih, w_hh, b_ih, b_hh, 4)
    if c_prev.dim() != 2 or c_prev.shape[0] != input.shape[0]:
        raise RuntimeError(
            "Input batch size %d doesn't match hidden1 batch size %d"
            % (input.shape[0], c_prev.shape[0])
        )
    if c_prev.shape[1] != w_hh.shape[1]:
        raise RuntimeError(
            "hidden1 has inconsistent hidden_size: got %d, expected %d"
            % (c_prev.shape[1], w_hh.shape[1])
        )

    batch, input_size = input.shape
    hidden_size = w_hh.shape[1]
    hy = torch.empty((batch, hidden_size), dtype=input.dtype, device=input.device)
    cy = torch.empty((batch, hidden_size), dtype=input.dtype, device=input.device)
    if batch == 0 or hidden_size == 0:
        return hy, cy

    block_b = _block(batch, 32)
    block_h = _block(hidden_size, 64)
    block_k = _block(max(input_size, hidden_size), 64)

    _lstm_cell_kernel[(triton.cdiv(batch, block_b), triton.cdiv(hidden_size, block_h))](
        input,
        h_prev,
        c_prev,
        w_ih,
        w_hh,
        b_ih if b_ih is not None else input,
        b_hh if b_hh is not None else input,
        hy,
        cy,
        batch,
        input_size,
        hidden_size,
        input.stride(0),
        input.stride(1),
        h_prev.stride(0),
        h_prev.stride(1),
        c_prev.stride(0),
        c_prev.stride(1),
        w_ih.stride(0),
        w_ih.stride(1),
        w_hh.stride(0),
        w_hh.stride(1),
        hy.stride(0),
        hy.stride(1),
        HAS_BIH=b_ih is not None,
        HAS_BHH=b_hh is not None,
        ACC_DTYPE=_ACC_DTYPE[input.dtype],
        ROUND_DTYPE=_ROUND_DTYPE[input.dtype],
        BLOCK_B=block_b,
        BLOCK_H=block_h,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    return hy, cy
