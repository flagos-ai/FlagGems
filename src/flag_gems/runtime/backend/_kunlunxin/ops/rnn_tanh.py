# Copyright 2026 The FlagOS Contributors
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

"""Triton implementation of ``aten::rnn_tanh.input`` for kunlunxin.

The shared implementation selects a fused per-state kernel that keeps the
hidden tile in registers across the timestep loop; that form does not lower on
this backend, and its activation goes through the libdevice extern.  This
implementation follows the shape that does compile here:

* the input projection ``x_t @ W_ih^T`` is one fully parallel launch over all
  ``(timestep, batch)`` rows, with the bias applied by a separate rounded pass;
* the recurrence is one launch per timestep, with the hidden state handed over
  through small global buffers so no tile is carried by a loop;
* the reduced tiles are kept at most 128 wide, which is the largest reduction
  tile that compiles here;
* every projection, the bias add, their sum and the activation are rounded
  through the input dtype exactly as the eager cell does;
* ``tanh`` is evaluated as ``1 - 2 / (exp(2 z) + 1)``, which saturates
  correctly for both tails.

Non power-of-two widths are computed through a zero-padded power-of-two
representation: all compute kernels stay mask free, and narrow copies move the
real columns in and out.  ``T``/``N`` are the sequence length and batch size and
``S`` is the per-state hidden size.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.rnn_tanh_cell import _ACC_DTYPE, _ROUND_DTYPE
from flag_gems.utils.random_utils import philox_backend_seed_offset

logger = logging.getLogger(__name__)

_TILE_CAP = 128  # largest reduction tile edge that compiles
_ACT_BLOCK = 1024


# --------------------------------------------------------------------------- #
# elementwise helpers
# --------------------------------------------------------------------------- #
@triton.jit
def _tanh(z):
    # tanh(z) = 1 - 2 / (exp(2z) + 1); both tails saturate correctly.
    return 1.0 - 2.0 / (tl.exp(2.0 * z) + 1.0)


@triton.jit
def _round(value, ROUND_DTYPE: tl.constexpr, ACC_DTYPE: tl.constexpr):
    """Round an accumulator through the input dtype, as the eager cell does."""
    if ROUND_DTYPE == ACC_DTYPE:
        return value
    return value.to(ROUND_DTYPE).to(ACC_DTYPE)


# mask-aware load/store helpers (fp32 compute, storage-dtype stores)
# --------------------------------------------------------------------------- #
@triton.jit
def _ld1(ptr, mask, USE: tl.constexpr):
    if USE:
        v = tl.load(ptr, mask=mask, other=0.0)
    else:
        v = tl.load(ptr)
    return v.to(tl.float32)


@triton.jit
def _ld2(ptr, mask, USE: tl.constexpr):
    if USE:
        v = tl.load(ptr, mask=mask, other=0.0)
    else:
        v = tl.load(ptr)
    return v.to(tl.float32)


@triton.jit
def _st1(ptr, val, mask, USE: tl.constexpr):
    if USE:
        tl.store(ptr, val.to(ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(ptr, val.to(ptr.dtype.element_ty))


# --------------------------------------------------------------------------- #
# copies (a single masked launch each; the backend miscomputes the column
# offset when the same copy kernel is re-launched for successive column chunks)
# --------------------------------------------------------------------------- #
@triton.jit
def _copy2d_kernel(
    src,
    dst,
    st_sr: tl.constexpr,
    st_sc: tl.constexpr,
    st_dr: tl.constexpr,
    st_dc: tl.constexpr,
    C: tl.constexpr,
    BC: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.arange(0, BC)
    m = c < tl.full([BC], C, tl.int32)
    v = tl.load(src + r * st_sr + c * st_sc, mask=m, other=0)
    tl.store(dst + r * st_dr + c * st_dc, v.to(dst.dtype.element_ty), mask=m)


@triton.jit
def _copy3d_kernel(
    src,
    dst,
    st_st: tl.constexpr,
    st_sn: tl.constexpr,
    st_sh: tl.constexpr,
    st_dt: tl.constexpr,
    st_dn: tl.constexpr,
    st_dh: tl.constexpr,
    C: tl.constexpr,
    BC: tl.constexpr,
):
    t = tl.program_id(0)
    n = tl.program_id(1)
    c = tl.arange(0, BC)
    m = c < tl.full([BC], C, tl.int32)
    v = tl.load(src + t * st_st + n * st_sn + c * st_sh, mask=m, other=0)
    tl.store(
        dst + t * st_dt + n * st_dn + c * st_dh, v.to(dst.dtype.element_ty), mask=m
    )


# --------------------------------------------------------------------------- #
# 1) input projection: pre[t, n, o] = x[t, n, :] @ W_ih^T + b_ih
# --------------------------------------------------------------------------- #
@triton.jit
def _bias_kernel(
    buf_ptr,
    b_ptr,
    n_elements,
    H: tl.constexpr,
    st_bih,
    ACC_DTYPE: tl.constexpr,
    ROUND_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    o = offsets % H
    v = tl.load(buf_ptr + offsets, mask=mask, other=0.0).to(ACC_DTYPE)
    bias = tl.load(b_ptr + o * st_bih, mask=mask, other=0.0).to(ACC_DTYPE)
    v = _round(v + bias, ROUND_DTYPE, ACC_DTYPE)
    tl.store(buf_ptr + offsets, v.to(buf_ptr.dtype.element_ty), mask=mask)


# --------------------------------------------------------------------------- #
# 2) one recurrence step: h_new = tanh(h @ W_hh^T + b_hh + pre[t])
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# 3) dropout between layers
# --------------------------------------------------------------------------- #
@triton.jit
def _dropout_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    p,
    seed,
    base_offset,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    v = tl.load(src_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    keep = tl.rand(seed, base_offset + offsets) > p
    v = tl.where(keep & mask, v / (1.0 - p), 0.0)
    tl.store(dst_ptr + offsets, v.to(dst_ptr.dtype.element_ty), mask=mask)


# --------------------------------------------------------------------------- #
# host side
# --------------------------------------------------------------------------- #
def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _tiles(n, cap):
    blk = min(_next_pow2(n), cap)
    nch = (n + blk - 1) // blk
    return blk, nch, nch * blk != n


def _copy_2d(src, dst, rows, cols, sstr, dstr):
    _copy2d_kernel[(rows,)](
        src,
        dst,
        sstr[0],
        sstr[1],
        dstr[0],
        dstr[1],
        C=cols,
        BC=_next_pow2(cols),
        num_warps=4,
    )


def _copy_3d(src, dst, T, N, C, sstr, dstr):
    _copy3d_kernel[(T, N)](
        src,
        dst,
        sstr[0],
        sstr[1],
        sstr[2],
        dstr[0],
        dstr[1],
        dstr[2],
        C=C,
        BC=_next_pow2(C),
        num_warps=4,
    )


def _params_unpack(params, has_biases, state_index):
    width = 4 if has_biases else 2
    base = state_index * width
    if has_biases:
        return params[base], params[base + 1], params[base + 2], params[base + 3]
    return params[base], params[base + 1], None, None


# --------------------------------------------------------------------------- #
# vector fallback for widths that need more than one reduction chunk.
# --------------------------------------------------------------------------- #
@triton.jit
def _proj_vec_kernel(
    x_ptr,
    w_ih_ptr,
    pre_ptr,
    N,
    I: tl.constexpr,
    H: tl.constexpr,
    st_xt,
    st_xn,
    st_xi,
    st_wh,
    st_wi,
    BLOCK_HC: tl.constexpr,
    BLOCK_KK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NCHK: tl.constexpr,
    PAD_HC: tl.constexpr,
    PAD_K: tl.constexpr,
):
    r0 = tl.program_id(0) * BLOCK_R
    pc = tl.program_id(1)

    o_off = pc * BLOCK_HC + tl.arange(0, BLOCK_HC)
    o_mask = o_off < tl.full([BLOCK_HC], H, tl.int32)
    k_off = tl.arange(0, BLOCK_KK)
    k_mask = k_off < tl.full([BLOCK_KK], I, tl.int32)

    wv = _ld2(
        w_ih_ptr + o_off[:, None] * st_wh + k_off[None, :] * st_wi,
        o_mask[:, None] & k_mask[None, :],
        PAD_HC or PAD_K,
    )
    for r in tl.static_range(0, BLOCK_R):
        tn = r0 + r
        t = tn // N
        n = tn % N
        xv = _ld1(x_ptr + t * st_xt + n * st_xn + k_off * st_xi, k_mask, PAD_K)
        acc = tl.sum(wv * xv[None, :], axis=1)
        # Accumulate the remaining input-feature chunks in fp32, matching the
        # recurrence's NCHK loop; the store rounds through the input dtype once.
        for j in tl.static_range(1, NCHK):
            kj = j * BLOCK_KK + tl.arange(0, BLOCK_KK)
            kj_mask = kj < tl.full([BLOCK_KK], I, tl.int32)
            kj_safe = tl.where(kj_mask, kj, 0)
            xj = _ld1(
                x_ptr + t * st_xt + n * st_xn + kj_safe * st_xi,
                kj_mask,
                PAD_K,
            )
            wj = _ld2(
                w_ih_ptr + o_off[:, None] * st_wh + kj_safe[None, :] * st_wi,
                o_mask[:, None] & kj_mask[None, :],
                PAD_HC or PAD_K,
            )
            acc += tl.sum(wj * xj[None, :], axis=1)
        _st1(pre_ptr + tn * H + o_off, acc, o_mask, PAD_HC)


@triton.jit
def _step_vec_kernel(
    pre_ptr,
    w_hh_ptr,
    b_hh_ptr,
    h_in_ptr,
    h_out_ptr,
    out_ptr,
    t_idx,
    N,
    H: tl.constexpr,
    st_ot,
    st_on,
    st_oh,
    OUT_OFF: tl.constexpr,
    st_hin_n,
    st_hin_h,
    st_hout_n,
    st_hout_h,
    st_wh,
    st_wi,
    st_bhh,
    HAS_BIAS: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    ROUND_DTYPE: tl.constexpr,
    BLOCK_HC: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NCHK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAD_HC: tl.constexpr,
    PAD_K: tl.constexpr,
):
    n0 = tl.program_id(0) * BLOCK_N
    c = tl.program_id(1)
    o_off = c * BLOCK_HC + tl.arange(0, BLOCK_HC)
    o_mask = o_off < tl.full([BLOCK_HC], H, tl.int32)
    k_off = tl.arange(0, BLOCK_K)
    k_mask = k_off < tl.full([BLOCK_K], H, tl.int32)
    # the weight tile and the combined bias depend on neither the timestep nor
    # the batch row: load them once per program
    w = _ld2(
        w_hh_ptr + o_off[:, None] * st_wh + k_off[None, :] * st_wi,
        o_mask[:, None] & k_mask[None, :],
        PAD_HC or PAD_K,
    )
    if HAS_BIAS:
        bias = _ld1(b_hh_ptr + o_off * st_bhh, o_mask, PAD_HC)
    else:
        bias = tl.zeros([BLOCK_HC], dtype=tl.float32)
    for r in tl.static_range(0, BLOCK_N):
        n = n0 + r
        h = _ld1(h_in_ptr + n * st_hin_n + k_off * st_hin_h, k_mask, PAD_K)
        acc = tl.sum(w * h[None, :], axis=1)
        for j in tl.static_range(1, NCHK):
            kj = j * BLOCK_K + tl.arange(0, BLOCK_K)
            kj_mask = kj < tl.full([BLOCK_K], H, tl.int32)
            hj = _ld1(h_in_ptr + n * st_hin_n + kj * st_hin_h, kj_mask, PAD_K)
            wj = _ld2(
                w_hh_ptr + o_off[:, None] * st_wh + kj[None, :] * st_wi,
                o_mask[:, None] & kj_mask[None, :],
                PAD_HC or PAD_K,
            )
            acc += tl.sum(wj * hj[None, :], axis=1)
        acc = _round(acc, ROUND_DTYPE, ACC_DTYPE)
        if HAS_BIAS:
            acc = _round(acc + bias, ROUND_DTYPE, ACC_DTYPE)
        p = _ld1(pre_ptr + t_idx * (N * H) + n * H + o_off, o_mask, PAD_HC)
        hn = _tanh(_round(acc + p, ROUND_DTYPE, ACC_DTYPE))
        _st1(
            out_ptr + t_idx * st_ot + n * st_on + OUT_OFF + o_off * st_oh,
            hn,
            o_mask,
            PAD_HC,
        )
        _st1(h_out_ptr + n * st_hout_n + o_off * st_hout_h, hn, o_mask, PAD_HC)


def _launch_projection(x, x_strides, input_size, hidden_size, w_ih, b_ih, pre, T, N):
    rows = T * N
    dtype = x.dtype
    phc, pnch, ppad_hc = _tiles(hidden_size, _TILE_CAP)
    pkk, pnchk, ppad_k = _tiles(input_size, _TILE_CAP)
    _proj_vec_kernel[(rows, pnch)](
        x,
        w_ih,
        pre,
        N,
        I=input_size,
        H=hidden_size,
        st_xt=x_strides[0],
        st_xn=x_strides[1],
        st_xi=x_strides[2],
        st_wh=w_ih.stride(0),
        st_wi=w_ih.stride(1),
        BLOCK_HC=phc,
        BLOCK_KK=pkk,
        BLOCK_R=1,
        NCHK=pnchk,
        PAD_HC=ppad_hc,
        PAD_K=ppad_k,
        num_warps=4,
    )
    if b_ih is not None:
        n_elements = rows * hidden_size
        _bias_kernel[(triton.cdiv(n_elements, _ACT_BLOCK),)](
            pre,
            b_ih,
            n_elements,
            H=hidden_size,
            st_bih=b_ih.stride(0),
            ACC_DTYPE=_ACC_DTYPE[dtype],
            ROUND_DTYPE=_ROUND_DTYPE[dtype],
            BLOCK=_ACT_BLOCK,
            num_warps=4,
        )


def _recurrence(
    pre,
    w_hh,
    b_hh,
    hx_in,
    hy_out,
    out,
    out_off,
    st_ot,
    st_on,
    hidden_size,
    T,
    N,
    reverse,
):
    has_bias = b_hh is not None
    b_hh_t = b_hh if has_bias else w_hh
    st_bhh = b_hh.stride(0) if has_bias else 0
    H = hidden_size
    dtype = out.dtype
    acc_dtype = _ACC_DTYPE[dtype]
    round_dtype = _ROUND_DTYPE[dtype]

    shc, snch, spad_hc = _tiles(H, _TILE_CAP)
    sk, snchk, spad_k = _tiles(H, _TILE_CAP)
    hbuf_a = torch.empty((N, H), dtype=dtype, device=out.device)
    hbuf_b = torch.empty((N, H), dtype=dtype, device=out.device)
    h_in = hx_in
    h_out = hbuf_a
    for s in range(T):
        t = s if not reverse else T - 1 - s
        last = s == T - 1
        dst = hy_out if last else h_out
        _step_vec_kernel[(N, snch)](
            pre,
            w_hh,
            b_hh_t,
            h_in,
            dst,
            out,
            t,
            N,
            H=H,
            st_ot=st_ot,
            st_on=st_on,
            st_oh=1,
            OUT_OFF=out_off,
            st_hin_n=h_in.stride(0),
            st_hin_h=h_in.stride(1),
            st_hout_n=dst.stride(0),
            st_hout_h=dst.stride(1),
            st_wh=w_hh.stride(0),
            st_wi=w_hh.stride(1),
            st_bhh=st_bhh,
            HAS_BIAS=has_bias,
            ACC_DTYPE=acc_dtype,
            ROUND_DTYPE=round_dtype,
            BLOCK_HC=shc,
            BLOCK_K=sk,
            NCHK=snchk,
            BLOCK_N=1,
            PAD_HC=spad_hc,
            PAD_K=spad_k,
            num_warps=4,
        )
        if not last:
            h_in = dst
            h_out = hbuf_b if dst is hbuf_a else hbuf_a


def _forward_state(
    x,
    x_strides,
    input_size,
    hidden_size,
    w_ih,
    w_hh,
    b_ih,
    b_hh,
    hx_in,
    hy_out,
    out,
    out_off,
    st_ot,
    st_on,
    T,
    N,
    reverse,
):
    """One layer/direction: writes its half of ``out`` and the final state."""
    dev = x.device
    dtype = x.dtype
    H = hidden_size
    Hp = _next_pow2(H)
    Ip = _next_pow2(input_size)
    if Hp == H and Ip == input_size:
        pre = torch.empty((T, N, H), dtype=dtype, device=dev)
        _launch_projection(x, x_strides, input_size, hidden_size, w_ih, b_ih, pre, T, N)
        _recurrence(
            pre,
            w_hh,
            b_hh,
            hx_in,
            hy_out,
            out,
            out_off,
            st_ot,
            st_on,
            H,
            T,
            N,
            reverse,
        )
        return

    # padded representation: mask-free compute tiles, narrow copies in/out
    w_ih_p = torch.zeros((Hp, Ip), dtype=w_ih.dtype, device=dev)
    _copy_2d(w_ih, w_ih_p, H, input_size, w_ih.stride(), w_ih_p.stride())
    w_hh_p = torch.zeros((Hp, Hp), dtype=w_hh.dtype, device=dev)
    _copy_2d(w_hh, w_hh_p, H, H, w_hh.stride(), w_hh_p.stride())
    if b_ih is not None:
        b_ih_p = torch.zeros((Hp,), dtype=b_ih.dtype, device=dev)
        _copy_2d(b_ih, b_ih_p, 1, H, (0, b_ih.stride(0)), (0, 1))
        b_hh_p = torch.zeros((Hp,), dtype=b_hh.dtype, device=dev)
        _copy_2d(b_hh, b_hh_p, 1, H, (0, b_hh.stride(0)), (0, 1))
    else:
        b_ih_p = b_hh_p = None
    hx_p = torch.zeros((N, Hp), dtype=hx_in.dtype, device=dev)
    _copy_2d(hx_in, hx_p, N, H, hx_in.stride(), (Hp, 1))
    hy_p = torch.empty((N, Hp), dtype=hy_out.dtype, device=dev)

    x_p = torch.zeros((T, N, Ip), dtype=dtype, device=dev)
    _copy_3d(x, x_p, T, N, input_size, x_strides, (N * Ip, Ip, 1))
    pre = torch.empty((T, N, Hp), dtype=dtype, device=dev)
    _launch_projection(x_p, (N * Ip, Ip, 1), Ip, Hp, w_ih_p, b_ih_p, pre, T, N)

    out_p = torch.empty((T, N, Hp), dtype=dtype, device=dev)
    _recurrence(
        pre,
        w_hh_p,
        b_hh_p,
        hx_p,
        hy_p,
        out_p,
        0,
        N * Hp,
        Hp,
        Hp,
        T,
        N,
        reverse,
    )
    out_view = out.narrow(2, out_off, H)
    _copy_3d(out_p, out_view, T, N, H, (N * Hp, Hp, 1), out_view.stride())
    _copy_2d(hy_p, hy_out, N, H, (Hp, 1), hy_out.stride())


def _dropout(x, p, seed, base_offset):
    total = x.numel()
    if p >= 1.0:
        return torch.zeros_like(x)
    out = torch.empty_like(x)
    _dropout_kernel[(triton.cdiv(total, _ACT_BLOCK),)](
        x, out, total, p, seed, base_offset, BLOCK=_ACT_BLOCK, num_warps=4
    )
    return out


def _dropout_rng(random_values, enabled):
    if not enabled:
        return 0, 0
    # tl.rand consumes one Philox counter for every offset supplied by the
    # kernels, so reserve the complete, non-overlapping counter range.
    return philox_backend_seed_offset(random_values)


def _validate(input, hx, params, has_biases, num_layers, dropout, bidirectional):
    if input.ndim != 3:
        raise RuntimeError(f"rnn_tanh: expected a 3-D input, got {input.ndim}-D")
    if hx.ndim != 3:
        raise RuntimeError(f"rnn_tanh: expected a 3-D hidden state, got {hx.ndim}-D")
    if num_layers <= 0:
        raise RuntimeError("rnn_tanh: num_layers must be greater than zero")
    if dropout < 0.0 or dropout > 1.0:
        raise RuntimeError("rnn_tanh: dropout must be in the range [0, 1]")
    directions = 2 if bidirectional else 1
    params_per_state = 4 if has_biases else 2
    expected_params = num_layers * directions * params_per_state
    if len(params) != expected_params:
        raise RuntimeError(
            f"rnn_tanh: expected {expected_params} parameters, got {len(params)}"
        )
    if hx.shape[0] != num_layers * directions:
        raise RuntimeError(
            "rnn_tanh: hidden state has an invalid first dimension: "
            f"expected {num_layers * directions}, got {hx.shape[0]}"
        )


def _forward(
    input,
    hx,
    params,
    has_biases,
    num_layers,
    dropout,
    train,
    bidirectional,
    batch_first,
):
    if batch_first:
        batch_size, seq_len = input.shape[:2]
        st_xt, st_xn = input.stride(1), input.stride(0)
    else:
        seq_len, batch_size = input.shape[:2]
        st_xt, st_xn = input.stride(0), input.stride(1)
    if seq_len == 0:
        raise RuntimeError("Expected sequence length to be larger than 0 in RNN")
    directions = 2 if bidirectional else 1
    hidden_size = hx.shape[2]
    feature_size = directions * hidden_size
    input_size = input.shape[2]
    dev = input.device
    dtype = input.dtype

    random_values = max(0, num_layers - 1) * seq_len * batch_size * feature_size
    dropout_seed, dropout_offset = _dropout_rng(
        random_values, train and dropout > 0.0 and num_layers > 1
    )

    hidden = torch.empty(
        (num_layers * directions, batch_size, hidden_size), dtype=dtype, device=dev
    )
    current = input
    current_strides = (st_xt, st_xn, input.stride(2))
    current_size = input_size
    layer_output = None
    for layer in range(num_layers):
        layer_output = torch.empty(
            (seq_len, batch_size, feature_size), dtype=dtype, device=dev
        )
        st_ot, st_on = layer_output.stride(0), layer_output.stride(1)
        for direction in range(directions):
            state_index = layer * directions + direction
            w_ih, w_hh, b_ih, b_hh = _params_unpack(params, has_biases, state_index)
            if has_biases and (b_ih is None or b_hh is None):
                b_ih = b_hh = None
            _forward_state(
                current,
                current_strides,
                current_size,
                hidden_size,
                w_ih,
                w_hh,
                b_ih,
                b_hh,
                hx[state_index],
                hidden[state_index],
                layer_output,
                direction * hidden_size,
                st_ot,
                st_on,
                seq_len,
                batch_size,
                direction == 1,
            )
        current = layer_output
        current_strides = layer_output.stride()
        current_size = feature_size
        if train and dropout > 0.0 and layer < num_layers - 1:
            layer_dropout_offset = (
                dropout_offset + layer * seq_len * batch_size * feature_size
            )
            current = _dropout(current, dropout, dropout_seed, layer_dropout_offset)

    if batch_first:
        output = torch.empty(
            (batch_size, seq_len, feature_size), dtype=dtype, device=dev
        )
        _copy_3d(
            layer_output,
            output,
            seq_len,
            batch_size,
            feature_size,
            layer_output.stride(),
            (output.stride(1), output.stride(0), output.stride(2)),
        )
    else:
        output = layer_output
    return output, hidden


class _RnnTanh(torch.autograd.Function):
    """Forward-only autograd boundary.

    The forward kernels are also used directly when no gradient is requested.
    A differentiable backward is not available for this backend; calling
    ``backward`` raises instead of returning silently wrong gradients.
    """

    @staticmethod
    def forward(
        ctx,
        input,
        hx,
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
        batch_first,
        *params,
    ):
        return _forward(
            input,
            hx,
            params,
            has_biases,
            num_layers,
            dropout,
            train,
            bidirectional,
            batch_first,
        )

    @staticmethod
    def backward(ctx, grad_output, grad_hidden):
        raise NotImplementedError(
            "kunlunxin rnn_tanh does not implement backward for this backend"
        )


def rnn_tanh(
    input,
    hx,
    params,
    has_biases,
    num_layers,
    dropout,
    train,
    bidirectional,
    batch_first,
):
    """Apply a multi-layer Elman RNN with a tanh activation."""
    logger.debug("GEMS_KUNLUNXIN RNN_TANH")
    params = tuple(params)
    _validate(input, hx, params, has_biases, num_layers, dropout, bidirectional)
    need_autograd = torch.is_grad_enabled() and (
        input.requires_grad
        or hx.requires_grad
        or any(isinstance(p, torch.Tensor) and p.requires_grad for p in params)
    )
    if need_autograd:
        return _RnnTanh.apply(
            input,
            hx,
            has_biases,
            num_layers,
            dropout,
            train,
            bidirectional,
            batch_first,
            *params,
        )
    return _forward(
        input,
        hx,
        params,
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
        batch_first,
    )


__all__ = ["rnn_tanh"]
