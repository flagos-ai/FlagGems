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

"""Kunlunxin (XPU) Triton implementation of ``aten::rnn_tanh.input``.

Computation form (multi-layer / bidirectional / batch_first / dropout composed
in Python from a single-direction recurrence):

    pre[t]  = x_t @ W_ih^T                          (parallel projection)
    h_t     = tanh(pre[t] + h_{t-1} @ W_hh^T + b)   (sequential recurrence)

Design notes for this backend:

* The generic implementation builds ``tl.dot`` tiles, which do not run reliably
  on this backend for these small tiles, and a runtime loop carrying a matrix
  tile does not lower either.  This file therefore uses **no** ``tl.dot``: the
  recurrence is kept in small global buffers and one kernel is launched per
  timestep, the same shape the in-tree ``rnn_relu`` kernel uses.
* ``tl.tanh`` is not available on this backend; ``tanh`` is computed from
  ``tl.exp``: ``tanh(x) = sign(x) * (1 - 2 / (exp(2|x|) + 1))``.
* Masked 2-D compute tiles are unreliable on this backend.  Every compute
  kernel therefore runs on power-of-two, mask-free tiles: non power-of-two
  ``input_size``/``hidden_size`` are zero-padded to the next power of two,
  compute stays mask free, and the real columns are copied in/out by
  single-launch masked 1-D copies.
* Reductions along axis 0 are not supported; every reduction reduces axis 1
  with the weight tile loaded as ``[output, reduction]``.

Autograd is not provided by this override (the generic backward also reaches
``tl.dot`` and cannot run here); only forward is implemented.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_TILE_CAP = 128  # largest tile edge that compiles on this backend


# --------------------------------------------------------------------------- #
# elementwise tanh helper
# --------------------------------------------------------------------------- #
@triton.jit
def _act(x):
    ax = tl.abs(x)
    e = tl.exp(2.0 * ax)
    r = 1.0 - 2.0 / (e + 1.0)
    return tl.where(x < 0.0, -r, r)


# --------------------------------------------------------------------------- #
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
# 1) input projection: pre[t, n, h] = x_t @ W_ih^T   (fully parallel)
# --------------------------------------------------------------------------- #
@triton.jit
def _proj_kernel(
    x_ptr,
    w_ih_ptr,
    pre_ptr,
    N,
    IN_DIM: tl.constexpr,
    H: tl.constexpr,
    st_xt,
    st_xn,
    st_xi,
    st_wh,
    st_wi,
    BLOCK_HC: tl.constexpr,
    BLOCK_KK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    PAD_HC: tl.constexpr,
    PAD_K: tl.constexpr,
):
    r0 = tl.program_id(0) * BLOCK_R
    pc = tl.program_id(1)

    o_off = pc * BLOCK_HC + tl.arange(0, BLOCK_HC)
    o_mask = o_off < tl.full([BLOCK_HC], H, tl.int32)
    k_off = tl.arange(0, BLOCK_KK)
    k_mask = k_off < tl.full([BLOCK_KK], IN_DIM, tl.int32)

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
        _st1(pre_ptr + tn * H + o_off, acc, o_mask, PAD_HC)


# --------------------------------------------------------------------------- #
# 2) one recurrence step: h_new = tanh(h @ W_hh^T + pre[t] + b_ih + b_hh)
# --------------------------------------------------------------------------- #
@triton.jit
def _step_kernel(
    pre_ptr,
    w_hh_ptr,
    b_ih_ptr,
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
    st_hin_n,
    st_hin_h,
    st_hout_n,
    st_hout_h,
    st_wh,
    st_wi,
    st_bih,
    st_bhh,
    HAS_BIAS: tl.constexpr,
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
    w = _ld2(
        w_hh_ptr + o_off[:, None] * st_wh + k_off[None, :] * st_wi,
        o_mask[:, None] & k_mask[None, :],
        PAD_HC or PAD_K,
    )
    if HAS_BIAS:
        bias = _ld1(b_ih_ptr + o_off * st_bih, o_mask, PAD_HC) + _ld1(
            b_hh_ptr + o_off * st_bhh, o_mask, PAD_HC
        )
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
        p = _ld1(pre_ptr + t_idx * (N * H) + n * H + o_off, o_mask, PAD_HC) + bias
        hn = _act(acc + p)
        _st1(out_ptr + t_idx * st_ot + n * st_on + o_off * st_oh, hn, o_mask, PAD_HC)
        _st1(h_out_ptr + n * st_hout_n + o_off * st_hout_h, hn, o_mask, PAD_HC)


# --------------------------------------------------------------------------- #
# 3) generic strided / time-flipping (t, n) copy (single masked launch)
# --------------------------------------------------------------------------- #
@triton.jit
def _copy3d_kernel(
    src,
    dst,
    st_st,
    st_sn,
    st_sh,
    st_dt,
    st_dn,
    st_dh,
    T,
    C: tl.constexpr,
    BC: tl.constexpr,
    FLIP_T: tl.constexpr,
):
    t = tl.program_id(0)
    n = tl.program_id(1)
    ts = (T - 1 - t) if FLIP_T else t
    c = tl.arange(0, BC)
    m = c < tl.full([BC], C, tl.int32)
    v = tl.load(src + ts * st_st + n * st_sn + c * st_sh, mask=m, other=0)
    tl.store(
        dst + t * st_dt + n * st_dn + c * st_dh, v.to(dst.dtype.element_ty), mask=m
    )


# --------------------------------------------------------------------------- #
# 4) 2D / 1D masked copy (one program per row; 1D masked column vector) and
#    inter-layer dropout
# --------------------------------------------------------------------------- #
@triton.jit
def _copy2d_kernel(
    src,
    dst,
    st_sr,
    st_sc,
    st_dr,
    st_dc,
    C: tl.constexpr,
    BC: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.arange(0, BC)
    m = c < tl.full([BC], C, tl.int32)
    v = tl.load(src + r * st_sr + c * st_sc, mask=m, other=0)
    tl.store(dst + r * st_dr + c * st_dc, v.to(dst.dtype.element_ty), mask=m)


@triton.jit
def _copy1d_kernel(src, dst, C: tl.constexpr, BC: tl.constexpr):
    c = tl.arange(0, BC)
    m = c < tl.full([BC], C, tl.int32)
    v = tl.load(src + c, mask=m, other=0)
    tl.store(dst + c, v.to(dst.dtype.element_ty), mask=m)


@triton.jit
def _dropout_kernel(x_ptr, out_ptr, n_elem, p, seed, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < tl.full([BLOCK], n_elem, tl.int32)
    x = tl.load(x_ptr + off, mask=m, other=0.0)
    keep = tl.rand(seed, off) > p
    y = tl.where(keep, x / (1.0 - p), 0.0)
    tl.store(out_ptr + off, y.to(out_ptr.dtype.element_ty), mask=m)


# --------------------------------------------------------------------------- #
# host helpers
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


def _warps(rows, cols):
    elems = rows * cols
    if elems < 2048:
        return 1
    return max(1, min(8, elems // 2048))


def _params_unpack(params, has_biases):
    if has_biases:
        return params[0], params[1], params[2], params[3]
    return params[0], params[1], None, None


def _copy_3d(src, dst, T, N, C, sstr, dstr, flip=False):
    _copy3d_kernel[(T, N)](
        src,
        dst,
        sstr[0],
        sstr[1],
        sstr[2],
        dstr[0],
        dstr[1],
        dstr[2],
        T,
        C=C,
        BC=_next_pow2(C),
        FLIP_T=flip,
        num_warps=4,
    )


def _copy_2d(src, dst, rows, C, sstr, dstr):
    _copy2d_kernel[(rows,)](
        src,
        dst,
        sstr[0],
        sstr[1],
        dstr[0],
        dstr[1],
        C=C,
        BC=_next_pow2(C),
        num_warps=4,
    )


def _copy_1d(src, dst, C):
    _copy1d_kernel[(1,)](src, dst, C=C, BC=_next_pow2(C), num_warps=1)


def _pad_weights_2d(w, Hp, Ip):
    out = torch.zeros((Hp, Ip), dtype=w.dtype, device=w.device)
    _copy_2d(w, out, w.shape[0], w.shape[1], (w.stride(0), w.stride(1)), (Ip, 1))
    return out


def _proj(x, w_ih, N, T, IN_DIM, H, st_xt, st_xn, st_xi):
    pre = torch.empty((T * N, H), dtype=torch.float32, device=x.device)
    phc, pnch, ppad_hc = _tiles(H, _TILE_CAP)
    pkk = _next_pow2(IN_DIM)
    nrows = T * N
    pr = 1
    if nrows >= 512:
        for cand in (8, 4, 2):
            if nrows % cand == 0:
                pr = cand
                break
    elif nrows >= 256:
        for cand in (4, 2):
            if nrows % cand == 0:
                pr = cand
                break
    _proj_kernel[(nrows // pr, pnch)](
        x,
        w_ih,
        pre,
        N,
        IN_DIM=IN_DIM,
        H=H,
        st_xt=st_xt,
        st_xn=st_xn,
        st_xi=st_xi,
        st_wh=w_ih.stride(0),
        st_wi=w_ih.stride(1),
        BLOCK_HC=phc,
        BLOCK_KK=pkk,
        BLOCK_R=pr,
        PAD_HC=ppad_hc,
        PAD_K=pkk != IN_DIM,
        num_warps=4,
    )
    return pre


def _recurrence(pre, w_hh, b_ih, b_hh, h_init, hy, out, N, T, H):
    has_bias = b_ih is not None and b_hh is not None
    b_ih_t = b_ih if has_bias else w_hh
    b_hh_t = b_hh if has_bias else w_hh
    st_bih = b_ih.stride(0) if has_bias else 0
    st_bhh = b_hh.stride(0) if has_bias else 0

    shc, snch, spad_hc = _tiles(H, _TILE_CAP)
    sk, snchk, spad_k = _tiles(H, _TILE_CAP)
    nw = _warps(shc, sk)

    bn = 1
    if N > 12:
        for cand in (2, 4, 8):
            if N % cand == 0 and N // cand <= 12:
                bn = cand
                break

    hbuf_a = torch.empty((N, H), dtype=h_init.dtype, device=h_init.device)
    hbuf_b = torch.empty((N, H), dtype=h_init.dtype, device=h_init.device)
    h_in = h_init
    h_out = hbuf_a
    for t in range(T):
        last = t == T - 1
        dst = hy if last else h_out
        _step_kernel[(N // bn, snch)](
            pre,
            w_hh,
            b_ih_t,
            b_hh_t,
            h_in,
            dst,
            out,
            t,
            N,
            H=H,
            st_ot=out.stride(0),
            st_on=out.stride(1),
            st_oh=out.stride(2),
            st_hin_n=h_in.stride(0),
            st_hin_h=h_in.stride(1),
            st_hout_n=dst.stride(0),
            st_hout_h=dst.stride(1),
            st_wh=w_hh.stride(0),
            st_wi=w_hh.stride(1),
            st_bih=st_bih,
            st_bhh=st_bhh,
            HAS_BIAS=has_bias,
            BLOCK_HC=shc,
            BLOCK_K=sk,
            NCHK=snchk,
            BLOCK_N=bn,
            PAD_HC=spad_hc,
            PAD_K=spad_k,
            num_warps=nw,
        )
        if not last:
            h_in = dst
            h_out = hbuf_b if dst is hbuf_a else hbuf_a
    return hy


def _dir_forward(
    x,
    x_st,
    IN_DIM,
    H,
    w_ih,
    w_hh,
    b_ih,
    b_hh,
    h_init,
    hy_state,
    N,
    T,
    reverse,
    out_view,
    feat,
):
    """One direction of one layer; writes real H columns into ``out_view``."""
    Ip = _next_pow2(IN_DIM)
    Hp = _next_pow2(H)
    dev = x.device

    # --- projection input (pad IN_DIM and/or reverse in time) ---
    if Ip != IN_DIM or reverse:
        xp = torch.zeros((T, N, Ip), dtype=x.dtype, device=dev)
        _copy_3d(
            x,
            xp,
            T,
            N,
            IN_DIM,
            x_st,
            (N * Ip, Ip, 1),
            flip=reverse,
        )
        xproj = xp
        xproj_st = (N * Ip, Ip, 1)
        Iproj = Ip
    else:
        xproj = x
        xproj_st = x_st
        Iproj = IN_DIM

    # --- padded weights / biases / initial state ---
    if Hp != H or Ip != IN_DIM:
        w_ih_t = _pad_weights_2d(w_ih, Hp, Ip)
        w_hh_t = _pad_weights_2d(w_hh, Hp, Hp)
    else:
        w_ih_t, w_hh_t = w_ih, w_hh

    if b_ih is not None:
        if Hp != H:
            b_ih_t = torch.zeros((Hp,), dtype=b_ih.dtype, device=dev)
            b_hh_t = torch.zeros((Hp,), dtype=b_hh.dtype, device=dev)
            _copy_1d(b_ih, b_ih_t, H)
            _copy_1d(b_hh, b_hh_t, H)
        else:
            b_ih_t, b_hh_t = b_ih, b_hh
    else:
        b_ih_t, b_hh_t = None, None

    if Hp != H:
        h0 = torch.zeros((N, Hp), dtype=h_init.dtype, device=h_init.device)
        _copy_2d(h_init, h0, N, H, (h_init.stride(0), h_init.stride(1)), (Hp, 1))
        h_use = h0
        hy_p = torch.empty((N, Hp), dtype=h_init.dtype, device=h_init.device)
    else:
        h_use = h_init
        hy_p = hy_state

    pre = _proj(
        xproj,
        w_ih_t,
        N,
        T,
        Iproj,
        Hp,
        xproj_st[0],
        xproj_st[1],
        xproj_st[2],
    )

    if Hp == H and not reverse:
        # can write straight into the real (strided) output view
        _recurrence(pre, w_hh_t, b_ih_t, b_hh_t, h_use, hy_p, out_view, N, T, Hp)
    else:
        out_p = torch.empty((T, N, Hp), dtype=x.dtype, device=dev)
        _recurrence(pre, w_hh_t, b_ih_t, b_hh_t, h_use, hy_p, out_p, N, T, Hp)
        _copy_3d(
            out_p,
            out_view,
            T,
            N,
            H,
            (N * Hp, Hp, 1),
            (N * feat, feat, 1),
            flip=reverse,
        )

    if Hp != H:
        _copy_2d(
            hy_p, hy_state, N, H, (Hp, 1), (hy_state.stride(0), hy_state.stride(1))
        )


def run(
    input,
    hx=None,
    params=None,
    has_biases=True,
    num_layers=1,
    dropout=0.0,
    train=False,
    bidirectional=False,
    batch_first=False,
):
    """Applies an Elman RNN with tanh activation (aten::rnn_tanh.input)."""
    logger.debug("GEMS_KUNLUNXIN RNN_TANH")
    if params is None:
        raise ValueError("params must be provided")
    if hx is None:
        raise ValueError("hx must be provided to match torch.rnn_tanh schema")
    if dropout < 0.0 or dropout > 1.0:
        raise ValueError("dropout must be between 0 and 1")

    params = tuple(params)
    directions = 2 if bidirectional else 1
    if batch_first:
        batch_size, seq_len, input_size = input.shape
        in_st = (input.stride(1), input.stride(0), input.stride(2))
    else:
        seq_len, batch_size, input_size = input.shape
        in_st = input.stride()
    if seq_len == 0:
        raise RuntimeError("Expected sequence length to be larger than 0 in RNN")

    H = hx.shape[-1]
    feat = directions * H
    apply_dropout = bool(train) and dropout > 0.0

    hy = torch.empty(
        (num_layers * directions, batch_size, H),
        dtype=input.dtype,
        device=input.device,
    )

    cur = input
    cur_st = in_st
    cur_size = input_size
    final_out = None
    for layer in range(num_layers):
        layer_out = torch.empty(
            (seq_len, batch_size, feat), dtype=input.dtype, device=input.device
        )
        for d in range(directions):
            state = layer * directions + d
            w_ih, w_hh, b_ih, b_hh = _params_unpack(
                params[state * (4 if has_biases else 2) :], has_biases
            )
            out_view = layer_out[:, :, d * H : (d + 1) * H]
            _dir_forward(
                cur,
                cur_st,
                cur_size,
                H,
                w_ih,
                w_hh,
                b_ih,
                b_hh,
                hx[state],
                hy[state],
                batch_size,
                seq_len,
                d == 1,
                out_view,
                feat,
            )
        if layer == num_layers - 1:
            final_out = layer_out
        else:
            if apply_dropout:
                if dropout >= 1.0:
                    cur = torch.zeros_like(layer_out)
                else:
                    cur = torch.empty_like(layer_out)
                    nelem = layer_out.numel()
                    _dropout_kernel[(triton.cdiv(nelem, 1024),)](
                        layer_out, cur, nelem, dropout, 0, BLOCK=1024
                    )
            else:
                cur = layer_out
            cur_st = (batch_size * feat, feat, 1)
            cur_size = feat

    if batch_first:
        output = torch.empty(
            (batch_size, seq_len, feat), dtype=input.dtype, device=input.device
        )
        _copy_3d(
            final_out,
            output,
            seq_len,
            batch_size,
            feat,
            (batch_size * feat, feat, 1),
            (feat, seq_len * feat, 1),
        )
    else:
        output = final_out
    return output, hy


rnn_tanh = run

__all__ = ["run", "rnn_tanh"]
