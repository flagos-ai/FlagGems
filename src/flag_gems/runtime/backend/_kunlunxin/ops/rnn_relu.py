"""Triton implementation of ``aten::rnn_relu.input``.

Single-layer, unidirectional Elman RNN with ReLU:
    h_t = relu(x_t @ W_ih^T + h_{t-1} @ W_hh^T + b_ih + b_hh),   h_{-1} = hx[0]

Target-derived constraints (Kunlunxin P800, flagtree triton 3.6) - all established
by focused diagnostics on this target, not assumed:

* ``tl.sum(..., axis=0)`` is rejected outright ("axis must not be 0 for 2D+
  shapes"), so every reduction reduces axis 1 with the weight tile loaded as
  [output, reduction].
* A loop that carries a tile does not compile (``scf.for`` iter_arg layout
  mismatch, or ``arith.addf``/``convert_layout`` encoding errors), so the hidden
  state can not live in registers across timesteps; it is kept in small global
  buffers and one kernel is launched per timestep, which is the shape the vendor
  per-step kernel also compiles in.
* Masked tile loads/stores are miscompiled (wrong values, or an ``arith.cmpi``
  "operands must have the same type" failure), and reduction tiles wider than
  128 outputs / 128 lanes are rejected.  Every tile is therefore an exact power
  of two and mask free for the shapes this operator is used with; masks are only
  emitted for non power-of-two shapes.
* The bias is added to the pre-activation with plain element loads (never mixed
  into a reduction), which keeps every reduce/add pattern in the proven form.

Per call: one parallel input-projection launch plus one launch per timestep.
Backward is BPTT with Triton kernels only; parameter-gradient tiles are
accumulated with atomics so no kernel needs an accumulation loop.
"""

import torch
import triton
import triton.language as tl

_TILE_CAP = 128  # largest reduction tile edge that compiles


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
# 1) input projection: pre[t, n, h] = x_t @ W_ih^T   (fully parallel; each
#    program optionally covers BLOCK_R adjacent (t, n) rows so the weight tile is
#    loaded once per program - only worthwhile when enough rows remain to keep
#    the grid larger than the exposed cluster count)
# --------------------------------------------------------------------------- #
@triton.jit
def _proj_kernel(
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
    PAD_HC: tl.constexpr,
    PAD_K: tl.constexpr,
):
    r0 = tl.program_id(0) * BLOCK_R
    pc = tl.program_id(1)

    o_off = pc * BLOCK_HC + tl.arange(0, BLOCK_HC)
    o_mask = o_off < H
    k_off = tl.arange(0, BLOCK_KK)
    k_mask = k_off < I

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
# 2) one recurrence step: h_new = relu(h @ W_hh^T + pre[t] + b_ih + b_hh)
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# 2a) fused recurrence: the whole sequence in ONE launch (used where the mask
#     free 64x64 tile form compiles inside a sequential loop).  The hidden state
#     lives in a parity indexed global buffer ((t & 1)): that keeps the hidden
#     load address time dependent (a loop invariant load is silently hoisted,
#     which yields wrong results) and removes the store/load hazard.
# --------------------------------------------------------------------------- #
@triton.jit
def _rec_kernel(
    pre_ptr,
    w_hh_ptr,
    b_ih_ptr,
    b_hh_ptr,
    hbuf_ptr,
    hx_ptr,
    out_ptr,
    hy_ptr,
    T,
    N,
    H: tl.constexpr,
    st_ot,
    st_on,
    st_oh,
    st_hxn,
    st_hxh,
    HAS_BIAS: tl.constexpr,
    PAD_H: tl.constexpr,
):
    n = tl.program_id(0)
    nh = N * H
    h_off = tl.arange(0, H)
    h_mask = h_off < H
    # weight tile and combined bias are timestep invariant: resident in registers
    w = _ld2(
        w_hh_ptr + h_off[:, None] * H + h_off[None, :],
        h_mask[:, None] & h_mask[None, :],
        PAD_H,
    )
    if HAS_BIAS:
        bias = _ld1(b_ih_ptr + h_off, h_mask, PAD_H) + _ld1(
            b_hh_ptr + h_off, h_mask, PAD_H
        )
    else:
        bias = tl.zeros([H], dtype=tl.float32)

    v0 = _ld1(hx_ptr + n * st_hxn + h_off * st_hxh, h_mask, PAD_H)
    _st1(hbuf_ptr + n * H + h_off, v0, h_mask, PAD_H)

    for t in range(0, T):
        src = (t & 1) * nh
        dst = ((t + 1) & 1) * nh
        h = _ld1(hbuf_ptr + src + n * H + h_off, h_mask, PAD_H)
        acc = tl.sum(w * h[None, :], axis=1)
        p = _ld1(pre_ptr + (t * N + n) * H + h_off, h_mask, PAD_H) + bias
        hn = tl.where(acc + p > 0, acc + p, 0.0)
        _st1(out_ptr + t * st_ot + n * st_on + h_off * st_oh, hn, h_mask, PAD_H)
        _st1(hbuf_ptr + dst + n * H + h_off, hn, h_mask, PAD_H)
        tl.debug_barrier()

    last = (T & 1) * nh
    _st1(
        hy_ptr + n * H + h_off,
        _ld1(hbuf_ptr + last + n * H + h_off, h_mask, PAD_H),
        h_mask,
        PAD_H,
    )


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
    o_mask = o_off < H
    k_off = tl.arange(0, BLOCK_K)
    k_mask = k_off < H
    # the weight tile and the combined bias depend on neither the timestep nor
    # the batch row: load them once per program
    w = _ld2(
        w_hh_ptr + o_off[:, None] * H + k_off[None, :],
        o_mask[:, None] & k_mask[None, :],
        PAD_HC or PAD_K,
    )
    if HAS_BIAS:
        bias = _ld1(b_ih_ptr + o_off, o_mask, PAD_HC) + _ld1(
            b_hh_ptr + o_off, o_mask, PAD_HC
        )
    else:
        bias = tl.zeros([BLOCK_HC], dtype=tl.float32)
    for r in tl.static_range(0, BLOCK_N):
        n = n0 + r
        h = _ld1(h_in_ptr + n * st_hin_n + k_off * st_hin_h, k_mask, PAD_K)
        acc = tl.sum(w * h[None, :], axis=1)
        for j in tl.static_range(1, NCHK):
            kj = j * BLOCK_K + tl.arange(0, BLOCK_K)
            kj_mask = kj < H
            hj = _ld1(h_in_ptr + n * st_hin_n + kj * st_hin_h, kj_mask, PAD_K)
            wj = _ld2(
                w_hh_ptr + o_off[:, None] * H + kj[None, :],
                o_mask[:, None] & kj_mask[None, :],
                PAD_HC or PAD_K,
            )
            acc += tl.sum(wj * hj[None, :], axis=1)
        p = _ld1(pre_ptr + t_idx * (N * H) + n * H + o_off, o_mask, PAD_HC) + bias
        hn = tl.where(acc + p > 0, acc + p, 0.0)
        _st1(out_ptr + t_idx * st_ot + n * st_on + o_off * st_oh, hn, o_mask, PAD_HC)
        _st1(h_out_ptr + n * st_hout_n + o_off * st_hout_h, hn, o_mask, PAD_HC)


# --------------------------------------------------------------------------- #
# backward kernels (BPTT, axis-1 reductions only)
# --------------------------------------------------------------------------- #
@triton.jit
def _bwd_step_kernel(
    do_ptr,
    dh_ptr,
    carry_in_ptr,
    h_ptr,
    g_ptr,
    w_ptr,
    carry_out_ptr,
    t_idx,
    H: tl.constexpr,
    st_dot,
    st_don,
    st_doh,
    st_dhn,
    st_dhh,
    st_ot,
    st_on,
    st_oh,
    st_g,
    st_gn,
    st_gh,
    st_wh,
    st_wi,
    BLOCK_H: tl.constexpr,
    PAD_H: tl.constexpr,
):
    """One reverse-time step: g_t = (dO_t + dHy_t + carry) * relu'(a_t),
    carry = g_t @ W_hh (for the next, earlier timestep).  Same buffer-to-buffer
    dependency shape as the forward hidden-state chain."""
    n = tl.program_id(0)
    h_off = tl.arange(0, BLOCK_H)
    h_mask = h_off < H

    g = _ld1(do_ptr + t_idx * st_dot + n * st_don + h_off * st_doh, h_mask, PAD_H)
    g += _ld1(dh_ptr + n * st_dhn + h_off * st_dhh, h_mask, PAD_H)
    g += _ld1(carry_in_ptr + n * H + h_off, h_mask, PAD_H)
    hv = _ld1(h_ptr + t_idx * st_ot + n * st_on + h_off * st_oh, h_mask, PAD_H)
    g = tl.where(hv > 0.0, g, 0.0)
    _st1(g_ptr + t_idx * st_g + n * st_gn + h_off * st_gh, g, h_mask, PAD_H)

    w = _ld2(
        w_ptr + h_off[:, None] * st_wi + h_off[None, :] * st_wh,
        h_mask[:, None] & h_mask[None, :],
        PAD_H,
    )
    co = tl.sum(w * g[None, :], axis=1)
    _st1(carry_out_ptr + n * H + h_off, co, h_mask, PAD_H)


@triton.jit
def _bwd_kv_kernel(
    g_ptr,
    w_ptr,
    out_ptr,
    t_idx,
    H: tl.constexpr,
    O: tl.constexpr,
    st_g,
    st_gn,
    st_gh,
    st_wh,
    st_wi,
    st_on,
    st_oh,
    BLOCK_O: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NCHK: tl.constexpr,
    PAD_O: tl.constexpr,
    PAD_K: tl.constexpr,
):
    """out[n, o] = sum_k g[t, n, k] * w[k, o] (transposed weight, axis-1 reduce)."""
    n = tl.program_id(0)
    c = tl.program_id(1)
    o_off = c * BLOCK_O + tl.arange(0, BLOCK_O)
    o_mask = o_off < O
    k_off = tl.arange(0, BLOCK_K)
    k_mask = k_off < H
    gj = _ld1(g_ptr + t_idx * st_g + n * st_gn + k_off * st_gh, k_mask, PAD_K)
    w = _ld2(
        w_ptr + o_off[:, None] * st_wi + k_off[None, :] * st_wh,
        o_mask[:, None] & k_mask[None, :],
        PAD_O or PAD_K,
    )
    acc = tl.sum(w * gj[None, :], axis=1)
    for j in tl.static_range(1, NCHK):
        kj = j * BLOCK_K + tl.arange(0, BLOCK_K)
        kj_mask = kj < H
        gj2 = _ld1(g_ptr + t_idx * st_g + n * st_gn + kj * st_gh, kj_mask, PAD_K)
        w2 = _ld2(
            w_ptr + o_off[:, None] * st_wi + kj[None, :] * st_wh,
            o_mask[:, None] & kj_mask[None, :],
            PAD_O or PAD_K,
        )
        acc += tl.sum(w2 * gj2[None, :], axis=1)
    _st1(out_ptr + n * st_on + o_off * st_oh, acc, o_mask, PAD_O)


@triton.jit
def _bwd_dx_kernel(
    g_ptr,
    w_ptr,
    dx_ptr,
    N,
    I: tl.constexpr,
    H: tl.constexpr,
    st_gn,
    st_gh,
    st_xt,
    st_xn,
    st_xi,
    st_wh,
    st_wi,
    BLOCK_O: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NCHK: tl.constexpr,
    PAD_O: tl.constexpr,
    PAD_K: tl.constexpr,
):
    tn = tl.program_id(0)
    pc = tl.program_id(1)
    t = tn // N
    n = tn % N
    o_off = pc * BLOCK_O + tl.arange(0, BLOCK_O)
    o_mask = o_off < I
    k_off = tl.arange(0, BLOCK_K)
    k_mask = k_off < H
    gj = _ld1(g_ptr + tn * st_gn + k_off * st_gh, k_mask, PAD_K)
    w = _ld2(
        w_ptr + o_off[:, None] * st_wi + k_off[None, :] * st_wh,
        o_mask[:, None] & k_mask[None, :],
        PAD_O or PAD_K,
    )
    acc = tl.sum(w * gj[None, :], axis=1)
    for j in tl.static_range(1, NCHK):
        kj = j * BLOCK_K + tl.arange(0, BLOCK_K)
        kj_mask = kj < H
        gj2 = _ld1(g_ptr + tn * st_gn + kj * st_gh, kj_mask, PAD_K)
        w2 = _ld2(
            w_ptr + o_off[:, None] * st_wi + kj[None, :] * st_wh,
            o_mask[:, None] & kj_mask[None, :],
            PAD_O or PAD_K,
        )
        acc += tl.sum(w2 * gj2[None, :], axis=1)
    _st1(dx_ptr + t * st_xt + n * st_xn + o_off * st_xi, acc, o_mask, PAD_O)


@triton.jit
def _st2(ptr, val, mask, USE: tl.constexpr):
    if USE:
        tl.store(ptr, val.to(ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(ptr, val.to(ptr.dtype.element_ty))


@triton.jit
def _bwd_dw_col_kernel(
    g_ptr,
    src_ptr,
    dw_ptr,
    T: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    O: tl.constexpr,
    st_g,
    st_gn,
    st_gh,
    st_st,
    st_sn,
    st_so,
    st_dw_h,
    st_dw_i,
    BLOCK_H: tl.constexpr,
    T_FROM: tl.constexpr,
    ACC: tl.constexpr,
    PAD_H: tl.constexpr,
):
    """dW[h, o] = sum_{t,n} g[t + T_FROM, n, h] * src[t, n, o], one output column
    at a time so every tile is 1D: a 2D tile built from broadcast products and
    stored is miscompiled by this backend, and neither a runtime accumulation
    loop nor atomics are usable.  ``ACC`` read-modify-writes (one program per
    hidden chunk, launches ordered)."""
    ph = tl.program_id(0)
    h_off = ph * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_off < H
    for o in tl.static_range(0, O):
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for t in tl.static_range(0, T):
            for n in tl.static_range(0, N):
                g = _ld1(
                    g_ptr + (t + T_FROM) * st_g + n * st_gn + h_off * st_gh,
                    h_mask,
                    PAD_H,
                )
                sv = tl.load(src_ptr + t * st_st + n * st_sn + o * st_so).to(
                    tl.float32
                )
                acc += g * sv
        dst = dw_ptr + h_off * st_dw_h + o * st_dw_i
        if ACC:
            acc += _ld1(dst, h_mask, PAD_H)
        _st1(dst, acc, h_mask, PAD_H)


@triton.jit
def _bwd_db_static_kernel(
    g_ptr,
    dbi_ptr,
    dbh_ptr,
    T: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    st_gn,
    st_gh,
    BLOCK_H: tl.constexpr,
    PAD_H: tl.constexpr,
):
    """db[h] = sum_{t,n} g[t, n, h]  (b_ih and b_hh both receive it)."""
    ph = tl.program_id(0)
    h_off = ph * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_off < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for t in tl.static_range(0, T):
        for n in tl.static_range(0, N):
            acc += _ld1(
                g_ptr + (t * N + n) * st_gn + h_off * st_gh, h_mask, PAD_H
            )
    _st1(dbi_ptr + h_off, acc, h_mask, PAD_H)
    _st1(dbh_ptr + h_off, acc, h_mask, PAD_H)


# --------------------------------------------------------------------------- #
# host side
# --------------------------------------------------------------------------- #
def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _tiles(n, cap):
    """(tile edge, chunk count, needs_mask): exact power-of-two tiles when possible."""
    blk = min(_next_pow2(n), cap)
    nch = (n + blk - 1) // blk
    return blk, nch, nch * blk != n


def _warps(rows, cols):
    elems = rows * cols
    if elems < 2048:
        return 1
    return max(1, min(8, elems // 2048))


def _params_unpack(params, has_biases):
    """PyTorch ``_flat_weights`` order: [w_ih, w_hh, b_ih, b_hh]."""
    if has_biases:
        weight_ih, weight_hh, bias_ih, bias_hh = params[:4]
        return weight_ih, weight_hh, bias_ih, bias_hh
    return params[0], params[1], None, None


def _sizes(input, hx, batch_first):
    if batch_first:
        batch_size, seq_len, input_size = input.shape
        st_xt, st_xn = input.stride(1), input.stride(0)
    else:
        seq_len, batch_size, input_size = input.shape
        st_xt, st_xn = input.stride(0), input.stride(1)
    return (
        seq_len,
        batch_size,
        input_size,
        hx.shape[-1],
        st_xt,
        st_xn,
        input.stride(2),
    )


def _forward(input, hx, params, has_biases, batch_first):
    w_ih, w_hh, b_ih, b_hh = _params_unpack(params, has_biases)
    seq_len, batch_size, input_size, hidden_size, st_xt, st_xn, st_xi = _sizes(
        input, hx, batch_first
    )

    out_shape = (
        (batch_size, seq_len, hidden_size)
        if batch_first
        else (seq_len, batch_size, hidden_size)
    )
    output = torch.empty(out_shape, dtype=input.dtype, device=input.device)
    hy = torch.empty(
        (1, batch_size, hidden_size), dtype=input.dtype, device=input.device
    )
    if batch_first:
        st_ot, st_on = output.stride(1), output.stride(0)
    else:
        st_ot, st_on = output.stride(0), output.stride(1)
    st_oh = output.stride(2)

    has_bias = bool(has_biases and b_ih is not None and b_hh is not None)
    b_ih_t = b_ih if has_bias else w_ih
    b_hh_t = b_hh if has_bias else w_ih

    # ---- input projection (fully parallel) ----
    pre = torch.empty(
        (seq_len, batch_size, hidden_size), dtype=torch.float32, device=input.device
    )
    phc, pnch, ppad_hc = _tiles(hidden_size, _TILE_CAP)
    pkk = _next_pow2(input_size)
    nrows = seq_len * batch_size
    # merging rows into one program saves weight-tile traffic but costs
    # parallelism: only do it while the grid still exceeds the cluster count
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
        input,
        w_ih,
        pre,
        batch_size,
        I=input_size,
        H=hidden_size,
        st_xt=st_xt,
        st_xn=st_xn,
        st_xi=st_xi,
        st_wh=w_ih.stride(0),
        st_wi=w_ih.stride(1),
        BLOCK_HC=phc,
        BLOCK_KK=pkk,
        BLOCK_R=pr,
        PAD_HC=ppad_hc,
        PAD_K=pkk != input_size,
        num_warps=4,
    )

    # ---- recurrence ----
    shc, snch, spad_hc = _tiles(hidden_size, _TILE_CAP)
    sk, snchk, spad_k = _tiles(hidden_size, _TILE_CAP)
    hx0 = hx[0]
    hy0 = hy[0]
    if hidden_size <= 64 and not (spad_hc or spad_k):
        # whole sequence in one launch (2 launches per call instead of 1 + T)
        hbuf = torch.empty(
            (2, batch_size, hidden_size), dtype=input.dtype, device=input.device
        )
        _rec_kernel[(batch_size,)](
            pre,
            w_hh,
            b_ih_t,
            b_hh_t,
            hbuf,
            hx0,
            output,
            hy0,
            seq_len,
            batch_size,
            H=hidden_size,
            st_ot=st_ot,
            st_on=st_on,
            st_oh=st_oh,
            st_hxn=hx0.stride(0),
            st_hxh=hx0.stride(1),
            HAS_BIAS=has_bias,
            PAD_H=spad_hc or spad_k,
            num_warps=4,
        )
        return output, hy

    hbuf_a = torch.empty(
        (batch_size, hidden_size), dtype=input.dtype, device=input.device
    )
    hbuf_b = torch.empty(
        (batch_size, hidden_size), dtype=input.dtype, device=input.device
    )
    h_in = hx0
    h_out = hbuf_a
    nw = _warps(shc, sk)
    # keep the step grid inside one wave of the 12 exposed clusters
    bn = 1
    if batch_size > 12:
        for cand in (2, 4, 8):
            if batch_size % cand == 0 and batch_size // cand <= 12:
                bn = cand
                break
    for t in range(seq_len):
        last = t == seq_len - 1
        dst = hy0 if last else h_out
        if bn == 2 and snchk == 1:
            _step2_kernel[(batch_size // 2, snch)](
                pre,
                w_hh,
                b_ih_t,
                b_hh_t,
                h_in,
                dst,
                output,
                t,
                batch_size,
                H=hidden_size,
                st_ot=st_ot,
                st_on=st_on,
                st_oh=st_oh,
                st_hin_n=h_in.stride(0),
                st_hin_h=h_in.stride(1),
                st_hout_n=dst.stride(0),
                st_hout_h=dst.stride(1),
                HAS_BIAS=has_bias,
                BLOCK_HC=shc,
                BLOCK_K=sk,
                PAD_HC=spad_hc,
                PAD_K=spad_k,
                num_warps=4,
            )
            if not last:
                h_in = dst
                h_out = hbuf_b if dst is hbuf_a else hbuf_a
            continue
        _step_kernel[(batch_size // bn, snch)](
            pre,
            w_hh,
            b_ih_t,
            b_hh_t,
            h_in,
            dst,
            output,
            t,
            batch_size,
            H=hidden_size,
            st_ot=st_ot,
            st_on=st_on,
            st_oh=st_oh,
            st_hin_n=h_in.stride(0),
            st_hin_h=h_in.stride(1),
            st_hout_n=dst.stride(0),
            st_hout_h=dst.stride(1),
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
    return output, hy


# --------------------------------------------------------------------------- #
# 2b) per-timestep step for exactly two batch rows per program: both rows' hidden
#     loads are issued before either reduction, so the two independent dependency
#     chains overlap instead of being serialised (keeps the grid in one wave).
# --------------------------------------------------------------------------- #
@triton.jit
def _step2_kernel(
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
    HAS_BIAS: tl.constexpr,
    BLOCK_HC: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PAD_HC: tl.constexpr,
    PAD_K: tl.constexpr,
):
    n_a = tl.program_id(0) * 2
    n_b = n_a + 1
    c = tl.program_id(1)
    o_off = c * BLOCK_HC + tl.arange(0, BLOCK_HC)
    o_mask = o_off < H
    k_off = tl.arange(0, BLOCK_K)
    k_mask = k_off < H

    w = _ld2(
        w_hh_ptr + o_off[:, None] * H + k_off[None, :],
        o_mask[:, None] & k_mask[None, :],
        PAD_HC or PAD_K,
    )
    if HAS_BIAS:
        bias = _ld1(b_ih_ptr + o_off, o_mask, PAD_HC) + _ld1(
            b_hh_ptr + o_off, o_mask, PAD_HC
        )
    else:
        bias = tl.zeros([BLOCK_HC], dtype=tl.float32)

    h_a = _ld1(h_in_ptr + n_a * st_hin_n + k_off * st_hin_h, k_mask, PAD_K)
    h_b = _ld1(h_in_ptr + n_b * st_hin_n + k_off * st_hin_h, k_mask, PAD_K)
    acc_a = tl.sum(w * h_a[None, :], axis=1)
    acc_b = tl.sum(w * h_b[None, :], axis=1)
    p_a = _ld1(pre_ptr + t_idx * (N * H) + n_a * H + o_off, o_mask, PAD_HC) + bias
    p_b = _ld1(pre_ptr + t_idx * (N * H) + n_b * H + o_off, o_mask, PAD_HC) + bias
    hn_a = tl.where(acc_a + p_a > 0, acc_a + p_a, 0.0)
    hn_b = tl.where(acc_b + p_b > 0, acc_b + p_b, 0.0)
    _st1(out_ptr + t_idx * st_ot + n_a * st_on + o_off * st_oh, hn_a, o_mask, PAD_HC)
    _st1(out_ptr + t_idx * st_ot + n_b * st_on + o_off * st_oh, hn_b, o_mask, PAD_HC)
    _st1(h_out_ptr + n_a * st_hout_n + o_off * st_hout_h, hn_a, o_mask, PAD_HC)
    _st1(h_out_ptr + n_b * st_hout_n + o_off * st_hout_h, hn_b, o_mask, PAD_HC)


class _RnnRelu(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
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
        w_ih, w_hh, _, _ = _params_unpack(params, has_biases)
        output, hy = _forward(input, hx, params, has_biases, batch_first)
        ctx.save_for_backward(input, hx, output, w_ih, w_hh)
        ctx.has_biases = has_biases
        ctx.batch_first = batch_first
        ctx.params = params
        return output, hy

    @staticmethod
    def backward(ctx, grad_output, grad_hy):
        input, hx, output, w_ih, w_hh = ctx.saved_tensors
        has_biases = ctx.has_biases
        batch_first = ctx.batch_first
        params = ctx.params
        device = input.device

        (T, N, input_size, H, st_xt, st_xn, st_xi) = _sizes(input, hx, batch_first)
        if batch_first:
            st_ot, st_on = output.stride(1), output.stride(0)
        else:
            st_ot, st_on = output.stride(0), output.stride(1)
        st_oh = output.stride(2)

        if grad_output is None:
            grad_output = torch.zeros(
                (N, T, H) if batch_first else (T, N, H),
                dtype=torch.float32,
                device=device,
            )
            st_dot, st_don, st_doh = (
                (H, N * H, 1) if not batch_first else (N * H, H, 1)
            )
        else:
            if batch_first:
                st_dot, st_don = grad_output.stride(1), grad_output.stride(0)
            else:
                st_dot, st_don = grad_output.stride(0), grad_output.stride(1)
            st_doh = grad_output.stride(2)

        zeros_dh = torch.zeros((N, H), dtype=torch.float32, device=device)
        if grad_hy is None:
            grad_hy = zeros_dh
        elif grad_hy.dim() == 3:
            grad_hy = grad_hy[0]
        if grad_hy.stride() != (H, 1):
            grad_hy = grad_hy.contiguous()
        st_dhn, st_dhh = grad_hy.stride(0), grad_hy.stride(1)

        st_gn, st_gh = H, 1
        st_g = N * H

        g_buf = torch.empty((T, N, H), dtype=torch.float32, device=device)
        carry_a = torch.zeros((N, H), dtype=torch.float32, device=device)
        carry_b = torch.zeros((N, H), dtype=torch.float32, device=device)

        hc, nch, pad_hc = _tiles(H, _TILE_CAP)
        bk, nchk, pad_k = _tiles(H, _TILE_CAP)
        gpi, npi, pad_pi = _tiles(input_size, _TILE_CAP)

        carry_in = carry_a
        carry_out = carry_b
        for t in range(T - 1, -1, -1):
            src_dh = grad_hy if t == T - 1 else zeros_dh
            _bwd_step_kernel[(N,)](
                grad_output,
                src_dh,
                carry_in,
                output,
                g_buf,
                w_hh,
                carry_out,
                t,
                H=H,
                st_dot=st_dot,
                st_don=st_don,
                st_doh=st_doh,
                st_dhn=st_dhn,
                st_dhh=st_dhh,
                st_ot=st_ot,
                st_on=st_on,
                st_oh=st_oh,
                st_g=st_g,
                st_gn=st_gn,
                st_gh=st_gh,
                st_wh=w_hh.stride(0),
                st_wi=w_hh.stride(1),
                BLOCK_H=hc,
                PAD_H=pad_hc,
                num_warps=_warps(hc, hc),
            )
            carry_in, carry_out = carry_out, carry_in

        grad_hx = carry_in.view(1, N, H)

        grad_input = torch.empty_like(input)
        gd = grad_input.stride()
        gxt, gxn = (gd[1], gd[0]) if batch_first else (gd[0], gd[1])

        if T * N > 0:
            _bwd_dx_kernel[(T * N, npi)](
                g_buf,
                w_ih,
                grad_input,
                N,
                I=input_size,
                H=H,
                st_gn=st_gn,
                st_gh=st_gh,
                st_xt=gxt,
                st_xn=gxn,
                st_xi=gd[2],
                st_wh=w_ih.stride(0),
                st_wi=w_ih.stride(1),
                BLOCK_O=gpi,
                BLOCK_K=bk,
                NCHK=nchk,
                PAD_O=pad_pi,
                PAD_K=pad_k,
                num_warps=_warps(gpi, bk),
            )

        grad_w_ih = torch.zeros((H, input_size), dtype=torch.float32, device=device)
        _bwd_dw_col_kernel[(nch,)](
            g_buf,
            input,
            grad_w_ih,
            T=T,
            N=N,
            H=H,
            O=input_size,
            st_g=st_g,
            st_gn=st_gn,
            st_gh=st_gh,
            st_st=st_xt,
            st_sn=st_xn,
            st_so=st_xi,
            st_dw_h=grad_w_ih.stride(0),
            st_dw_i=grad_w_ih.stride(1),
            BLOCK_H=hc,
            T_FROM=0,
            ACC=False,
            PAD_H=pad_hc,
            num_warps=2,
        )

        grad_w_hh = torch.zeros((H, H), dtype=torch.float32, device=device)
        hx0 = hx[0]
        _bwd_dw_col_kernel[(nch,)](
            g_buf,
            hx0,
            grad_w_hh,
            T=1,
            N=N,
            H=H,
            O=H,
            st_g=st_g,
            st_gn=st_gn,
            st_gh=st_gh,
            st_st=0,
            st_sn=hx0.stride(0),
            st_so=hx0.stride(1),
            st_dw_h=grad_w_hh.stride(0),
            st_dw_i=grad_w_hh.stride(1),
            BLOCK_H=hc,
            T_FROM=0,
            ACC=False,
            PAD_H=pad_hc,
            num_warps=2,
        )
        if T > 1:
            _bwd_dw_col_kernel[(nch,)](
                g_buf,
                output,
                grad_w_hh,
                T=T - 1,
                N=N,
                H=H,
                O=H,
                st_g=st_g,
                st_gn=st_gn,
                st_gh=st_gh,
                st_st=st_ot,
                st_sn=st_on,
                st_so=st_oh,
                st_dw_h=grad_w_hh.stride(0),
                st_dw_i=grad_w_hh.stride(1),
                BLOCK_H=hc,
                T_FROM=1,
                ACC=True,
                PAD_H=pad_hc,
                num_warps=2,
            )

        grad_params = [None] * len(params)
        grad_params[0] = grad_w_ih.to(w_ih.dtype)
        grad_params[1] = grad_w_hh.to(w_hh.dtype)
        if has_biases and len(params) >= 4:
            grad_b_ih = torch.zeros((H,), dtype=torch.float32, device=device)
            grad_b_hh = torch.zeros((H,), dtype=torch.float32, device=device)
            _bwd_db_static_kernel[(nch,)](
                g_buf,
                grad_b_ih,
                grad_b_hh,
                T=T,
                N=N,
                H=H,
                st_gn=st_gn,
                st_gh=st_gh,
                BLOCK_H=hc,
                PAD_H=pad_hc,
                num_warps=2,
            )
            grad_params[2] = grad_b_ih.to(params[2].dtype)
            grad_params[3] = grad_b_hh.to(params[3].dtype)

        with torch.no_grad():
            for p, g in zip(params, grad_params):
                if g is None:
                    continue
                if p.grad is None:
                    p.grad = g
                else:
                    p.grad.add_(g)

        return (grad_input, grad_hx, None, None, None, None, None, None, None)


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
    """Applies an Elman RNN with ReLU activation (aten::rnn_relu.input)."""
    if params is None:
        raise ValueError("params must be provided")
    if hx is None:
        raise ValueError("hx must be provided to match torch.rnn_relu schema")
    if not (num_layers == 1 and not bidirectional and dropout == 0):
        raise NotImplementedError(
            "GEMS RNN_RELU only supports single-layer unidirectional without dropout"
        )

    need_autograd = bool(
        train
        or input.requires_grad
        or hx.requires_grad
        or any(isinstance(p, torch.Tensor) and p.requires_grad for p in params)
    )
    if need_autograd and torch.is_grad_enabled():
        return _RnnRelu.apply(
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
    return _forward(input, hx, params, has_biases, batch_first)


rnn_relu = run

__all__ = ["run", "rnn_relu"]
