"""Fused Triton LSTM.

Design (one launch per layer, whole time axis inside the kernel):

  grid = (cdiv(B, BLOCK_B),)

Each program owns a batch tile and holds the full hidden width H of *every*
direction in registers, looping the entire time axis internally.  Because an
LSTM layer's state recurrence is independent per batch row, no inter-program
synchronisation is required -- not even between layers, since the layer loop is
on the host and layer l+1 only ever needs the batch rows this program wrote.

Three things keep the serial chain short:

* one launch per layer instead of one launch per timestep;
* ONE ``tl.dot`` per timestep -- the input projection and the recurrent term are
  folded into a single dot by interleaving ``x_t`` and ``h_{t-1}`` along the
  reduction axis, which also merges all four gates into the same dot (their
  columns are gate-minor interleaved, so the four gate tiles are recovered with
  register-local ``tl.split`` rather than four extra dots).  Measured cost on
  this target tracks the *number* of dot ops far more than their size, so this
  is where the speedup comes from;
* every non-pointer kernel parameter is a ``tl.constexpr``, so the launch
  carries only tensor pointers and every bound mask folds away.

Gate order follows PyTorch's flat-weight layout: rows [i, f, g, o].
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- #
# activations (exp2 based, matching the reference numerics)
# ----------------------------------------------------------------------------- #
@triton.jit
def _sig(x):
    return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))


@triton.jit
def _tnh(x):
    return 2.0 / (1.0 + tl.exp2(-2.0 * x * 1.4426950408889634)) - 1.0


# ----------------------------------------------------------------------------- #
# one (layer, direction) pass: T sequential steps, state in registers
# ----------------------------------------------------------------------------- #
@triton.jit
def _lstm_dir(
    x_ptr,
    seq_ptr,
    h_ptr,
    c_ptr,
    hy_ptr,
    cy_ptr,
    wih_ptr,
    whh_ptr,
    bih_ptr,
    bhh_ptr,
    X_ST_S: tl.constexpr,
    X_ST_B: tl.constexpr,
    X_ST_F: tl.constexpr,
    IN_W: tl.constexpr,
    SEQ_ST_S: tl.constexpr,
    SEQ_ST_B: tl.constexpr,
    HS0: tl.constexpr,
    HS1: tl.constexpr,
    HS2: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    OS2: tl.constexpr,
    WIH_R: tl.constexpr,
    WIH_C: tl.constexpr,
    WHH_R: tl.constexpr,
    WHH_C: tl.constexpr,
    B_ST: tl.constexpr,
    SIDX: tl.constexpr,
    OUT_COL: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    REVERSE: tl.constexpr,
    IPREC: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    offs_b = tl.arange(0, BLOCK_B)
    offs_h = tl.arange(0, BLOCK_H)

    nmask = offs_h < H
    bm = offs_b[:, None] < B
    smask = bm & nmask[None, :]

    # initial h / c for this (layer, direction) -- fresh read on every call
    s_off = SIDX * HS0 + offs_b[:, None] * HS1 + offs_h[None, :] * HS2
    h = tl.load(h_ptr + s_off, mask=smask, other=0.0).to(tl.float32)
    c = tl.load(c_ptr + s_off, mask=smask, other=0.0).to(tl.float32)

    # Gate-minor interleaved output columns: column c carries hidden index
    # n = c//4 for gate g = c%4.  The gate index is the fastest-varying axis so
    # the four gates split apart with register-local tl.split.
    offs_c = tl.arange(0, 4 * BLOCK_H)
    n_c = offs_c // 4
    g_c = offs_c % 4
    row_c = g_c * H + n_c  # source weight row feeding column c
    cmask = n_c < H

    # Reduction axis of the fused dot interleaves the two operands:
    # position 2n is input feature n (W_ih), position 2n+1 is hidden slot n
    # (W_hh).  Both weight tiles therefore have BLOCK_H rows and are stacked to
    # [2*BLOCK_H, 4*BLOCK_H] with the same interleaving.  Loop invariant.
    wi_t = tl.load(
        wih_ptr + offs_h[:, None] * WIH_C + row_c[None, :] * WIH_R,
        mask=(offs_h[:, None] < IN_W) & cmask[None, :],
        other=0.0,
    )
    wh_t = tl.load(
        whh_ptr + offs_h[:, None] * WHH_C + row_c[None, :] * WHH_R,
        mask=nmask[:, None] & cmask[None, :],
        other=0.0,
    )
    w_cat = tl.reshape(
        tl.permute(tl.join(wi_t, wh_t), (0, 2, 1)),
        (2 * BLOCK_H, 4 * BLOCK_H),
    )

    # loop invariant: (b_ih + b_hh) per gate, same interleaved column order
    if HAS_BIAS:
        bb = tl.load(bih_ptr + row_c * B_ST, mask=cmask, other=0.0).to(tl.float32)
        bb += tl.load(bhh_ptr + row_c * B_ST, mask=cmask, other=0.0).to(tl.float32)
    else:
        bb = tl.zeros((4 * BLOCK_H,), dtype=tl.float32)

    out_cols = OUT_COL + offs_h
    x_wmask = offs_h[None, :] < IN_W

    for step in range(0, T):
        if REVERSE:
            t = T - 1 - step
        else:
            t = step

        xv = tl.load(
            x_ptr + t * X_ST_S + offs_b[:, None] * X_ST_B + offs_h[None, :] * X_ST_F,
            mask=bm & x_wmask,
            other=0.0,
        )
        # [x_t | h_{t-1}] interleaved along the reduction axis
        a_cat = tl.reshape(
            tl.join(xv, h.to(xv.dtype)),
            (BLOCK_B, 2 * BLOCK_H),
        )

        z = tl.dot(a_cat, w_cat, out_dtype=tl.float32, input_precision=IPREC)
        z += bb[None, :]

        # column c = 4n + 2p + q  ->  gate g = 2p + q
        zq0, zq1 = tl.split(tl.reshape(z, (BLOCK_B, BLOCK_H, 2, 2)))
        zi, zg = tl.split(zq0)  # g = 0 (i), g = 2 (cell candidate)
        zf, zo = tl.split(zq1)  # g = 1 (f), g = 3 (o)

        c = _sig(zf) * c + _sig(zi) * _tnh(zg)
        h = _sig(zo) * _tnh(c)

        tl.store(
            seq_ptr + t * SEQ_ST_S + offs_b[:, None] * SEQ_ST_B + out_cols[None, :],
            h.to(seq_ptr.dtype.element_ty),
            mask=smask,
        )

    o_off = SIDX * OS0 + offs_b[:, None] * OS1 + offs_h[None, :] * OS2
    tl.store(hy_ptr + o_off, h.to(hy_ptr.dtype.element_ty), mask=smask)
    tl.store(cy_ptr + o_off, c.to(cy_ptr.dtype.element_ty), mask=smask)


# ----------------------------------------------------------------------------- #
# one layer: forward direction, plus the reverse direction when bidirectional
# ----------------------------------------------------------------------------- #
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1, num_stages=1),
        triton.Config({}, num_warps=1, num_stages=2),
        triton.Config({}, num_warps=2, num_stages=1),
        triton.Config({}, num_warps=2, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=2),
    ],
    key=["KEY"],
)
@triton.jit
def _lstm_layer_kernel(
    x_ptr,
    seq_ptr,
    h_ptr,
    c_ptr,
    hy_ptr,
    cy_ptr,
    wih0,
    whh0,
    bih0,
    bhh0,
    wih1,
    whh1,
    bih1,
    bhh1,
    X_ST_S: tl.constexpr,
    X_ST_B: tl.constexpr,
    X_ST_F: tl.constexpr,
    IN_W: tl.constexpr,
    SEQ_ST_S: tl.constexpr,
    SEQ_ST_B: tl.constexpr,
    HS0: tl.constexpr,
    HS1: tl.constexpr,
    HS2: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    OS2: tl.constexpr,
    WIH0_R: tl.constexpr,
    WIH0_C: tl.constexpr,
    WHH0_R: tl.constexpr,
    WHH0_C: tl.constexpr,
    WIH1_R: tl.constexpr,
    WIH1_C: tl.constexpr,
    WHH1_R: tl.constexpr,
    WHH1_C: tl.constexpr,
    B_ST: tl.constexpr,
    SIDX0: tl.constexpr,
    SIDX1: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BIDIR: tl.constexpr,
    IPREC: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_H: tl.constexpr,
    KEY,  # runtime autotune cache key: dtype and shape are already constexpr, so
    # this only exists to give the tuner one cache entry per (dtype, shape)
):
    _lstm_dir(
        x_ptr,
        seq_ptr,
        h_ptr,
        c_ptr,
        hy_ptr,
        cy_ptr,
        wih0,
        whh0,
        bih0,
        bhh0,
        X_ST_S,
        X_ST_B,
        X_ST_F,
        IN_W,
        SEQ_ST_S,
        SEQ_ST_B,
        HS0,
        HS1,
        HS2,
        OS0,
        OS1,
        OS2,
        WIH0_R,
        WIH0_C,
        WHH0_R,
        WHH0_C,
        B_ST,
        SIDX0,
        0,
        T,
        B,
        H,
        HAS_BIAS,
        False,
        IPREC,
        BLOCK_B,
        BLOCK_H,
    )
    if BIDIR:
        _lstm_dir(
            x_ptr,
            seq_ptr,
            h_ptr,
            c_ptr,
            hy_ptr,
            cy_ptr,
            wih1,
            whh1,
            bih1,
            bhh1,
            X_ST_S,
            X_ST_B,
            X_ST_F,
            IN_W,
            SEQ_ST_S,
            SEQ_ST_B,
            HS0,
            HS1,
            HS2,
            OS0,
            OS1,
            OS2,
            WIH1_R,
            WIH1_C,
            WHH1_R,
            WHH1_C,
            B_ST,
            SIDX1,
            H,
            T,
            B,
            H,
            HAS_BIAS,
            True,
            IPREC,
            BLOCK_B,
            BLOCK_H,
        )


# ----------------------------------------------------------------------------- #
# host side
# ----------------------------------------------------------------------------- #
def _next_pow2(v: int) -> int:
    return 1 << (v - 1).bit_length()


def _pow2_at_least_16(v: int) -> int:
    return max(16, _next_pow2(max(int(v), 1)))


def _matrix_strides(t, rows, cols):
    if t.numel() != rows * cols:
        raise RuntimeError(
            f"lstm: invalid weight with {t.numel()} elements, expected {rows}x{cols}"
        )
    if t.dim() == 2:
        return t.stride(0), t.stride(1)
    if t.dim() == 1:
        return cols, 1
    raise RuntimeError("lstm: weights must be 1-D or 2-D")


def _bias_stride(t, size):
    if t.numel() != size:
        raise RuntimeError(
            f"lstm: invalid bias with {t.numel()} elements, expected {size}"
        )
    if t.dim() != 1:
        raise RuntimeError("lstm: bias tensors must be 1-D")
    return t.stride(0)


def _validate(input, hx, params, has_biases, num_layers, dropout, bidirectional):
    if input.dim() != 3:
        raise RuntimeError("lstm: input must have 3 dimensions")
    if not isinstance(hx, (tuple, list)) or len(hx) != 2:
        raise RuntimeError("lstm expects two hidden states")
    if num_layers <= 0:
        raise RuntimeError("lstm: num_layers must be greater than zero")
    if not 0.0 <= dropout <= 1.0:
        raise RuntimeError("lstm: dropout probability must be between 0 and 1")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError("lstm supports float16, bfloat16, and float32")
    h0, c0 = hx
    if h0.shape != c0.shape:
        raise RuntimeError("lstm: hidden and cell states must have the same shape")
    if h0.dim() != 3:
        raise RuntimeError("lstm: hidden and cell states must have 3 dimensions")
    num_directions = 2 if bidirectional else 1
    expected = num_layers * num_directions
    if h0.shape[0] != expected:
        raise RuntimeError(
            f"lstm: expected {expected} hidden state rows, got {h0.shape[0]}"
        )
    expected_params = expected * (4 if has_biases else 2)
    if len(params) != expected_params:
        raise RuntimeError(
            f"lstm: expected {expected_params} parameter tensors, got {len(params)}"
        )
    if h0.device != input.device or c0.device != input.device:
        raise RuntimeError("lstm: input and states must share a device")
    if h0.dtype != input.dtype or c0.dtype != input.dtype:
        raise RuntimeError("lstm: input and states must share a dtype")


def lstm(
    input,
    hx,
    params,
    has_biases=True,
    num_layers=1,
    dropout=0.0,
    train=False,
    bidirectional=False,
    batch_first=False,
):
    logger.debug("GEMS_MTHREADS LSTM")
    _validate(input, hx, params, has_biases, num_layers, dropout, bidirectional)

    if batch_first:
        batch, seq, input_size = input.shape
        x_st_s, x_st_b = input.stride(1), input.stride(0)
    else:
        seq, batch, input_size = input.shape
        x_st_s, x_st_b = input.stride(0), input.stride(1)
    x_st_f = input.stride(2)

    if seq == 0:
        raise RuntimeError("Expected sequence length to be larger than 0 in RNN")

    h0, c0 = hx[0], hx[1]
    hidden = h0.shape[2]
    ndir = 2 if bidirectional else 1
    layers = num_layers
    device = input.device
    dtype = input.dtype

    if train and dropout != 0.0 and layers > 1:
        raise NotImplementedError(
            "lstm: training dropout requires the framework RNG stream and is not "
            "reproducible with a device kernel"
        )

    hy = torch.empty((layers * ndir, batch, hidden), device=device, dtype=dtype)
    cy = torch.empty((layers * ndir, batch, hidden), device=device, dtype=dtype)

    if batch_first:
        output = torch.empty((batch, seq, hidden * ndir), device=device, dtype=dtype)
        f_st_s, f_st_b = output.stride(1), output.stride(0)
    else:
        output = torch.empty((seq, batch, hidden * ndir), device=device, dtype=dtype)
        f_st_s, f_st_b = output.stride(0), output.stride(1)

    # ping-pong scratch for the inter-layer sequence (always seq-major, dense)
    nbuf = max(0, min(2, layers - 1))
    bufs = [
        torch.empty((seq, batch, hidden * ndir), device=device, dtype=dtype)
        for _ in range(nbuf)
    ]
    m_st_s, m_st_b = batch * hidden * ndir, hidden * ndir

    os0, os1, os2 = hy.stride(0), hy.stride(1), hy.stride(2)
    hs0, hs1, hs2 = h0.stride(0), h0.stride(1), h0.stride(2)

    # The fused dot interleaves x and h along one reduction axis of width
    # BLOCK_H, so BLOCK_H must cover every layer's input width as well as the
    # hidden width (layer 0 reads input_size, later layers read ndir*hidden).
    block_b = 16
    block_h = _pow2_at_least_16(max(hidden, input_size, ndir * hidden))
    grid = (triton.cdiv(batch, block_b),)

    # fp32 operands have no native tensor-core mma on this target, so plain
    # "ieee" is emulated at roughly 4x the per-MAC cost of the 16-bit dot.
    # "tf32x3" keeps fp32-class accuracy (three tf32 passes) on the tensor core.
    # 16-bit operands ignore input_precision entirely.
    iprec = "tf32x3" if dtype is torch.float32 else "ieee"

    # one autotune cache entry per (dtype, shape); all shape/stride params are
    # constexpr so the kernel is already specialised per shape
    dt_id = 0 if dtype is torch.float16 else (1 if dtype is torch.float32 else 2)
    at_key = (((dt_id * 1009 + hidden) * 1009 + seq) * 1009 + batch) * 1009 + input_size

    group = 4 if has_biases else 2
    for layer in range(layers):
        if layer == 0:
            xptr = input
            st_s, st_b, st_f, in_w = x_st_s, x_st_b, x_st_f, input_size
        else:
            xptr = bufs[(layer - 1) % nbuf]
            st_s, st_b, st_f, in_w = m_st_s, m_st_b, 1, ndir * hidden

        if layer < layers - 1:
            out = bufs[layer % nbuf]
            o_st_s, o_st_b = m_st_s, m_st_b
        else:
            out = output
            o_st_s, o_st_b = f_st_s, f_st_b

        base0 = group * (layer * ndir + 0)
        w_ih0, w_hh0 = params[base0], params[base0 + 1]
        if has_biases:
            b_ih0, b_hh0 = params[base0 + 2], params[base0 + 3]
            b_st = _bias_stride(b_ih0, 4 * hidden)
        else:
            b_ih0 = b_hh0 = w_ih0
            b_st = 1
        wih0_r, wih0_c = _matrix_strides(w_ih0, 4 * hidden, in_w)
        whh0_r, whh0_c = _matrix_strides(w_hh0, 4 * hidden, hidden)

        if ndir > 1:
            base1 = group * (layer * ndir + 1)
            w_ih1, w_hh1 = params[base1], params[base1 + 1]
            if has_biases:
                b_ih1, b_hh1 = params[base1 + 2], params[base1 + 3]
            else:
                b_ih1 = b_hh1 = w_ih1
            wih1_r, wih1_c = _matrix_strides(w_ih1, 4 * hidden, in_w)
            whh1_r, whh1_c = _matrix_strides(w_hh1, 4 * hidden, hidden)
        else:
            w_ih1 = w_hh1 = b_ih1 = b_hh1 = w_ih0
            wih1_r, wih1_c = wih0_r, wih0_c
            whh1_r, whh1_c = whh0_r, whh0_c

        if batch > 0:
            _lstm_layer_kernel[grid](
                xptr,
                out,
                h0,
                c0,
                hy,
                cy,
                w_ih0,
                w_hh0,
                b_ih0,
                b_hh0,
                w_ih1,
                w_hh1,
                b_ih1,
                b_hh1,
                st_s,
                st_b,
                st_f,
                in_w,
                o_st_s,
                o_st_b,
                hs0,
                hs1,
                hs2,
                os0,
                os1,
                os2,
                wih0_r,
                wih0_c,
                whh0_r,
                whh0_c,
                wih1_r,
                wih1_c,
                whh1_r,
                whh1_c,
                b_st,
                layer * ndir,
                layer * ndir + 1,
                hidden,
                seq,
                batch,
                has_biases,
                ndir > 1,
                iprec,
                block_b,
                block_h,
                at_key,
            )

    return output, hy, cy
