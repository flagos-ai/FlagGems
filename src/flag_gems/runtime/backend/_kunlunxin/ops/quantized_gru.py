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
#
# Kunlunxin specialization of ``quantized_gru``.
#
# Why this override exists (2026-12-15)
# -------------------------------------
# The general implementation (src/flag_gems/ops/quantized_gru.py) can not run on
# this target: the official baseline is 26/26 accuracy failed + benchmark
# failed, with compiler errors that are structural, not tuning:
#   * type mismatch in the 2-D ``tl.dot`` projection kernel
#   * type mismatch inside the reduce lowering of ``tl.sum(..., axis=0)``
#     (persistent GRU kernels)
#   * pointer shape mismatch in the fp persistent kernel
# A 2-D reduction along axis 0 is rejected by this backend ("axis must not be 0
# for 2D+ shapes"), so the persistent kernels can not be repaired in place.
#
# Structure (round 2)
# -------------------
# The projection and the recurrent gate matvec are the whole cost of this
# operator, and on the SIMT path a matvec expressed as
# ``tl.sum(w * h, axis=1)`` only reaches ~80 GFLOP/s while the baseline
# runs ~350 GFLOP/s.  ``tl.dot`` reaches ~10 TFLOP/s here, so both products are
# now GEMMs (see ``_quantized_gru_dot.py``):
#   * input projection: one dot per tile over all (t, b) rows and all gates,
#   * recurrent matvec: per timestep, the batch block is the M dimension, so the
#     recurrent weight tile is shared by the whole block (the SIMT form re-read
#     all 3*H*H weights once per batch row).
#
# The GRU nonlinearity cannot live in those kernels: on this backend, kernels
# that carry ``tl.dot`` do not support elementwise transcendentals reliably.
# The dot kernels therefore materialise the raw pre-activations to global
# memory and the gate kernel below (no dot) applies sigmoid/tanh on the loaded
# tile.  That is 2 launches per timestep; the SIMT matvec it replaces was 4x
# slower per step.
#
# Other backend constraints honoured here (all established by probes on card 6):
#   * masked access is unreliable -> every index is clamped (idempotent at the
#     boundary) and the value is zeroed with tl.where outside reductions
#   * per-step masked hy stores get silently dropped -> one post-loop copy from
#     the verified output staging
#   * non power-of-two widths are zero padded to the next power of two so every
#     compute tile stays mask free
#   * no vector integer division (returns 0 here) - gate/direction indices stay
#     scalar
# Everything below the kernels is allocation / layout staging / kernel launch.

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ._quantized_gru_dot import _proj_dot_kernel, _rec_dot_kernel

logger = logging.getLogger(__name__)

_TILE = 128  # staging tile edge
_DOT_COLS = 128  # max dot column tile (must divide 3*HP and be a power of two)
_MIN_DOT = 16  # tl.dot requires every dimension >= 16
_PARAM_CACHE = OrderedDict()
_PAD_CACHE = OrderedDict()
_CACHE_LOCK = threading.Lock()
_PARAM_CACHE_LIMIT = 64
_PAD_CACHE_LIMIT = 128


# --------------------------------------------------------------------------- #
# elementwise helpers
# --------------------------------------------------------------------------- #
@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp(0.0 - x))


@triton.jit
def _tanh(x):
    # exp(-2|x|) can not overflow; mirror the sign explicitly
    ax = tl.abs(x)
    e = tl.exp(0.0 - 2.0 * ax)
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x < 0.0, 0.0 - t, t)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _tile(n):
    return max(64, _next_pow2(n))


def _batch_block(n):
    """dot M dimension: at least 16 and a power of two."""
    return max(_MIN_DOT, _next_pow2(n))


def _row_block(rows):
    """Rows per projection program; ``rows`` is padded up to a multiple."""
    for cand in (64, 32, 16):
        if rows >= cand:
            return cand
    return _MIN_DOT


def _col_block(limit):
    """Power-of-two column tile that divides ``limit`` (3*HP or IP)."""
    b = _DOT_COLS
    while b > _MIN_DOT and limit % b != 0:
        b //= 2
    return max(_MIN_DOT, b)


# --------------------------------------------------------------------------- #
# 1) packed-weight dequantization: int8/fp16 [3H, in] -> fp32 [IP, 3*HP]
# --------------------------------------------------------------------------- #
@triton.jit
def _dequant_w_kernel(
    src_ptr,
    scale_ptr,
    zp_ptr,
    dst_ptr,
    H,
    in_cols,
    IN_CHUNK: tl.constexpr,
    HP: tl.constexpr,
    IP: tl.constexpr,
    BLOCK: tl.constexpr,
    QUANT: tl.constexpr,
):
    row = tl.program_id(
        0
    )  # 0 .. 3*H-1, gate-major (scalar: vector int div is broken here)
    d = tl.program_id(1)  # direction block of the staged x layout
    offs = tl.arange(0, BLOCK)
    kmask = offs < IN_CHUNK
    # clamp the read index: a masked load still forms its address on this
    # backend, and dropping the mask would read past the packed weight row
    c = d * IN_CHUNK + tl.minimum(offs, IN_CHUNK - 1)
    v = tl.load(src_ptr + row * in_cols + c)
    if QUANT:
        s = tl.load(scale_ptr + row).to(tl.float32)
        z = tl.load(zp_ptr + row).to(tl.int32)
        f = (v.to(tl.int32) - z).to(tl.float32) * s
    else:
        f = v.to(tl.float32)
    f = tl.where(kmask, f, 0.0)
    g = row // H
    j = row - g * H
    drow = g * HP + j
    # transposed layout [IP, 3*HP]: one program per weight row, masked store -
    # the documented relayout shape that writes correctly on this backend
    tl.store(dst_ptr + (d * BLOCK + offs) * (3 * HP) + drow, f, mask=kmask)


@triton.jit
def _pad_vec_kernel(src_ptr, dst_ptr, H, HP: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    m = j < H
    v = tl.load(src_ptr + g * H + tl.minimum(j, H - 1)).to(tl.float32)
    v = tl.where(m, v, 0.0)
    tl.store(dst_ptr + g * HP + j, v, mask=m)


@triton.jit
def _fake_quant_rows_kernel(src_ptr, dst_ptr, COLS: tl.constexpr, BLOCK: tl.constexpr):
    """Dynamic symmetric per-row qint8 activation quantization.

    A row's activations are quantized to int8 with ``scale = max|x| / 127``
    and immediately dequantized back to fp32 so the existing fp32 dot kernels
    consume the same values an int8 projection would.  This preserves the
    dynamic activation quantization of ``torch.quantized_gru``; feeding raw
    fp32 activations to dequantized weights is not equivalent when a row has a
    wide dynamic range.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < COLS
    # clamp the load index: masked loads still form addresses on this backend
    v = tl.load(src_ptr + row * COLS + tl.minimum(offs, COLS - 1)).to(tl.float32)
    v = tl.where(m, v, 0.0)
    amax = tl.max(tl.abs(v), axis=0)
    scale = tl.where(amax > 0.0, amax / 127.0, 1.0)
    q = v / scale
    # round half away from zero, matching the generic row-wise quantizer
    q = tl.where(q >= 0.0, tl.floor(q + 0.5), tl.ceil(q - 0.5))
    q = tl.maximum(tl.minimum(q, 127.0), -127.0)
    tl.store(dst_ptr + row * COLS + offs, q * scale, mask=m)


# --------------------------------------------------------------------------- #
# 2) staging copies
# --------------------------------------------------------------------------- #
@triton.jit
def _stage_x_kernel(
    src_ptr,
    dst_ptr,
    N,
    in_cols,
    st_xt,
    st_xb,
    st_xk,
    IP: tl.constexpr,
    BLOCK: tl.constexpr,
    PACKED: tl.constexpr,
):
    o = tl.arange(0, BLOCK)
    m = o < in_cols
    oc = tl.minimum(o, in_cols - 1)
    if PACKED:
        row = tl.program_id(0)
        src = src_ptr + row * st_xt + oc * st_xk
        dst = dst_ptr + row * IP + o
    else:
        # 2-D grid: a scalar `row // N` (runtime N) is opaque to the vectoriser
        # and devectorises the whole copy (measured 10x)
        t = tl.program_id(0)
        b = tl.program_id(1)
        src = src_ptr + t * st_xt + b * st_xb + oc * st_xk
        dst = dst_ptr + (t * N + b) * IP + o
    v = tl.load(src).to(tl.float32)
    v = tl.where(m, v, 0.0)
    tl.store(dst, v)


@triton.jit
def _stage_hx_kernel(
    src_ptr, dst_ptr, H, st_n, st_h, HP: tl.constexpr, BLOCK: tl.constexpr
):
    b = tl.program_id(0)
    o = tl.arange(0, BLOCK)
    m = o < H
    v = tl.load(src_ptr + b * st_n + tl.minimum(o, H - 1) * st_h).to(tl.float32)
    v = tl.where(m, v, 0.0)
    tl.store(dst_ptr + b * HP + o, v)


@triton.jit
def _final_h_kernel(
    out_ptr,
    dst_ptr,
    toff_ptr,
    len_ptr,
    T,
    N,
    H,
    DIR_OFF,
    OUT_STRIDE: tl.constexpr,
    HP: tl.constexpr,
    BLOCK: tl.constexpr,
    REVERSE: tl.constexpr,
    PACKED: tl.constexpr,
):
    """Copy the hidden state of each sequence's last processed step out of the
    padded staging: exact for packed batches (ragged lengths) and independent of
    masked stores inside the recurrence loop."""
    b = tl.program_id(0)
    o = tl.arange(0, BLOCK)
    m = o < H
    if PACKED:
        ln = tl.load(len_ptr + b).to(tl.int32)
        if REVERSE:
            lt = 0
        else:
            lt = ln - 1
        row = tl.load(toff_ptr + lt).to(tl.int32) + b
    else:
        if REVERSE:
            row = b
        else:
            row = (T - 1) * N + b
    # clamp the column index: lanes past H re-read/re-write column H-1, which
    # is idempotent, so a dropped mask can not corrupt the row
    oc = tl.minimum(o, H - 1)
    v = tl.load(out_ptr + row * OUT_STRIDE + DIR_OFF + oc)
    dl = dst_ptr.dtype.element_ty
    tl.store(dst_ptr + b * H + oc, v.to(dl), mask=m)


@triton.jit
def _store_output_kernel(
    src_ptr,
    dst_ptr,
    N,
    H,
    st_ot,
    st_on,
    st_oh,
    DIRS: tl.constexpr,
    PACKED: tl.constexpr,
    HP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    d = tl.program_id(2)
    if PACKED:
        b = 0
        t = tl.program_id(0)
        row = t
    else:
        t = tl.program_id(0)
        b = tl.program_id(1)
        row = t * N + b
    o = tl.arange(0, BLOCK)
    m = o < H
    v = tl.load(src_ptr + row * (DIRS * HP) + d * HP + o)
    dl = dst_ptr.dtype.element_ty
    tl.store(
        dst_ptr + t * st_ot + b * st_on + d * H + tl.minimum(o, H - 1) * st_oh,
        v.to(dl),
        mask=m,
    )


# --------------------------------------------------------------------------- #
# 3) one recurrence step's gate math (no dot: transcendentals)
# --------------------------------------------------------------------------- #
@triton.jit
def _gru_gate_kernel(
    raw_ptr,
    pre_ptr,
    bih_ptr,
    bhh_ptr,
    h_prev_ptr,
    h_out_ptr,
    out_ptr,
    N: tl.constexpr,
    H: tl.constexpr,
    DIR_OFF: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    HP: tl.constexpr,
    BLOCK_HC: tl.constexpr,
):
    """One recurrence step, dense (non packed) path.

    ``pre_ptr``/``out_ptr`` are the host-offset views of this timestep's first
    row and the grid covers real batch rows only, so every address is an affine
    function of the program id.  That matters: a base pointer derived from a
    runtime ``tl.where`` scalar devectorises every access here (measured 5x).
    Rows of the padded batch (needed by the dot's M dimension) are never touched,
    they stay zero.
    """
    b = tl.program_id(0)
    c = tl.program_id(1)
    o = c * BLOCK_HC + tl.arange(0, BLOCK_HC)

    rb = raw_ptr + b * (3 * HP) + o
    acc_r = tl.load(rb)
    acc_z = tl.load(rb + HP)
    acc_n = tl.load(rb + 2 * HP)
    pb = pre_ptr + b * (3 * HP) + o
    in_r = tl.load(pb)
    in_z = tl.load(pb + HP)
    in_n = tl.load(pb + 2 * HP)
    ib = bih_ptr + o
    hb = bhh_ptr + o
    reset = _sigmoid(in_r + acc_r + tl.load(ib) + tl.load(hb))
    update = _sigmoid(in_z + acc_z + tl.load(ib + HP) + tl.load(hb + HP))
    # the input bias of the n gate is added *outside* the reset factor
    # (n = tanh(W_in x + b_in + r * (W_hn h + b_hn)))
    new = _tanh(in_n + tl.load(ib + 2 * HP) + reset * (acc_n + tl.load(hb + 2 * HP)))

    h_old = tl.load(h_prev_ptr + b * HP + o)
    h_new = (h_old - new) * update + new
    # pad lanes stay exactly zero (h_old, weights, both biases are zero there)
    tl.store(h_out_ptr + b * HP + o, h_new)
    tl.store(out_ptr + b * OUT_STRIDE + DIR_OFF + o, h_new)


@triton.jit
def _gru_gate_packed_kernel(
    raw_ptr,
    pre_ptr,
    bih_ptr,
    bhh_ptr,
    h_prev_ptr,
    h_out_ptr,
    out_ptr,
    toff_ptr,
    len_ptr,
    t_idx,
    T,
    N,
    H,
    DIR_OFF,
    dump_row,
    OUT_STRIDE: tl.constexpr,
    HP: tl.constexpr,
    BLOCK_HC: tl.constexpr,
    REVERSE: tl.constexpr,
):
    """Packed (ragged ``batch_sizes``) path: rows come from a lookup table, so the
    addressing is data dependent - correct first, this path is not benchmarked.

    Inactive (t, b) slots read row 0 and store to the scratch row.  Every HP
    lane of the output staging row is written (counting the zero-padded lanes
    past H): the following layer reads the full HP block, so leaving padding
    lanes from an empty allocation would let stale NaNs propagate through the
    zeroed weight padding.
    """
    b = tl.program_id(0)
    c = tl.program_id(1)
    o = c * BLOCK_HC + tl.arange(0, BLOCK_HC)
    valid = b < N
    ln = tl.load(len_ptr + b, mask=valid, other=0).to(tl.int32)
    if REVERSE:
        lt = tl.maximum(ln - 1 - t_idx, 0)
    else:
        lt = t_idx
    active = valid & (t_idx < ln)
    row = tl.load(toff_ptr + lt, mask=active, other=0).to(tl.int32) + b
    ld_row = tl.where(active, row, 0)
    st_row = tl.where(active, row, dump_row)

    rb = raw_ptr + b * (3 * HP) + o
    acc_r = tl.load(rb)
    acc_z = tl.load(rb + HP)
    acc_n = tl.load(rb + 2 * HP)
    pb = pre_ptr + ld_row * (3 * HP) + o
    in_r = tl.load(pb)
    in_z = tl.load(pb + HP)
    in_n = tl.load(pb + 2 * HP)
    ib = bih_ptr + o
    hb = bhh_ptr + o
    reset = _sigmoid(in_r + acc_r + tl.load(ib) + tl.load(hb))
    update = _sigmoid(in_z + acc_z + tl.load(ib + HP) + tl.load(hb + HP))
    new = _tanh(in_n + tl.load(ib + 2 * HP) + reset * (acc_n + tl.load(hb + 2 * HP)))

    h_old = tl.load(h_prev_ptr + b * HP + o)
    h_new = (h_old - new) * update + new
    tl.store(h_out_ptr + b * HP + o, h_new)
    # unmasked over the whole power-of-two hidden tile: pad lanes are exactly
    # zero (h_old, pre, raw, weights and biases are zero there), and writing
    # them prevents stale NaNs from surviving in out_p for the next layer
    tl.store(out_ptr + st_row * OUT_STRIDE + DIR_OFF + o, h_new)


# --------------------------------------------------------------------------- #
# host side: packed parameter unpacking (CellParamsBase)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _RawLinear:
    weight: torch.Tensor  # int8 [3H, in] or fp16 [3H, in] (device)
    scale: torch.Tensor  # fp32 [3H] (device) or None
    zero_point: torch.Tensor  # int32 [3H] (device) or None
    bias: torch.Tensor  # fp32 [3H] (device)
    quantized: bool


@dataclass(frozen=True)
class _RawCell:
    ih: _RawLinear
    hh: _RawLinear


def _unwrap_state(obj):
    state = obj.__getstate__()
    if (
        isinstance(state, tuple)
        and len(state) == 2
        and isinstance(state[0], (tuple, list))
    ):
        return state[0]
    return state


def _unpack_linear(packed, fp16):
    op = (
        torch.ops.quantized.linear_unpack_fp16
        if fp16
        else torch.ops.quantized.linear_unpack
    )
    try:
        return op(packed)
    except (RuntimeError, TypeError, AttributeError):
        state = _unwrap_state(packed)
        if isinstance(state, (tuple, list)) and len(state) >= 2:
            payload = state[0]
            if isinstance(payload, (tuple, list)) and len(payload) >= 2:
                return payload[0], payload[1]
            return state[0], state[1]
        raise


def _expand_qparams(qweight, output_rows):
    per_channel = {
        torch.per_channel_affine,
        torch.per_channel_symmetric,
        torch.per_channel_affine_float_qparams,
    }
    if qweight.qscheme() in per_channel:
        if qweight.q_per_channel_axis() != 0:
            raise NotImplementedError("GRU packed weights need output-channel qparams")
        scales = qweight.q_per_channel_scales().to(torch.float32)
        zero_points = qweight.q_per_channel_zero_points().to(torch.int32)
    else:
        scales = torch.full(
            (output_rows,), float(qweight.q_scale()), dtype=torch.float32
        )
        zero_points = torch.full(
            (output_rows,), int(qweight.q_zero_point()), dtype=torch.int32
        )
    return scales, zero_points


def _raw_linear(weight, bias, device):
    out_rows = weight.shape[0]
    if bias is None:
        bias = torch.zeros(out_rows, dtype=torch.float32)
    bias = bias.to(device=device, dtype=torch.float32).contiguous()
    if weight.dtype in (torch.qint8, torch.quint8):
        if weight.dtype is not torch.qint8:
            raise NotImplementedError(
                "Only signed qint8 packed GRU weights are supported"
            )
        scales, zero_points = _expand_qparams(weight, out_rows)
        raw = weight.int_repr().to(device=device, dtype=torch.int8).contiguous()
        return _RawLinear(
            raw,
            scales.to(device=device).contiguous(),
            zero_points.to(device=device).contiguous(),
            bias,
            True,
        )
    return _RawLinear(weight.to(device).contiguous(), None, None, bias, False)


def _raw_cell(param, device):
    key = (id(param), str(device))
    with _CACHE_LOCK:
        hit = _PARAM_CACHE.get(key)
        if hit is not None and hit[0] is param:
            _PARAM_CACHE.move_to_end(key)
            return hit[1]
    state = _unwrap_state(param)
    if not isinstance(state, (tuple, list)) or not state:
        raise TypeError("Invalid quantized GRU CellParamsBase state")
    kind = state[0]
    if kind == "quantized_dynamic":
        packed = state[4]
        if len(packed) != 2:
            raise ValueError("Expected packed input-hidden and hidden-hidden weights")
        w_ih, b_ih_p = _unpack_linear(packed[0], False)
        w_hh, b_hh_p = _unpack_linear(packed[1], False)
        biases = state[1]
        b_ih = b_ih_p if b_ih_p is not None else biases[0]
        b_hh = b_hh_p if b_hh_p is not None else biases[1]
    elif kind == "quantized_fp16":
        packed = state[4]
        if len(packed) != 2:
            raise ValueError("Expected two fp16 packed GRU weights")
        w_ih, b_ih = _unpack_linear(packed[0], True)
        w_hh, b_hh = _unpack_linear(packed[1], True)
    elif kind == "quantized":
        w_ih, w_hh, b_ih, b_hh = state[1][:4]
    else:
        raise NotImplementedError(f"Unsupported quantized GRU parameter kind: {kind}")
    cell = _RawCell(_raw_linear(w_ih, b_ih, device), _raw_linear(w_hh, b_hh, device))
    if cell.ih.quantized != cell.hh.quantized:
        raise ValueError("GRU input and recurrent weights must share the packing type")
    with _CACHE_LOCK:
        _PARAM_CACHE[key] = (param, cell)
        _PARAM_CACHE.move_to_end(key)
        while len(_PARAM_CACHE) > _PARAM_CACHE_LIMIT:
            _PARAM_CACHE.popitem(last=False)
    return cell


# --------------------------------------------------------------------------- #
# host side: padded fp32 device copies (cached per shape)
# --------------------------------------------------------------------------- #
def _pad_linear(lin, in_cols, in_chunk, IP, HP, H):
    """Dequantize + pad a packed weight into the transposed [IP, 3*HP] dot layout
    plus its padded bias vector."""
    key = (id(lin.weight), str(lin.bias.device), in_cols, in_chunk, IP, HP, H)
    with _CACHE_LOCK:
        hit = _PAD_CACHE.get(key)
        if hit is not None and hit[0] is lin.weight:
            _PAD_CACHE.move_to_end(key)
            return hit[1]
    dev = lin.bias.device
    w = torch.zeros((IP, 3 * HP), dtype=torch.float32, device=dev)
    b = torch.zeros((3 * HP,), dtype=torch.float32, device=dev)
    out_rows = lin.weight.shape[0]
    # staged column layout: layer 0 input is one block of `in_chunk` columns
    # (padded to IP); later layers carry one block of H real columns per
    # direction, each padded to HP.
    nblk = max(1, in_cols // in_chunk)
    blk = IP // nblk
    _dequant_w_kernel[(out_rows, nblk)](
        lin.weight,
        lin.scale if lin.quantized else lin.weight,
        lin.zero_point if lin.quantized else lin.bias,
        w,
        H,
        in_cols,
        IN_CHUNK=in_chunk,
        HP=HP,
        IP=IP,
        BLOCK=blk,
        QUANT=lin.quantized,
        num_warps=4,
    )
    _pad_vec_kernel[(3,)](
        lin.bias,
        b,
        H,
        HP=HP,
        BLOCK=HP,
        num_warps=4,
    )
    packed = (w, b)
    with _CACHE_LOCK:
        _PAD_CACHE[key] = (lin.weight, packed)
        _PAD_CACHE.move_to_end(key)
        while len(_PAD_CACHE) > _PAD_CACHE_LIMIT:
            _PAD_CACHE.popitem(last=False)
    return packed


# --------------------------------------------------------------------------- #
# host side: per (layer, direction) driver
# --------------------------------------------------------------------------- #
def _launch_proj(x, wt, pre, rows, IP, HP):
    br = _row_block(rows)
    rp = triton.cdiv(rows, br) * br
    batch = min(IP, HP, _DOT_COLS)
    bhc = _col_block(3 * HP)
    bhc = min(bhc, batch)
    nk = IP // bhc
    _proj_dot_kernel[(rp // br, (3 * HP) // bhc)](
        x,
        wt,
        pre,
        IP=IP,
        HP=HP,
        BR=br,
        BHC=bhc,
        NK=nk,
        num_warps=4,
    )


def _run_direction(
    pre,
    cell,
    bih,
    hx_src,
    hy_dst,
    out_p,
    seq_len,
    N,
    H,
    HP,
    dir_off,
    out_stride,
    reverse,
    packed,
    lengths,
    toff,
):
    dev = hx_src.device
    wt, bhh = _pad_linear(cell.hh, H, H, HP, HP, H)

    npp = _batch_block(N)
    h_a = torch.zeros((npp, HP), dtype=torch.float32, device=dev)
    h_b = torch.zeros((npp, HP), dtype=torch.float32, device=dev)
    # qint8 dynamic GRU quantizes the recurrent activation on every step; h_q
    # holds the dequantized copy fed to the matvec while the gate kernel keeps
    # the unquantized h_a for the residual (1 - z) * n + z * h_old
    quantized = cell.hh.quantized
    h_q = torch.zeros((npp, HP), dtype=torch.float32, device=dev) if quantized else None
    raw = torch.empty((npp, 3 * HP), dtype=torch.float32, device=dev)
    dump_row = out_p.shape[0] - 1  # scratch row of the staging buffer
    _stage_hx_kernel[(N,)](
        hx_src,
        h_a,
        H,
        hx_src.stride(0),
        hx_src.stride(1),
        HP=HP,
        BLOCK=_tile(H),
        num_warps=4,
    )
    dummy = h_a
    ln_ptr = lengths if lengths is not None else dummy
    tof_ptr = toff if toff is not None else dummy

    bhc = min(_col_block(3 * HP), HP)
    nk = HP // bhc
    # one program per batch row over the whole gate row: splitting the hidden
    # axis multiplies the per-chunk program overhead (measured 2.4x slower at
    # HP=256, 4 chunks) because each program re-reads its own raw/pre tiles
    gate_hc = min(HP, 256)
    gate_grid = (N, HP // gate_hc)
    for t in range(seq_len):
        if quantized:
            _fake_quant_rows_kernel[(N,)](
                h_a,
                h_q,
                COLS=HP,
                BLOCK=HP,
                num_warps=4,
            )
            rec_src = h_q
        else:
            rec_src = h_a
        _rec_dot_kernel[((3 * HP) // bhc,)](
            rec_src,
            wt,
            raw,
            HP=HP,
            BN=npp,
            BHC=bhc,
            NK=nk,
            num_warps=4,
        )
        if packed:
            _gru_gate_packed_kernel[gate_grid](
                raw,
                pre,
                bih,
                bhh,
                h_a,
                h_b,
                out_p,
                tof_ptr,
                ln_ptr,
                t,
                seq_len,
                N,
                H,
                dir_off,
                dump_row,
                OUT_STRIDE=out_stride,
                HP=HP,
                BLOCK_HC=gate_hc,
                REVERSE=reverse,
                num_warps=4,
            )
        else:
            # host-side timestep offsets keep every kernel address affine
            lt = seq_len - 1 - t if reverse else t
            _gru_gate_kernel[gate_grid](
                raw,
                pre[lt * N :],
                bih,
                bhh,
                h_a,
                h_b,
                out_p[lt * N :],
                N=N,
                H=H,
                DIR_OFF=dir_off,
                OUT_STRIDE=out_stride,
                HP=HP,
                BLOCK_HC=gate_hc,
                num_warps=4,
            )
        h_a, h_b = h_b, h_a
    _final_h_kernel[(N,)](
        out_p,
        hy_dst,
        tof_ptr,
        ln_ptr,
        seq_len,
        N,
        H,
        dir_off,
        OUT_STRIDE=out_stride,
        HP=HP,
        BLOCK=_tile(H),
        REVERSE=reverse,
        PACKED=packed,
        num_warps=4,
    )


def _stage_x(layer_input, rows, in_cols, N, IP, packed):
    br = _row_block(rows)
    rp = triton.cdiv(rows, br) * br
    # the projection dot reads whole row blocks: pad the staging to a full block
    x = torch.zeros((rp, IP), dtype=torch.float32, device=layer_input.device)
    if packed:
        st_xt, st_xb, st_xk = layer_input.stride(0), 0, layer_input.stride(1)
    else:
        st_xt, st_xb, st_xk = (
            layer_input.stride(0),
            layer_input.stride(1),
            layer_input.stride(2),
        )
    grid = (rows,) if packed else (rows // N, N)
    _stage_x_kernel[grid](
        layer_input,
        x,
        N,
        in_cols,
        st_xt,
        st_xb,
        st_xk,
        IP=IP,
        BLOCK=_tile(in_cols),
        PACKED=packed,
        num_warps=4,
    )
    return x


def _validate(input, hx, params, has_biases, num_layers, dropout, train, bidirectional):
    if not has_biases:
        raise NotImplementedError("quantized GRU without biases is not supported")
    if train or dropout != 0.0:
        raise NotImplementedError(
            "quantized GRU supports inference with dropout=0 only"
        )
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"Unsupported quantized GRU activation dtype: {input.dtype}")
    if hx.dtype != input.dtype or hx.device != input.device:
        raise ValueError("input and hx must have the same dtype and device")
    directions = 2 if bidirectional else 1
    if hx.ndim != 3 or hx.shape[0] != num_layers * directions:
        raise ValueError("hx has an invalid layer/direction dimension")
    if len(params) != num_layers * directions:
        raise ValueError("params must contain one CellParamsBase per layer/direction")


def _run(
    layer_input,
    hx,
    params,
    num_layers,
    bidirectional,
    packed,
    seq_len,
    N,
    rows,
    lengths,
    toff,
):
    dirs = 2 if bidirectional else 1
    H = hx.shape[2]
    HP = _tile(H)
    device = layer_input.device
    all_hidden = torch.empty_like(hx)
    real_in = layer_input.shape[-1]
    staged = False  # later layers consume the previous fps32 staging directly
    br = _row_block(rows)
    padded_rows = max(rows + 1, triton.cdiv(rows, br) * br)

    for layer in range(num_layers):
        cells = [_raw_cell(params[layer * dirs + d], device) for d in range(dirs)]
        if any(c.ih.weight.shape != (3 * H, real_in) for c in cells):
            raise ValueError("packed input-hidden weight has an invalid shape")
        if any(c.hh.weight.shape != (3 * H, H) for c in cells):
            raise ValueError("packed hidden-hidden weight has an invalid shape")
        if len({c.ih.quantized for c in cells}) != 1:
            raise ValueError("all directions in a layer must use the same weight dtype")
        quantized_act = cells[0].ih.quantized

        if staged:
            IP = dirs * HP
            in_chunk = H
            x = layer_input
        else:
            IP = _tile(real_in)
            in_chunk = real_in
            br0 = _row_block(rows)
            # a contiguous input whose width already equals the padded width
            # needs no staging copy: the projection dot can read it in place
            # (the padded tail rows are only read when rows is not a multiple of
            # the row block, and then they are written by an earlier block)
            if (
                not quantized_act
                and not packed
                and real_in == IP
                and layer_input.is_contiguous()
                and layer_input.dtype == torch.float32
                and rows % br0 == 0
            ):
                x = layer_input.view(rows, IP)
            else:
                x = _stage_x(layer_input, rows, real_in, N, IP, packed)
        if quantized_act:
            # dynamic input activation quantization for the qint8 path; the
            # qint8 weights are dequantized, so the activations must be
            # quantized/dequantized too (padded rows and columns stay zero)
            _fake_quant_rows_kernel[(rows,)](
                x,
                x,
                COLS=IP,
                BLOCK=_tile(IP),
                num_warps=4,
            )

        pre = torch.empty((padded_rows, 3 * HP), dtype=torch.float32, device=device)
        # one extra scratch row absorbs the stores of inactive packed (t, b)
        # slots so no store depends on mask honouring
        # every row/column that is read is written by the gate kernel first, so
        # the staging buffer needs no zero fill
        out_p = torch.empty(
            (padded_rows, dirs * HP), dtype=torch.float32, device=device
        )
        for d, cell in enumerate(cells):
            wih, bih = _pad_linear(cell.ih, real_in, in_chunk, IP, HP, H)
            _launch_proj(x, wih, pre, rows, IP, HP)
            _run_direction(
                pre,
                cell,
                bih,
                hx[layer * dirs + d],
                all_hidden[layer * dirs + d],
                out_p,
                seq_len,
                N,
                H,
                HP,
                d * HP,
                dirs * HP,
                d == 1,
                packed,
                lengths,
                toff,
            )
        layer_input = out_p
        staged = True
        real_in = dirs * H
    return layer_input, all_hidden, HP, dirs


def quantized_gru_input(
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
    logger.debug("GEMS_KUNLUNXIN QUANTIZED_GRU_INPUT")
    _validate(input, hx, params, has_biases, num_layers, dropout, train, bidirectional)
    if input.ndim != 3:
        raise ValueError("quantized_gru.input expects a 3-D input")
    if batch_first:
        N, seq_len, _ = input.shape
        strides = (input.stride(1), input.stride(0), input.stride(2))
    else:
        seq_len, N, _ = input.shape
        strides = input.stride()
    if seq_len <= 0 or N != hx.shape[1]:
        raise ValueError("invalid sequence length or batch size")
    # logical (T, N, C) view regardless of batch_first
    logical = input.as_strided(
        (seq_len, N, input.shape[-1]), strides, input.storage_offset()
    )
    rows = seq_len * N
    dirs = 2 if bidirectional else 1
    out_p, hidden, HP, dirs = _run(
        logical,
        hx,
        params,
        num_layers,
        bidirectional,
        False,
        seq_len,
        N,
        rows,
        None,
        None,
    )
    H = hx.shape[2]
    if batch_first:
        output = torch.empty(
            (N, seq_len, dirs * H), dtype=input.dtype, device=input.device
        )
        st_ot, st_on = output.stride(1), output.stride(0)
    else:
        output = torch.empty(
            (seq_len, N, dirs * H), dtype=input.dtype, device=input.device
        )
        st_ot, st_on = output.stride(0), output.stride(1)
    _store_output_kernel[(seq_len, N, dirs)](
        out_p,
        output,
        N,
        H,
        st_ot,
        st_on,
        output.stride(2),
        DIRS=dirs,
        PACKED=False,
        HP=HP,
        BLOCK=_tile(H),
        num_warps=4,
    )
    return output, hidden


def quantized_gru_data(
    data,
    batch_sizes,
    hx,
    params,
    has_biases,
    num_layers,
    dropout,
    train,
    bidirectional,
):
    logger.debug("GEMS_KUNLUNXIN QUANTIZED_GRU_DATA")
    _validate(data, hx, params, has_biases, num_layers, dropout, train, bidirectional)
    if data.ndim != 2 or batch_sizes.ndim != 1:
        raise ValueError("quantized_gru.data expects packed 2-D data and batch_sizes")
    sizes = [int(v) for v in batch_sizes.tolist()]
    if not sizes or sizes[0] <= 0:
        raise ValueError("batch_sizes must describe a non-empty packed sequence")
    if any(cur > prev or cur <= 0 for prev, cur in zip(sizes, sizes[1:])):
        raise ValueError("batch_sizes must be positive and non-increasing")
    offsets = []
    running = 0
    for s in sizes:
        offsets.append(running)
        running += s
    lengths = [0] * sizes[0]
    for s in sizes:
        for b in range(s):
            lengths[b] += 1
    if running != data.shape[0] or sizes[0] != hx.shape[1]:
        raise ValueError("packed data, batch_sizes and hx are inconsistent")
    dev = data.device
    toff = torch.tensor(offsets, dtype=torch.int64, device=dev)
    lenv = torch.tensor(lengths, dtype=torch.int64, device=dev)
    rows = running
    dirs = 2 if bidirectional else 1
    H = hx.shape[2]
    out_p, hidden, HP, dirs = _run(
        data,
        hx,
        params,
        num_layers,
        bidirectional,
        True,
        len(sizes),
        sizes[0],
        rows,
        lenv,
        toff,
    )
    output = torch.empty((rows, dirs * H), dtype=data.dtype, device=data.device)
    _store_output_kernel[(rows, 1, dirs)](
        out_p,
        output,
        sizes[0],
        H,
        output.stride(0),
        0,
        output.stride(1),
        DIRS=dirs,
        PACKED=True,
        HP=HP,
        BLOCK=_tile(H),
        num_warps=4,
    )
    return output, hidden


# Export the vendor override under the operator id expected by the
# ``check_exported_symbols`` ratchet; the implementation lives above.
quantized_gru = quantized_gru_input
