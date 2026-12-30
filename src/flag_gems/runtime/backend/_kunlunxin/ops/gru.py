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

"""Kunlunxin/XPU implementation of GRU.

The generic implementation relies on persistent/GEMV recurrences that use
cross-program synchronization; on this lowering an ``atomic_rmw`` inside an
``scf.while`` cannot be compiled, so those kernels are not usable here.  This
module keeps the same host pipeline (packed <-> padded conversion, input
projection, multi-layer/bidirectional handling) and runs the recurrence as, per
timestep:

* ``_gru_hidden_gemm_kernel_v``: one MMA GEMM for h @ W_hh + b_hh;
* ``_gru_gates_kernel_v``: a flat 1-D gate/update kernel that writes the next
  hidden state (and the output directly when a timestep slab is not contiguous);
* ``_gru_copy_out_kernel_v``: a single flat copy for contiguous outputs.

For common fp32 power-of-two hidden shapes a gate-major layout is used
(projection writes [T, 3, B, H], the hidden GEMM writes [3, B, H]) so the
per-step gate kernel runs pure contiguous 1-D loads/stores and keeps the
hidden state in place in the output buffer (one store per step).  Kernels are
launched through a cache of compiled kernel handles to avoid the ~20us Python
JIT dispatch cost per launch.  Other shapes (packed data, small hidden sizes,
fp64) use the three-step path below.

The three steps are kept separate on purpose.  Backend behaviour that shaped
this split (all measured on P800 with flagtree triton 3.6):

* ``tl.sigmoid`` and libdevice ``tanh`` are not lowered, so the activations are
  written with ``tl.exp``.
* An ``atomic_rmw`` inside ``scf.while`` does not compile, so no cross-program
  barrier persistent kernel is possible here; a whole-sequence kernel also
  exceeds the pipeline event limit as soon as it contains a dot.
* Fusing the gate math into the hidden GEMM gives wrong results: ``tl.exp`` on
  an MMA accumulator (or on any tile in a kernel containing a dot) is replaced
  by an inaccurate table path.
* A 2-D elementwise index expression and predicated (masked) flat accesses both
  lower to slow scalar accesses (~20-30x), so the elementwise kernels work on a
  flat unmasked range whenever the shape divides the tile.
* A kernel with two stores, or with a non-affine (computed) store, is several
  times slower than one with a single affine store.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.dropout import dropout as _dropout
from flag_gems.ops.gru import (
    _PACK_BLOCK,
    _batch_offsets_kernel,
    _bias_stride,
    _ceil_power_of_2,
    _copy_hx_slice,
    _empty,
    _param_group,
    _store_hx_slice,
    _transpose_weight,
    _validate_args,
    _validate_weight,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Tile caps for the per-step recurrence.  The exposed cluster count reported by
# this device is 8; keeping the grid within one or two waves avoids paying the
# per-program scheduling cost.
_STEP_ACC_CAP = 16384  # hidden-GEMM accumulator (BLOCK_B x BLOCK_N fp32)
_STEP_GRID_CAP = 32


@triton.jit
def _flat_load(ptr, mask, EXACT: tl.constexpr):
    # Predicated flat loads/stores lower to scalar accesses on this backend
    # (~20x slower); shapes that divide the tile take the unmasked path.
    if EXACT:
        return tl.load(ptr)
    return tl.load(ptr, mask=mask, other=0.0)


@triton.jit
def _flat_store(ptr, val, mask, EXACT: tl.constexpr):
    if EXACT:
        tl.store(ptr, val)
    else:
        tl.store(ptr, val, mask=mask)


@libentry()
@triton.jit
def _gru_proj_kernel_v(
    x_ptr,
    w_ih_ptr,
    b_ih_ptr,
    u_ptr,
    input_size,
    hidden_size,
    batch_size,
    x_stride_s,
    x_stride_b,
    x_stride_f,
    w_ih_stride_r,
    w_ih_stride_c,
    b_ih_stride,
    u_stride_s,
    u_stride_b,
    u_stride_f,
    HAS_BIAS: tl.constexpr,
    EXACT: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPUTE_DTYPE: tl.constexpr,
):
    # u[t, b, n] = sum_k x[t, b, k] * W_ih[k, n] + b_ih[n], with W_ih already
    # transposed to (input, 3 * hidden).  One program covers a (batch, gate)
    # tile at a single timestep.
    pid_b = tl.program_id(0)
    seq_idx = tl.program_id(1)
    pid_n = tl.program_id(2)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    b_mask = offs_b < batch_size
    n_mask = offs_n < 3 * hidden_size
    bn_mask = b_mask[:, None] & n_mask[None, :]

    acc = tl.zeros((BLOCK_B, BLOCK_N), dtype=COMPUTE_DTYPE)
    for k_block in range(0, tl.cdiv(input_size, BLOCK_K)):
        offs_k = k_block * BLOCK_K + tl.arange(0, BLOCK_K)
        x_off = (
            seq_idx * x_stride_s
            + offs_b[:, None] * x_stride_b
            + offs_k[None, :] * x_stride_f
        )
        w_off = offs_k[:, None] * w_ih_stride_r + offs_n[None, :] * w_ih_stride_c
        if EXACT:
            x = tl.load(x_ptr + x_off)
            w = tl.load(w_ih_ptr + w_off)
        else:
            x = tl.load(
                x_ptr + x_off,
                mask=b_mask[:, None] & (offs_k[None, :] < input_size),
                other=0.0,
            )
            w = tl.load(
                w_ih_ptr + w_off,
                mask=(offs_k[:, None] < input_size) & n_mask[None, :],
                other=0.0,
            )
        acc += tl.dot(x, w, out_dtype=COMPUTE_DTYPE, allow_tf32=False)

    if HAS_BIAS:
        if EXACT:
            b = tl.load(b_ih_ptr + offs_n * b_ih_stride)
        else:
            b = tl.load(b_ih_ptr + offs_n * b_ih_stride, mask=n_mask, other=0.0)
        acc += b[None, :]

    out_offsets = (
        seq_idx * u_stride_s
        + offs_b[:, None] * u_stride_b
        + offs_n[None, :] * u_stride_f
    )
    if EXACT:
        tl.store(u_ptr + out_offsets, acc)
    else:
        tl.store(u_ptr + out_offsets, acc, mask=bn_mask)


@libentry()
@triton.jit
def _gru_hidden_gemm_kernel_v(
    h_prev_ptr,
    w_hh_ptr,
    b_hh_ptr,
    pre_ptr,
    hidden_size,
    batch_size,
    w_hh_stride_r,
    w_hh_stride_c,
    b_hh_stride,
    pre_stride_b,
    pre_stride_n,
    HAS_BIAS: tl.constexpr,
    EXACT: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPUTE_DTYPE: tl.constexpr,
):
    # Hidden-side GEMM only: gh[b, n] = h[b, :] @ W_hh[n, :] + b_hh[n].
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    b_mask = offs_b[:, None] < batch_size
    n_mask = offs_n[None, :] < 3 * hidden_size
    out_mask = b_mask & n_mask

    acc = tl.zeros((BLOCK_B, BLOCK_N), dtype=COMPUTE_DTYPE)
    for k_block in range(0, tl.cdiv(hidden_size, BLOCK_K)):
        offs_k = k_block * BLOCK_K + tl.arange(0, BLOCK_K)
        h_off = offs_b[:, None] * hidden_size + offs_k[None, :]
        w_off = offs_k[:, None] * w_hh_stride_r + offs_n[None, :] * w_hh_stride_c
        if EXACT:
            h = tl.load(h_prev_ptr + h_off)
            w = tl.load(w_hh_ptr + w_off)
        else:
            h = tl.load(
                h_prev_ptr + h_off,
                mask=b_mask & (offs_k[None, :] < hidden_size),
                other=0.0,
            )
            w = tl.load(
                w_hh_ptr + w_off,
                mask=(offs_k[:, None] < hidden_size) & n_mask,
                other=0.0,
            )
        acc += tl.dot(h, w, out_dtype=COMPUTE_DTYPE, allow_tf32=False)

    if HAS_BIAS:
        if EXACT:
            b = tl.load(b_hh_ptr + offs_n * b_hh_stride)
        else:
            b = tl.load(
                b_hh_ptr + offs_n * b_hh_stride,
                mask=offs_n < 3 * hidden_size,
                other=0.0,
            )
        acc += b[None, :]

    pre_off = offs_b[:, None] * pre_stride_b + offs_n[None, :] * pre_stride_n
    if EXACT:
        tl.store(pre_ptr + pre_off, acc)
    else:
        tl.store(pre_ptr + pre_off, acc, mask=out_mask)


@libentry()
@triton.jit
def _gru_gates_kernel_v(
    u_ptr,
    pre_ptr,
    h_prev_ptr,
    h_next_ptr,
    batch_sizes_ptr,
    seq_idx,
    u_seq_stride,
    u_b_stride,
    u_f_stride,
    pre_b_stride,
    out_ptr,
    out_seq_stride,
    out_b_stride,
    out_f_stride,
    out_feature_offset,
    HIDDEN: tl.constexpr,
    BATCH: tl.constexpr,
    LOG2H: tl.constexpr,
    BLOCK: tl.constexpr,
    EXACT: tl.constexpr,
    PACKED: tl.constexpr,
    WRITE_OUT: tl.constexpr,
):
    # Gate activations + hidden update.  Addressed as a flat 1-D range over
    # (batch, hidden): a 2-D index expression lowers to uncoalesced scalar
    # accesses on this backend (~30x slower than the flat form), so the index
    # is rebuilt from the linear one.  A second store in the same kernel is
    # pathologically slow, so the output copy is a separate launch.
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < BATCH * HIDDEN
    if LOG2H >= 0:
        b = idx >> LOG2H
        h = idx - (b << LOG2H)
    else:
        b = idx // HIDDEN
        h = idx - b * HIDDEN

    u_base = seq_idx * u_seq_stride + b * u_b_stride + h * u_f_stride
    pre_base = b * pre_b_stride + h
    g_r = _flat_load(pre_ptr + pre_base, mask, EXACT)
    g_z = _flat_load(pre_ptr + pre_base + HIDDEN, mask, EXACT)
    g_n = _flat_load(pre_ptr + pre_base + 2 * HIDDEN, mask, EXACT)
    u_r = _flat_load(u_ptr + u_base, mask, EXACT)
    u_z = _flat_load(u_ptr + u_base + HIDDEN * u_f_stride, mask, EXACT)
    u_n = _flat_load(u_ptr + u_base + 2 * HIDDEN * u_f_stride, mask, EXACT)

    # exp-based sigmoid/tanh: the builtin spellings are folded into LUT-backed
    # ops on this backend.
    r_gate = 1.0 - 1.0 / (1.0 + tl.exp(u_r + g_r))
    z_gate = 1.0 - 1.0 / (1.0 + tl.exp(u_z + g_z))
    exp_n = tl.exp(2.0 * (u_n + r_gate * g_n))
    n_gate = (exp_n - 1.0) / (exp_n + 1.0)

    h_prev = _flat_load(h_prev_ptr + idx, mask, EXACT)
    h_next = (1.0 - z_gate) * n_gate + z_gate * h_prev
    if PACKED:
        # Rows whose sequence has ended must not advance.
        active = b < tl.load(batch_sizes_ptr + seq_idx).to(tl.int32)
        h_next = tl.where(active, h_next, h_prev)

    _flat_store(h_next_ptr + idx, h_next, mask, EXACT)
    if WRITE_OUT:
        # Used for outputs whose per-timestep slab is not contiguous
        # (bidirectional / batch_first).
        out_off = (
            seq_idx * out_seq_stride
            + b * out_b_stride
            + (out_feature_offset + h) * out_f_stride
        )
        _flat_store(out_ptr + out_off, h_next, mask, EXACT)


@libentry()
@triton.jit
def _gru_copy_out_kernel_v(
    h_ptr,
    out_ptr,
    out_seq_off,
    out_f_stride,
    out_feature_offset,
    HIDDEN: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCK: tl.constexpr,
    EXACT: tl.constexpr,
):
    # Copy the hidden state of one timestep into the contiguous output slab.
    # A single flat store is used: computed/scatter stores are several times
    # slower on this backend.  Outputs whose per-timestep slab is not
    # contiguous are written by the gate kernel instead.
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < BATCH * HIDDEN
    v = _flat_load(h_ptr + idx, mask, EXACT)
    _flat_store(
        out_ptr + out_seq_off + out_feature_offset + idx,
        v,
        mask,
        EXACT,
    )


@triton.jit
def _gru_cell_math_gm(ur, gr, uz, gz, un, gn, hp):
    r = 1.0 - 1.0 / (1.0 + tl.exp(ur + gr))
    z = 1.0 - 1.0 / (1.0 + tl.exp(uz + gz))
    e = tl.exp(2.0 * (un + r * gn))
    ng = (e - 1.0) / (e + 1.0)
    return (1.0 - z) * ng + z * hp


@triton.jit
def _gru_proj_gm_kernel_v(
    x_ptr,
    w_ptr,
    b_ptr,
    u_ptr,
    input_size,
    batch_size,
    x_ss,
    x_sb,
    x_sf,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    B_STRIDE: tl.constexpr,
    EXACT_K: tl.constexpr,
):
    """Input projection writing gates in gate-major layout [T, 3, B, H].

    BN divides H, so every program's column tile lies inside a single gate and
    the store is affine (the flat gate-major layout lets the per-step gate
    kernel run pure linear loads/stores).
    """
    pid_b = tl.program_id(0)
    seq_idx = tl.program_id(1)
    pid_n = tl.program_id(2)
    nb: tl.constexpr = H // BN
    gate = pid_n // nb
    offs_b = pid_b * BM + tl.arange(0, BM)
    hloc = (pid_n % nb) * BN + tl.arange(0, BN)
    offs_n = gate * H + hloc
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, tl.cdiv(input_size, BK)):
        ok = kb * BK + tl.arange(0, BK)
        x_off = seq_idx * x_ss + offs_b[:, None] * x_sb + ok[None, :] * x_sf
        w_off = ok[:, None] * (3 * H) + offs_n[None, :]
        if EXACT_K:
            x = tl.load(x_ptr + x_off)
            w = tl.load(w_ptr + w_off)
        else:
            km = ok < input_size
            x = tl.load(x_ptr + x_off, mask=km[None, :], other=0.0)
            w = tl.load(w_ptr + w_off, mask=km[:, None], other=0.0)
        acc += tl.dot(x, w, out_dtype=tl.float32, allow_tf32=False)
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n * B_STRIDE)[None, :]
    bh = batch_size * H
    u_off = seq_idx * (3 * bh) + gate * bh + offs_b[:, None] * H + hloc[None, :]
    tl.store(u_ptr + u_off, acc)


@triton.jit(do_not_specialize=["read_seq"])
def _gru_hidden_gm_kernel_v(
    out_ptr,
    w_ptr,
    b_ptr,
    pre_ptr,
    read_seq,
    O_SEQ: tl.constexpr,
    O_BS: tl.constexpr,
    O_FEAT: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    B_STRIDE: tl.constexpr,
):
    """Hidden GEMM: pre[gate, b, h] = hp @ W_hh^T + b_hh (gate-major)."""
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    nb: tl.constexpr = H // BN
    gate = pid_n // nb
    offs_b = pid_b * BM + tl.arange(0, BM)
    hloc = (pid_n % nb) * BN + tl.arange(0, BN)
    offs_n = gate * H + hloc
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    hbase = out_ptr + read_seq * O_SEQ + O_FEAT
    for kb in range(0, H // BK):
        ok = kb * BK + tl.arange(0, BK)
        h = tl.load(hbase + offs_b[:, None] * O_BS + ok[None, :])
        w = tl.load(w_ptr + ok[:, None] * (3 * H) + offs_n[None, :])
        acc += tl.dot(h, w, out_dtype=tl.float32, allow_tf32=False)
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n * B_STRIDE)[None, :]
    pre_off = gate * (B * H) + offs_b[:, None] * H + hloc[None, :]
    tl.store(pre_ptr + pre_off, acc)


@triton.jit(do_not_specialize=["read_seq", "seq_idx"])
def _gru_gates_gm_kernel_v(
    u_ptr,
    pre_ptr,
    out_ptr,
    read_seq,
    seq_idx,
    BH: tl.constexpr,
    O_SEQ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gate activations + hidden update for contiguous output slabs.

    Layouts are gate-major flat: pre is [3, B, H], u is [T, 3, B, H].  The
    previous hidden state is read from out[read_seq] and the new state is
    written in place to out[seq_idx], so only one store is issued per step.
    """
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    gr = tl.load(pre_ptr + idx)
    gz = tl.load(pre_ptr + idx + BH)
    gn = tl.load(pre_ptr + idx + 2 * BH)
    ub = u_ptr + seq_idx * (3 * BH) + idx
    ur = tl.load(ub)
    uz = tl.load(ub + BH)
    un = tl.load(ub + 2 * BH)
    hp = tl.load(out_ptr + read_seq * O_SEQ + idx)
    hn = _gru_cell_math_gm(ur, gr, uz, gz, un, gn, hp)
    tl.store(out_ptr + seq_idx * O_SEQ + idx, hn)


@triton.jit(do_not_specialize=["read_seq", "seq_idx"])
def _gru_gates_row_gm_kernel_v(
    u_ptr,
    pre_ptr,
    out_ptr,
    read_seq,
    seq_idx,
    H: tl.constexpr,
    BH: tl.constexpr,
    O_SEQ: tl.constexpr,
    O_BS: tl.constexpr,
    O_FEAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Row-block variant for outputs whose per-timestep slab is strided.

    Each program owns one batch row and a contiguous hidden block, so all
    addresses are an affine offset from scalar bases (a computed elementwise
    address lowers to slow scalar accesses on this backend).
    """
    b = tl.program_id(0)
    hb = tl.program_id(1)
    offs = hb * BLOCK + tl.arange(0, BLOCK)
    row = b * H + offs
    gr = tl.load(pre_ptr + row)
    gz = tl.load(pre_ptr + BH + row)
    gn = tl.load(pre_ptr + 2 * BH + row)
    ub = u_ptr + seq_idx * (3 * BH) + row
    ur = tl.load(ub)
    uz = tl.load(ub + BH)
    un = tl.load(ub + 2 * BH)
    o_row = O_FEAT + b * O_BS + offs
    hp = tl.load(out_ptr + read_seq * O_SEQ + o_row)
    hn = _gru_cell_math_gm(ur, gr, uz, gz, un, gn, hp)
    tl.store(out_ptr + seq_idx * O_SEQ + o_row, hn)


@triton.jit(do_not_specialize=["src_base", "dst_base"])
def _gru_copy_state_gm_kernel_v(
    src_ptr,
    dst_ptr,
    src_base,
    dst_base,
    B: tl.constexpr,
    H: tl.constexpr,
    LOG2H: tl.constexpr,
    SRC_BS: tl.constexpr,
    SRC_FS: tl.constexpr,
    DST_BS: tl.constexpr,
    DST_FS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < B * H
    b = idx >> LOG2H
    h = idx - (b << LOG2H)
    v = tl.load(src_ptr + src_base + b * SRC_BS + h * SRC_FS, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_base + b * DST_BS + h * DST_FS, v, mask=mask)


_GM_LAUNCH_CACHE: dict = {}
_NOOP_LAUNCH_HOOK = lambda *args, **kwargs: None


def _gm_prepare_launch(kernel, grid, runtime_args, consts, num_warps, varying=()):
    arg_key = []
    for i, a in enumerate(runtime_args):
        if i in varying:
            arg_key.append(None)
        elif hasattr(a, "data_ptr"):
            arg_key.append(("t", a.dtype, a.data_ptr() & 15))
        else:
            arg_key.append(("s", a))
    key = (
        id(kernel),
        tuple(grid),
        tuple(sorted(consts.items())),
        num_warps,
        tuple(arg_key),
    )
    entry = _GM_LAUNCH_CACHE.get(key)
    if entry is None:
        if len(_GM_LAUNCH_CACHE) > 1024:
            _GM_LAUNCH_CACHE.clear()
        ck = kernel.run(
            *runtime_args,
            **consts,
            grid=grid,
            warmup=True,
            num_warps=num_warps,
            num_stages=1,
        )
        ck._init_handles()
        g = (
            grid[0],
            grid[1] if len(grid) > 1 else 1,
            grid[2] if len(grid) > 2 else 1,
        )
        entry = (ck.run, ck.function, ck.packed_metadata, g)
        _GM_LAUNCH_CACHE[key] = entry
    return entry


def _gm_launch(entry, stream, *args):
    run, fn, meta, g = entry
    run(
        g[0],
        g[1],
        g[2],
        stream,
        fn,
        meta,
        None,
        _NOOP_LAUNCH_HOOK,
        _NOOP_LAUNCH_HOOK,
        *args,
    )


def _pick_gemm_gm_tiles(batch_size: int, hidden_size: int):
    best = None
    best_key = None
    for bm in (64, 32, 16, 8, 4, 2, 1):
        if batch_size % bm:
            continue
        for bn in (256, 128, 64, 32, 16):
            if hidden_size % bn or bn > hidden_size:
                continue
            if bm * bn > _STEP_ACC_CAP:
                continue
            for bk in (64, 32, 16):
                if hidden_size % bk or bk > hidden_size:
                    continue
                grid = (batch_size // bm) * (3 * hidden_size // bn)
                key = (triton.cdiv(grid, 12), -min(grid, 12), grid, -bm, -bn, -bk)
                if best_key is None or key < best_key:
                    best_key = key
                    best = (bm, bn, bk)
    if best is None:
        return None
    bm, bn, bk = best
    if (
        bm <= 8
        and hidden_size >= 512
        and hidden_size % 128 == 0
        and bm * bn <= _STEP_ACC_CAP
    ):
        bk = 128
    return bm, bn, bk, 4


def _pick_proj_gm_tiles(batch_size: int, hidden_size: int, input_size: int):
    bn = None
    for cand in (256, 128, 64, 32, 16):
        if hidden_size % cand == 0:
            bn = cand
            break
    if bn is None:
        return None
    bm = 1
    for cand in (64, 32, 16, 8, 4, 2, 1):
        if batch_size % cand == 0:
            bm = cand
            break
    bk = None
    exact_k = False
    for cand in (64, 32, 16):
        if input_size % cand == 0:
            bk = cand
            exact_k = True
            break
    if bk is None:
        if input_size >= 64:
            bk = 64
        else:
            bk = max(16, _next_pow2(input_size))
    return bm, bn, bk, 4, exact_k


@libentry()
@triton.jit
def _unpack_padded_kernel_v(
    data_ptr,
    x_ptr,
    offsets_ptr,
    batch_sizes_ptr,
    input_size,
    batch_size,
    data_stride_0,
    x_stride_s,
    x_stride_b,
    x_stride_f,
    BLOCK_F: tl.constexpr,
):
    # Scatter packed data into the padded buffer.  The row-active test is a
    # uniform branch rather than part of the load mask: inactive programs
    # address past the end of the packed tensor, and folding that predicate
    # into the mask does not reliably suppress the access on this backend.
    # Padding rows keep the zeros the caller allocated.
    pid = tl.program_id(0)
    t = pid // batch_size
    b = pid - t * batch_size
    bs_t = tl.load(batch_sizes_ptr + t).to(tl.int32)
    if b < bs_t:
        row = tl.load(offsets_ptr + t).to(tl.int32) + b
        for f_block in range(0, tl.cdiv(input_size, BLOCK_F)):
            offs_f = f_block * BLOCK_F + tl.arange(0, BLOCK_F)
            f_mask = offs_f < input_size
            vals = tl.load(
                data_ptr + row * data_stride_0 + offs_f, mask=f_mask, other=0.0
            )
            tl.store(
                x_ptr + t * x_stride_s + b * x_stride_b + offs_f * x_stride_f,
                vals,
                mask=f_mask,
            )


@libentry()
@triton.jit
def _pack_output_kernel_v(
    out_padded_ptr,
    out_packed_ptr,
    offsets_ptr,
    batch_sizes_ptr,
    hidden_size,
    batch_size,
    out_stride_s,
    out_stride_b,
    out_stride_f,
    packed_stride_0,
    BLOCK_F: tl.constexpr,
):
    # Same uniform-branch treatment as the unpack kernel.  Here it is a
    # correctness requirement, not just a safety one: an inactive program's
    # row index runs into the rows of later timesteps, so a store that is only
    # masked would overwrite valid output with padding.
    pid = tl.program_id(0)
    t = pid // batch_size
    b = pid - t * batch_size
    bs_t = tl.load(batch_sizes_ptr + t).to(tl.int32)
    if b < bs_t:
        row = tl.load(offsets_ptr + t).to(tl.int32) + b
        for f_block in range(0, tl.cdiv(hidden_size, BLOCK_F)):
            offs_f = f_block * BLOCK_F + tl.arange(0, BLOCK_F)
            f_mask = offs_f < hidden_size
            vals = tl.load(
                out_padded_ptr
                + t * out_stride_s
                + b * out_stride_b
                + offs_f * out_stride_f,
                mask=f_mask,
                other=0.0,
            )
            tl.store(out_packed_ptr + row * packed_stride_0 + offs_f, vals, mask=f_mask)


def _next_pow2(value: int) -> int:
    return 1 << (max(int(value), 1) - 1).bit_length()


def _pick_step_tiles(batch_size: int, hidden_size: int):
    """Pick (BLOCK_B, BLOCK_N, BLOCK_K, num_warps, exact) for the hidden GEMM.

    Prefer tiles that divide every dimension (the unmasked lowering is much
    faster on this backend), then minimise the program waves; the per-program
    scheduling cost dominates for small tiles.
    """
    hidden3 = 3 * hidden_size
    best = None
    best_key = None
    for bb in (128, 64, 32, 16, 8, 4, 2, 1):
        if batch_size % bb:
            continue
        for bn in (256, 128, 64, 32):
            if hidden3 % bn:
                continue
            for bk in (64, 32, 16, 8):
                if hidden_size % bk:
                    continue
                if bb * bn > _STEP_ACC_CAP:
                    continue
                grid = (batch_size // bb) * (hidden3 // bn)
                if grid > _STEP_GRID_CAP:
                    continue
                key = (triton.cdiv(grid, 8), grid, -(bb * bn), -bk)
                if best_key is None or key < best_key:
                    best_key = key
                    best = (bb, bn, bk)
    if best is not None:
        bb, bn, bk = best
        num_warps = 8 if bb * bn >= 8192 else 4
        return bb, bn, bk, num_warps, True

    # Masked fallback for shapes that do not divide the tile edges.
    block_k = min(64, _next_pow2(hidden_size))
    bb = max(16, min(64, _next_pow2(batch_size)))
    return bb, 64, block_k, 4, False


def _pick_proj_tiles(batch_size: int, hidden_size: int, input_size: int):
    hidden3 = 3 * hidden_size
    bb = max(8, min(64, _next_pow2(batch_size)))
    if batch_size % bb:
        for cand in (32, 16, 8, 4, 2, 1):
            if batch_size % cand == 0:
                bb = cand
                break
        else:
            return 16, 64, 16, 4, False
    bn = 256 if (hidden3 % 256 == 0 and bb * 256 <= _STEP_ACC_CAP) else 128
    if hidden3 % bn:
        for cand in (128, 64, 32, 16):
            if hidden3 % cand == 0:
                bn = cand
                break
        else:
            return bb, 64, 16, 4, False
    for bk in (64, 32, 16, 8):
        if input_size % bk == 0:
            break
    else:
        return bb, bn, 16, 4, False
    num_warps = 8 if bb * bn >= 8192 else 4
    return bb, bn, bk, num_warps, True


def _pick_flat_block(numel: int) -> int:
    for blk in (4096, 2048, 1024, 512):
        if numel % blk == 0:
            return blk
    return 4096


def _run_direction_gm_v(
    layer_input,
    hx,
    layer_output,
    final_h,
    w_ih_t,
    w_hh_t,
    b_ih,
    b_hh,
    b_ih_stride,
    b_hh_stride,
    state_idx,
    out_feature_offset,
    input_size,
    hidden_size,
    batch_size,
    seq_len,
    has_biases,
    reverse,
):
    proj = _pick_proj_gm_tiles(batch_size, hidden_size, input_size)
    gemm = _pick_gemm_gm_tiles(batch_size, hidden_size)
    if proj is None or gemm is None:
        return False
    o_s0 = layer_output.stride(0)
    o_s1 = layer_output.stride(1)
    o_s2 = layer_output.stride(2)
    if o_s2 != 1:
        return False
    pb, pn, pk, _, pexact_k = proj
    bm, bn, bk, _ = gemm
    log2h = hidden_size.bit_length() - 1
    bh = batch_size * hidden_size
    hidden3 = 3 * hidden_size

    input_gates = _empty(
        (seq_len, 3, batch_size, hidden_size),
        torch.float32,
        layer_input.device,
    )
    pre = _empty((3, batch_size, hidden_size), torch.float32, layer_input.device)

    block = 0
    for cand in (2048, 1024, 512, 256, 128, 64, 32, 16):
        if bh % cand == 0:
            block = cand
            break
    if block == 0:
        return False
    gate_nw = 8 if block >= 2048 else 4
    strided = not (o_s1 == hidden_size and out_feature_offset == 0)

    first_t = seq_len - 1 if reverse else 0
    last_t = 0 if reverse else seq_len - 1

    with torch_device_fn.device(layer_input.device):
        proj_grid = (batch_size // pb, seq_len, hidden3 // pn)
        proj_consts = dict(
            H=hidden_size,
            BM=pb,
            BN=pn,
            BK=pk,
            HAS_BIAS=has_biases,
            B_STRIDE=b_ih_stride,
            EXACT_K=pexact_k,
        )
        proj_args = (
            layer_input,
            w_ih_t,
            b_ih,
            input_gates,
            input_size,
            batch_size,
            layer_input.stride(0),
            layer_input.stride(1),
            layer_input.stride(2),
        )
        proj_entry = _gm_prepare_launch(
            _gru_proj_gm_kernel_v, proj_grid, proj_args, proj_consts, 4
        )

        gemm_grid = (batch_size // bm, hidden3 // bn)
        gemm_consts = dict(
            O_SEQ=o_s0,
            O_BS=o_s1,
            O_FEAT=out_feature_offset,
            H=hidden_size,
            B=batch_size,
            BM=bm,
            BN=bn,
            BK=bk,
            HAS_BIAS=has_biases,
            B_STRIDE=b_hh_stride,
        )
        gemm_args = (layer_output, w_hh_t, b_hh, pre, 0)
        gemm_entry = _gm_prepare_launch(
            _gru_hidden_gm_kernel_v,
            gemm_grid,
            gemm_args,
            gemm_consts,
            4,
            varying=(4,),
        )

        if strided:
            row_block = 1024 if hidden_size >= 1024 else hidden_size
            hblocks = hidden_size // row_block
            gate_grid = (batch_size, hblocks)
            gate_consts = dict(
                H=hidden_size,
                BH=bh,
                O_SEQ=o_s0,
                O_BS=o_s1,
                O_FEAT=out_feature_offset,
                BLOCK=row_block,
            )
            gate_args = (input_gates, pre, layer_output, 0, 0)
            gate_entry = _gm_prepare_launch(
                _gru_gates_row_gm_kernel_v,
                gate_grid,
                gate_args,
                gate_consts,
                4,
                varying=(3, 4),
            )
        else:
            gate_grid = (bh // block,)
            gate_consts = dict(
                BH=bh,
                O_SEQ=o_s0,
                BLOCK=block,
            )
            gate_args = (input_gates, pre, layer_output, 0, 0)
            gate_entry = _gm_prepare_launch(
                _gru_gates_gm_kernel_v,
                gate_grid,
                gate_args,
                gate_consts,
                gate_nw,
                varying=(3, 4),
            )

        copy_block = 1024
        copy_grid = (triton.cdiv(bh, copy_block),)
        copy_init_consts = dict(
            B=batch_size,
            H=hidden_size,
            LOG2H=log2h,
            SRC_BS=hx.stride(1),
            SRC_FS=hx.stride(2),
            DST_BS=o_s1,
            DST_FS=1,
            BLOCK=copy_block,
        )
        copy_init_args = (
            hx,
            layer_output,
            state_idx * hx.stride(0),
            first_t * o_s0 + out_feature_offset,
        )
        copy_init_entry = _gm_prepare_launch(
            _gru_copy_state_gm_kernel_v,
            copy_grid,
            copy_init_args,
            copy_init_consts,
            4,
            varying=(2, 3),
        )
        copy_final_consts = dict(
            B=batch_size,
            H=hidden_size,
            LOG2H=log2h,
            SRC_BS=o_s1,
            SRC_FS=1,
            DST_BS=final_h.stride(1),
            DST_FS=final_h.stride(2),
            BLOCK=copy_block,
        )
        copy_final_args = (
            layer_output,
            final_h,
            last_t * o_s0 + out_feature_offset,
            state_idx * final_h.stride(0),
        )
        copy_final_entry = _gm_prepare_launch(
            _gru_copy_state_gm_kernel_v,
            copy_grid,
            copy_final_args,
            copy_final_consts,
            4,
            varying=(2, 3),
        )

        stream = torch_device_fn.current_stream().cuda_stream
        _gm_launch(proj_entry, stream, *proj_args)
        _gm_launch(copy_init_entry, stream, *copy_init_args)
        for step in range(seq_len):
            t = seq_len - 1 - step if reverse else step
            if t == first_t:
                read_seq = first_t
            else:
                read_seq = t + 1 if reverse else t - 1
            _gm_launch(gemm_entry, stream, layer_output, w_hh_t, b_hh, pre, read_seq)
            _gm_launch(
                gate_entry,
                stream,
                input_gates,
                pre,
                layer_output,
                read_seq,
                t,
            )
        _gm_launch(copy_final_entry, stream, *copy_final_args)
    return True


def _run_direction_v(
    layer_input,
    hx,
    layer_output,
    final_h,
    params,
    state_idx: int,
    param_idx: int,
    out_feature_offset: int,
    input_size: int,
    hidden_size: int,
    batch_size: int,
    seq_len: int,
    has_biases: bool,
    reverse: bool,
    batch_sizes=None,
):
    w_ih, w_hh, b_ih, b_hh = _param_group(params, param_idx, has_biases)
    _validate_weight(w_ih, 3 * hidden_size, input_size)
    _validate_weight(w_hh, 3 * hidden_size, hidden_size)
    if w_ih.dim() == 1:
        w_ih = w_ih.view(3 * hidden_size, input_size)
    if w_hh.dim() == 1:
        w_hh = w_hh.view(3 * hidden_size, hidden_size)
    b_ih_stride = _bias_stride(b_ih, 3 * hidden_size) if has_biases else 1
    b_hh_stride = _bias_stride(b_hh, 3 * hidden_size) if has_biases else 1

    if batch_size == 0:
        return

    if (
        layer_input.dtype == torch.float32
        and batch_sizes is None
        and hidden_size >= 64
        and (hidden_size & (hidden_size - 1)) == 0
        and layer_output.stride(2) == 1
    ):
        w_ih_t = _transpose_weight(w_ih, 3 * hidden_size, input_size)
        w_hh_t = _transpose_weight(w_hh, 3 * hidden_size, hidden_size)
        if w_ih_t.is_contiguous() and w_hh_t.is_contiguous():
            if _run_direction_gm_v(
                layer_input,
                hx,
                layer_output,
                final_h,
                w_ih_t,
                w_hh_t,
                b_ih,
                b_hh,
                b_ih_stride,
                b_hh_stride,
                state_idx,
                out_feature_offset,
                input_size,
                hidden_size,
                batch_size,
                seq_len,
                has_biases,
                reverse,
            ):
                return

    if layer_input.dtype == torch.float64:
        compute_dtype = tl.float64
        gate_dtype = torch.float64
    else:
        compute_dtype = tl.float32
        gate_dtype = torch.float32

    input_gates = _empty(
        (seq_len, batch_size, 3 * hidden_size), gate_dtype, layer_input.device
    )

    w_ih_t = _transpose_weight(w_ih, 3 * hidden_size, input_size)
    w_hh_t = _transpose_weight(w_hh, 3 * hidden_size, hidden_size)
    w_ih_stride_r, w_ih_stride_c = w_ih_t.stride(0), w_ih_t.stride(1)
    w_hh_stride_r, w_hh_stride_c = w_hh_t.stride(0), w_hh_t.stride(1)

    block_b, block_n, block_k, gemm_warps, gemm_exact = _pick_step_tiles(
        batch_size, hidden_size
    )
    flat_numel = batch_size * hidden_size
    flat_block = _pick_flat_block(flat_numel)
    flat_exact = flat_numel % flat_block == 0
    log2h = hidden_size.bit_length() - 1 if hidden_size & (hidden_size - 1) == 0 else -1
    pre = _empty((batch_size, 3 * hidden_size), gate_dtype, layer_input.device)
    pb, pn, pk, pw, pexact = _pick_proj_tiles(batch_size, hidden_size, input_size)
    u_s0, u_s1, u_s2 = (
        input_gates.stride(0),
        input_gates.stride(1),
        input_gates.stride(2),
    )
    p_s0, p_s1 = pre.stride(0), pre.stride(1)
    o_s0, o_s1, o_s2 = (
        layer_output.stride(0),
        layer_output.stride(1),
        layer_output.stride(2),
    )
    # The output slab for one timestep is contiguous only when the batch stride
    # equals the hidden size; otherwise copy it row by row.
    # A timestep slab is contiguous only when the batch stride equals the
    # hidden size; otherwise the gate kernel writes the output itself.
    copy_rowwise = not (o_s1 == hidden_size and o_s2 == 1)
    copy_block = flat_block
    copy_exact = flat_exact
    copy_grid = (triton.cdiv(flat_numel, flat_block),)

    with torch_device_fn.device(layer_input.device):
        _gru_proj_kernel_v[
            (
                triton.cdiv(batch_size, pb),
                seq_len,
                triton.cdiv(3 * hidden_size, pn),
            )
        ](
            layer_input,
            w_ih_t,
            b_ih,
            input_gates,
            input_size,
            hidden_size,
            batch_size,
            layer_input.stride(0),
            layer_input.stride(1),
            layer_input.stride(2),
            w_ih_stride_r,
            w_ih_stride_c,
            b_ih_stride,
            u_s0,
            u_s1,
            u_s2,
            HAS_BIAS=has_biases,
            EXACT=pexact,
            BLOCK_B=pb,
            BLOCK_N=pn,
            BLOCK_K=pk,
            COMPUTE_DTYPE=compute_dtype,
            num_warps=pw,
        )

        gemm_grid = (
            triton.cdiv(batch_size, block_b),
            triton.cdiv(3 * hidden_size, block_n),
        )
        gate_grid = (triton.cdiv(flat_numel, flat_block),)
        h_work = _empty((batch_size, hidden_size), hx.dtype, hx.device)
        _copy_hx_slice(hx, h_work, state_idx, batch_size, hidden_size)
        h_next = _empty((batch_size, hidden_size), hx.dtype, hx.device)
        for step in range(seq_len):
            seq_idx = seq_len - 1 - step if reverse else step
            _gru_hidden_gemm_kernel_v[gemm_grid](
                h_work,
                w_hh_t,
                b_hh,
                pre,
                hidden_size,
                batch_size,
                w_hh_stride_r,
                w_hh_stride_c,
                b_hh_stride,
                p_s0,
                p_s1,
                HAS_BIAS=has_biases,
                EXACT=gemm_exact,
                BLOCK_B=block_b,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                COMPUTE_DTYPE=compute_dtype,
                num_warps=gemm_warps,
                num_stages=1,
            )
            _gru_gates_kernel_v[gate_grid](
                input_gates,
                pre,
                h_work,
                h_next,
                batch_sizes if batch_sizes is not None else pre,
                seq_idx,
                u_s0,
                u_s1,
                u_s2,
                p_s0,
                layer_output,
                o_s0,
                o_s1,
                o_s2,
                out_feature_offset,
                HIDDEN=hidden_size,
                BATCH=batch_size,
                LOG2H=log2h,
                BLOCK=flat_block,
                EXACT=flat_exact,
                PACKED=batch_sizes is not None,
                WRITE_OUT=copy_rowwise,
                num_warps=4,
            )
            if not copy_rowwise:
                # Contiguous per-timestep slab: a single flat copy is fastest.
                _gru_copy_out_kernel_v[copy_grid](
                    h_next,
                    layer_output,
                    seq_idx * o_s0,
                    o_s2,
                    out_feature_offset,
                    HIDDEN=hidden_size,
                    BATCH=batch_size,
                    BLOCK=copy_block,
                    EXACT=copy_exact,
                    num_warps=4,
                )
            h_work, h_next = h_next, h_work
        final_h_state = h_work

    _store_hx_slice(final_h_state, final_h, state_idx, batch_size, hidden_size)


def _gru_forward_impl_v(
    input_view,
    hx,
    params,
    output,
    final_h,
    num_layers,
    num_directions,
    hidden_size,
    input_size,
    batch_size,
    seq_len,
    has_biases,
    train,
    dropout,
    batch_sizes=None,
):
    layer_input = input_view
    for layer in range(num_layers):
        layer_input_size = input_size if layer == 0 else hidden_size * num_directions
        if layer == num_layers - 1:
            layer_output = output
        else:
            layer_output = _empty(
                (seq_len, batch_size, hidden_size * num_directions),
                input_view.dtype,
                input_view.device,
            )
        for direction in range(num_directions):
            state_idx = layer * num_directions + direction
            reverse = direction == 1
            _run_direction_v(
                layer_input,
                hx,
                layer_output,
                final_h,
                params,
                state_idx,
                state_idx,
                direction * hidden_size,
                layer_input_size,
                hidden_size,
                batch_size,
                seq_len,
                has_biases,
                reverse,
                batch_sizes,
            )

        layer_input = layer_output
        if train and dropout != 0.0 and layer + 1 < num_layers:
            layer_input, _ = _dropout(layer_input, dropout, True)

    return layer_input


def gru(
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
    logger.debug("GEMS_KUNLUNXIN GRU (kunlunxin vendor)")
    _validate_args(input, hx, params, has_biases, num_layers, dropout, bidirectional)

    if batch_first:
        batch_size, seq_len, input_size = input.shape
        input_view = input.transpose(0, 1)
    else:
        seq_len, batch_size, input_size = input.shape
        input_view = input
    if seq_len == 0:
        raise RuntimeError("Expected sequence length to be larger than 0 in RNN")

    hidden_size = hx.shape[2]
    num_directions = 2 if bidirectional else 1

    final_h = _empty(
        (num_layers * num_directions, batch_size, hidden_size),
        input.dtype,
        input.device,
    )
    output_tf = _empty(
        (seq_len, batch_size, hidden_size * num_directions),
        input.dtype,
        input.device,
    )
    _gru_forward_impl_v(
        input_view,
        hx,
        params,
        output_tf,
        final_h,
        num_layers,
        num_directions,
        hidden_size,
        input_size,
        batch_size,
        seq_len,
        has_biases,
        train,
        dropout,
    )

    output = output_tf.transpose(0, 1) if batch_first else output_tf
    return output, final_h


def gru_data(
    data,
    batch_sizes,
    hx,
    params,
    has_biases=True,
    num_layers=1,
    dropout=0.0,
    train=False,
    bidirectional=False,
):
    logger.debug("GEMS GRU_DATA (kunlunxin vendor)")
    if data.dim() != 2:
        raise RuntimeError("gru.data: packed data must have 2 dimensions")
    if batch_sizes.dim() != 1:
        raise RuntimeError("gru.data: batch_sizes must be 1-dimensional")
    if num_layers <= 0:
        raise RuntimeError("gru.data: num_layers must be greater than zero")
    if not 0.0 <= dropout <= 1.0:
        raise RuntimeError("gru.data: dropout probability must be between 0 and 1")
    if data.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise NotImplementedError(
            "FlagGems gru.data supports float16, bfloat16, float32, and float64"
        )
    num_directions = 2 if bidirectional else 1
    num_states = num_layers * num_directions
    if hx.dim() != 3:
        raise RuntimeError("gru.data: hidden state must have 3 dimensions")
    if hx.shape[0] != num_states:
        raise RuntimeError(
            f"gru.data: expected {num_states} hidden state rows, got {hx.shape[0]}"
        )
    expected_params = num_states * (4 if has_biases else 2)
    if len(params) != expected_params:
        raise RuntimeError(
            f"gru.data: expected {expected_params} parameter tensors, got {len(params)}"
        )
    if hx.device != data.device:
        raise RuntimeError("gru.data: data and hidden state must share a device")
    if hx.dtype != data.dtype:
        raise RuntimeError("gru.data: data and hidden state must share a dtype")

    num_steps = batch_sizes.numel()
    input_size = data.shape[1]
    batch = hx.shape[1]
    hidden_size = hx.shape[2]

    batch_sizes = batch_sizes.to(data.device)

    offsets = _empty((num_steps,), torch.int32, data.device)
    bs32 = _empty((num_steps,), torch.int32, data.device)
    with torch_device_fn.device(data.device):
        _batch_offsets_kernel[(1,)](
            batch_sizes,
            offsets,
            bs32,
            num_steps,
            BLOCK=_ceil_power_of_2(num_steps),
        )

    x_padded = torch.zeros(
        (num_steps, batch, input_size), dtype=data.dtype, device=data.device
    )
    with torch_device_fn.device(data.device):
        _unpack_padded_kernel_v[(num_steps * batch,)](
            data,
            x_padded,
            offsets,
            bs32,
            input_size,
            batch,
            data.stride(0),
            x_padded.stride(0),
            x_padded.stride(1),
            x_padded.stride(2),
            BLOCK_F=_PACK_BLOCK,
        )

    hidden_total = hidden_size * num_directions
    final_h = _empty((num_states, batch, hidden_size), data.dtype, data.device)
    out_padded = _empty((num_steps, batch, hidden_total), data.dtype, data.device)
    _gru_forward_impl_v(
        x_padded,
        hx,
        params,
        out_padded,
        final_h,
        num_layers,
        num_directions,
        hidden_size,
        input_size,
        batch,
        num_steps,
        has_biases,
        train,
        dropout,
        batch_sizes=bs32,
    )

    out_packed = _empty((data.shape[0], hidden_total), data.dtype, data.device)
    with torch_device_fn.device(data.device):
        _pack_output_kernel_v[(num_steps * batch,)](
            out_padded,
            out_packed,
            offsets,
            bs32,
            hidden_total,
            batch,
            out_padded.stride(0),
            out_padded.stride(1),
            out_padded.stride(2),
            out_packed.stride(0),
            BLOCK_F=_PACK_BLOCK,
        )

    return out_packed, final_h
