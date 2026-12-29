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

"""Kunlunxin override of `aten::_scaled_dot_product_attention_math`.

Why the generic kernel cannot be used here
------------------------------------------
* It feeds masked 2-D loads straight into `tl.dot`, which fails to lower in
  the compiler's dot-lowering pass.
* It uses a float select on the softmax denominator
  (`tl.where(l == 0.0, 1.0, l)`), which the sibling `_for_mps` generic kernel
  also trips: the select cannot be inverted during lowering.
* Even after removing those, it miscompiles a `tl.dot` whose operand is a
  *register-derived* tile: the PV product `dot(exp2(dot(q, k^T)), v)` came back
  with order-1 relative error for fp16/bf16/fp32 in a standalone probe, while
  the QK dot itself was exact.  Only load-rooted dot operands are reliable.
* A row reduction of a `tl.dot` result is miscompiled as well: `tl.max(qk, 1)`,
  `tl.sum(p, 1)`, and the same reductions over the transposed tile all come
  back 0 or in the wrong lane (measured), so the softmax denominator collapses
  and the row max is lost.  The identical reduction over a *load-rooted* tile
  is exact.  The scores are therefore staged through memory and read back
  before they are reduced.
* A single kernel that keeps both the softmax-statistics loop and the
  weight-materialisation loop was also miscompiled (measured), so the passes
  are split; each kernel below was validated in isolation.
* Fusing the normalisation into the exponential is miscompiled as well: in
  ``p = tl.exp(...) * inv_l`` the compiler folds the two into one expression and
  the masked lanes come back as ``exp(-16) * inv_l`` instead of ``0`` (measured
  for every clamp value from -30 to -1e4).  The same product written as two
  statements is still folded, so the scaling is a separate kernel.
* A 1-D load of a per-row value is miscompiled inside that separate kernel:
  ``tl.load(L + off_z * Q_CTX + offs_m)`` splats a single element of the row
  across the whole tile (measured), so the denominator is recomputed from the
  weights with a load-rooted reduction instead of being read back.
* A kernel that loads and stores the same tile returns the unnormalised values
  (measured), so every pass here is out of place.

General path
------------
1. ``_sdpa_scores_kernel``  — QK scores (masked) → the score matrix.
2. ``_sdpa_stats_kernel``   — score matrix → per-row softmax max (m).
3. ``_sdpa_weights_kernel`` — score matrix + stats → unnormalised weights.
4. ``_sdpa_scale_kernel``   — unnormalised weights → normalised weights, by the
   row denominator it recomputes from the weights themselves.
5. ``_sdpa_pv_kernel``      — ``out = weights @ V`` as a tiled GEMM whose
   operands are both loads.

For complete, unmasked, noncausal rows that fit in one tile, steps 2–4 can
instead run in a single loop-free kernel over the staged fp32 scores.

Every `tl.dot` operand is an unmasked, affine, in-bounds load and every tile is
full: the host pads K/V (and the attention mask) up to a multiple of the key
tile, so no kernel needs a clamped block base.  That clamp — a scalar
`tl.minimum` on the key-loop induction variable — hangs the compiler on this
backend even with no other arithmetic in the loop, so it is avoided rather than
worked around.  The head dims are padded up to a power of two with zeros for the
same reason: a clamped per-lane index on a dot operand is miscompiled, which
returned wrong scores for a non-power-of-two head dim and wrong results with an
out-of-bounds store for a non-power-of-two value dim.  Masks are applied to the
*dot result*, never to an operand.  Both dots are 2-arg with an explicit
accumulator.

The attention mask may be a float bias (added to the scores, as in the ATen
op) or a boolean mask.  A boolean mask keeps PyTorch's convention — True
attends, False is masked out — and is read as int8, because a load from a
`*i1` pointer does not lower here; its bias is built arithmetically, because a
select whose condition comes from that load does not lower either.  The output
carries the value head dim, which may differ from the query head dim.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .pad import pad

logger = logging.getLogger(__name__)

# Only boolean and causal masks use a finite sentinel. An additive bias can
# legitimately be any finite fp32 value, including the lowest one.
_MASK_BIAS = tl.constexpr(-1.0e30)
_FP32_MIN = tl.constexpr(-3.4028234663852886e38)


@triton.jit
def _group_index(off_z, table, SHIFT: tl.constexpr):
    if SHIFT == 0:
        return off_z
    elif SHIFT > 0:
        return off_z >> SHIFT
    else:
        return tl.load(table + off_z)


@libentry()
@triton.jit
def _sdpa_scores_kernel(
    Q,
    K,
    ATTN_MASK,
    Scores,
    sm_scale,
    CAUSAL_DIAG,
    stride_qz: tl.constexpr,
    stride_qm: tl.constexpr,
    stride_qk: tl.constexpr,
    stride_kz: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kk: tl.constexpr,
    stride_mz: tl.constexpr,
    stride_mm: tl.constexpr,
    stride_mn: tl.constexpr,
    stride_sz: tl.constexpr,
    stride_sm: tl.constexpr,
    stride_sn: tl.constexpr,
    Q_CTX: tl.constexpr,
    KV_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EXACT_M: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    HAS_ATTN_MASK: tl.constexpr,
    MASK_IS_BOOL: tl.constexpr,
    K_GROUP,
    K_SHIFT: tl.constexpr,
    M_OFFSET,
):
    """QK^T * sm_scale, masked, written out as the score matrix.

    Nothing here is reduced: the scores are read back by `_sdpa_stats_kernel`
    because a row reduction of a dot result is miscompiled on this backend.
    """
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)

    k_base = K + _group_index(off_z, K_GROUP, K_SHIFT) * stride_kz

    # The only scalar clamp left, and it is on the query axis, outside the key
    # loop: the last query block is shifted back so it reads real rows
    # (overlapping the previous block) instead of out-of-range lanes.
    if EXACT_M:
        m_base = start_m * BLOCK_M
    else:
        m_base = tl.minimum(start_m * BLOCK_M, Q_CTX - BLOCK_M)
    offs_m = m_base + tl.arange(0, BLOCK_M)

    # The host pads the head dim up to a power of two with zeros, so the head
    # axis is addressed with a plain affine index and every load is in bounds.
    # A clamped per-lane index on a dot operand is miscompiled on this backend
    # and returned wrong scores for a non-power-of-two head dim; the padded
    # lanes are zero and contribute nothing to the product.
    rd = tl.arange(0, BLOCK_D)

    query = tl.load(
        Q + off_z * stride_qz + offs_m[:, None] * stride_qm + rd[None, :] * stride_qk
    )

    diag = CAUSAL_DIAG
    s_base = Scores + off_z * stride_sz

    for start_n in range(0, KV_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        key = tl.load(k_base + offs_n[:, None] * stride_kn + rd[None, :] * stride_kk)

        qk = tl.dot(query, tl.trans(key), out_dtype=tl.float32, allow_tf32=False)
        qk = qk * sm_scale

        if HAS_ATTN_MASK:
            m_ptrs = (
                ATTN_MASK
                + tl.load(M_OFFSET + off_z)
                + offs_m[:, None] * stride_mm
                + offs_n[None, :] * stride_mn
            )
            mv = tl.load(m_ptrs)
            if MASK_IS_BOOL:
                # A boolean mask keeps PyTorch's convention: True attends and
                # False is masked out, i.e. it reads as an additive bias of 0
                # and -inf.  The bias is built arithmetically, because a
                # select whose condition comes from this load does not lower on
                # this backend.  The host pads the key axis with False, so the
                # padded columns read as masked.
                qk = qk + (1.0 - mv.to(tl.float32)) * _MASK_BIAS
            else:
                qk = qk + mv.to(tl.float32)

        if IS_CAUSAL:
            qk = tl.where(offs_n[None, :] <= offs_m[:, None] + diag, qk, _MASK_BIAS)

        tl.store(
            s_base + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn,
            qk,
        )


@libentry()
@triton.jit
def _sdpa_full_rows_kernel(Scores, Weights, ROWS: tl.constexpr, N: tl.constexpr):
    # Keep scores in fp32 until after normalisation. Narrowing before the
    # maximum can turn distinct, finite logits into equal values or infinities.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    offsets = rows[:, None] * N + tl.arange(0, N)[None, :]
    scores = tl.load(Scores + offsets)
    row_max = tl.maximum(tl.max(scores, 1), _FP32_MIN)
    gap = scores - row_max[:, None]
    numer = tl.exp(tl.maximum(gap, -104.0))
    numer = tl.where(gap <= -104.0, 0.0, numer)
    denom = tl.sum(numer, 1) + 1.0e-12
    tl.store(Weights + offsets, numer / denom[:, None])


@libentry()
@triton.jit
def _sdpa_stats_kernel(
    Scores,
    M,
    stride_sz: tl.constexpr,
    stride_sm: tl.constexpr,
    stride_sn: tl.constexpr,
    Q_CTX: tl.constexpr,
    KV_CTX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EXACT_M: tl.constexpr,
):
    """Online softmax row max `m`.

    One pass over the (cached) score matrix, because a *1-D* loop-carried
    tensor is rejected by this backend -- `tt.addptr`/`arith.maxnumf` come back
    with "requires the same encoding for all operands" as soon as a reduce
    result is carried into the next iteration.  A 2-D accumulator carries fine,
    so the running max is kept as a ``[BLOCK_M, BLOCK_N]`` tile and reduced
    once, after the loop.

    Only the row max is produced here.  The denominator is recomputed by
    `_sdpa_scale_kernel` from the weights themselves: a 1-D load of a per-row
    value (`tl.load(L + off_z * Q_CTX + offs_m)`) is miscompiled in that kernel
    and splats a single element across the tile, so the value is never read
    back from memory.
    """
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)

    if EXACT_M:
        m_base = start_m * BLOCK_M
    else:
        m_base = tl.minimum(start_m * BLOCK_M, Q_CTX - BLOCK_M)
    offs_m = m_base + tl.arange(0, BLOCK_M)

    s_base = Scores + off_z * stride_sz

    # Preserve every finite row maximum while avoiding -inf - (-inf) for
    # fully masked rows. The weights pass explicitly zeros their -inf lanes.
    m_tile = tl.full([BLOCK_M, BLOCK_N], _FP32_MIN, dtype=tl.float32)
    for start_n in range(0, KV_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        s = tl.load(
            s_base + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn
        ).to(tl.float32)
        m_tile = tl.maximum(m_tile, s)
    m_i = tl.max(m_tile, 1)

    tl.store(M + off_z * Q_CTX + offs_m, m_i)


@libentry()
@triton.jit
def _sdpa_weights_kernel(
    Scores,
    Weights,
    M,
    stride_sz: tl.constexpr,
    stride_sm: tl.constexpr,
    stride_sn: tl.constexpr,
    stride_wz: tl.constexpr,
    stride_wm: tl.constexpr,
    stride_wn: tl.constexpr,
    Q_CTX: tl.constexpr,
    KV_CTX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EXACT_M: tl.constexpr,
    USE_FINITE_SENTINEL: tl.constexpr,
):
    """Materialise the unnormalised weights ``exp(s - m)``.

    The result goes to its own buffer: writing a tile back over the one it was
    just loaded from miscompiles on this backend (measured: the pass returns the
    unnormalised values), and keeping the normalised weights in a separate
    buffer is also what leaves a load-rooted tile for `_sdpa_pv_kernel`, the
    only form of `tl.dot` operand this backend lowers correctly.

    The division by the row denominator is *not* done here: the compiler folds
    ``tl.exp(...) * inv_l`` into a single expression whose masked lanes come back
    as ``exp(-16) * inv_l`` rather than 0, so `_sdpa_scale_kernel` does it.
    """
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)

    if EXACT_M:
        m_base = start_m * BLOCK_M
    else:
        m_base = tl.minimum(start_m * BLOCK_M, Q_CTX - BLOCK_M)
    offs_m = m_base + tl.arange(0, BLOCK_M)

    m_i = tl.load(M + off_z * Q_CTX + offs_m)

    s_base = Scores + off_z * stride_sz
    w_base = Weights + off_z * stride_wz
    for start_n in range(0, KV_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        s = tl.load(
            s_base + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn
        ).to(tl.float32)
        # The device exp can return a small nonzero floor even for huge
        # negative inputs. exp(-104) rounds to zero in fp32. Test the gap,
        # not the bias: equal finite minima must still have unit numerator.
        gap = s - m_i[:, None]
        p = tl.exp(tl.maximum(gap, -104.0))
        p = tl.where(gap <= -104.0, 0.0, p)
        if USE_FINITE_SENTINEL:
            # A fully masked boolean/causal row has zero gaps as well.
            p = tl.where(s <= _MASK_BIAS, 0.0, p)
        tl.store(
            w_base + offs_m[:, None] * stride_wm + offs_n[None, :] * stride_wn,
            p.to(Weights.dtype.element_ty),
        )


@libentry()
@triton.jit
def _sdpa_scale_row_kernel(Unnorm, Weights, N: tl.constexpr):
    # For a contiguous full row we can reuse the loaded numerators instead of
    # rereading them in a second loop. Keep exp in the preceding kernel.
    offsets = tl.program_id(0) * N + tl.arange(0, N)
    w = tl.load(Unnorm + offsets).to(tl.float32)
    denom = tl.sum(w, 0) + 1.0e-12
    tl.store(Weights + offsets, w / denom)


@libentry()
@triton.jit
def _sdpa_scale_kernel(
    Unnorm,
    Weights,
    stride_uz: tl.constexpr,
    stride_um: tl.constexpr,
    stride_un: tl.constexpr,
    stride_wz: tl.constexpr,
    stride_wm: tl.constexpr,
    stride_wn: tl.constexpr,
    Q_CTX: tl.constexpr,
    KV_CTX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EXACT_M: tl.constexpr,
):
    """Normalise the weight tile by its row denominator.

    A separate kernel because the compiler folds ``tl.exp(...) * inv_l`` into
    one expression and miscompiles the masked lanes; with the exponential in a
    different kernel the plain divide is exact.  Out of place for the same
    reason: a kernel that loads and stores the same tile returns the
    unnormalised values.

    The denominator is recomputed from the weights rather than read back from
    the stats kernel: a 1-D load of a per-row value is miscompiled here (it
    splats one element across the whole tile), while a reduction over the
    load-rooted weight tile is exact.
    """
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)

    if EXACT_M:
        m_base = start_m * BLOCK_M
    else:
        m_base = tl.minimum(start_m * BLOCK_M, Q_CTX - BLOCK_M)
    offs_m = m_base + tl.arange(0, BLOCK_M)

    u_base = Unnorm + off_z * stride_uz
    w_base = Weights + off_z * stride_wz

    l_tile = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for start_n in range(0, KV_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        w = tl.load(u_base + offs_m[:, None] * stride_um + offs_n[None, :] * stride_un)
        l_tile = l_tile + w
    # Seeded above zero so the divide below stays finite; the weights of a fully
    # masked row are already 0, so the seed does not change the result.
    l_i = tl.sum(l_tile, 1) + 1.0e-12

    for start_n in range(0, KV_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        w = tl.load(u_base + offs_m[:, None] * stride_um + offs_n[None, :] * stride_un)
        tl.store(
            w_base + offs_m[:, None] * stride_wm + offs_n[None, :] * stride_wn,
            (w / l_i[:, None]).to(Weights.dtype.element_ty),
        )


@libentry()
@triton.jit
def _sdpa_pv_kernel(
    Weights,
    V,
    Out,
    stride_wz: tl.constexpr,
    stride_wm: tl.constexpr,
    stride_wn: tl.constexpr,
    stride_vz: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vk: tl.constexpr,
    stride_oz: tl.constexpr,
    stride_om: tl.constexpr,
    stride_ok: tl.constexpr,
    Q_CTX: tl.constexpr,
    KV_CTX: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EXACT_M: tl.constexpr,
    V_GROUP,
    V_SHIFT: tl.constexpr,
):
    """out[m, :] = sum_n weights[m, n] * v[n, :] — both dot operands are loads."""
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)

    v_base = V + _group_index(off_z, V_GROUP, V_SHIFT) * stride_vz

    if EXACT_M:
        m_base = start_m * BLOCK_M
    else:
        m_base = tl.minimum(start_m * BLOCK_M, Q_CTX - BLOCK_M)
    offs_m = m_base + tl.arange(0, BLOCK_M)

    # The host pads the value head dim up to a power of two with zeros and sizes
    # the output buffer to that padded width, so the axis is addressed with a
    # plain affine index and the store stays in bounds.  A clamped per-lane
    # index is miscompiled here: for a non-power-of-two value dim it returned
    # wrong results and could write out of bounds.
    rdv = tl.arange(0, BLOCK_DV)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    # BLOCK_N divides the padded KV_CTX (chosen on the host), so every tile here
    # is a full, in-bounds affine load -- no clamp and no mask on the operands.
    for start_n in range(0, KV_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        w_tile = tl.load(
            Weights
            + off_z * stride_wz
            + offs_m[:, None] * stride_wm
            + offs_n[None, :] * stride_wn
        )
        v_tile = tl.load(
            v_base + offs_n[:, None] * stride_vn + rdv[None, :] * stride_vk
        )
        acc += tl.dot(w_tile, v_tile, out_dtype=tl.float32, allow_tf32=False)

    tl.store(
        Out
        + off_z * stride_oz
        + offs_m[:, None] * stride_om
        + rdv[None, :] * stride_ok,
        acc.to(Out.dtype.element_ty),
    )


def _pick_block(n, cap):
    """Largest power of two <= n, capped at `cap`."""
    block = 1
    while block * 2 <= n:
        block *= 2
    return min(cap, block)


def _pad_folded(tensor, padded_len, padded_dim):
    """Zero-pad a folded 3-D ``(batch * heads, seq, dim)`` view.

    The sequence axis is padded up to a whole number of key tiles and the head
    axis up to a power of two, so the kernels address both with a plain
    `tl.arange` -- a clamped per-lane index on a dot operand is miscompiled on
    this backend.  The padded key rows read as masked and the padded head
    columns are zero, so neither of them changes the result.
    """
    pad_seq = padded_len - tensor.shape[1]
    pad_dim = padded_dim - tensor.shape[2]
    if pad_seq == 0 and pad_dim == 0:
        return tensor
    # Host-side padding: a pure data move that feeds the device kernels, which
    # then need neither a clamped block base nor a masked operand.
    return pad(
        tensor,
        (0, pad_dim, 0, pad_seq, 0, 0),
        mode="constant",
        value=0,
    )


def _group_mapping(query, bh, group_size):
    # Each group divides the query head count, so dividing the folded slot
    # b * heads + h gives b * kv_heads + h // group_size, even across batches.
    if (group_size & (group_size - 1)) == 0:
        # The table argument is unused for equal heads and power-of-two groups.
        return query, group_size.bit_length() - 1

    # Scalar division does not lower reliably in the dot kernels.
    table = torch.tensor(
        [slot // group_size for slot in range(bh)],
        dtype=torch.int32,
        device=query.device,
    )
    return table, -1


def _sdpa_math_impl(
    query,
    key,
    value,
    attn_mask=None,
    is_causal=False,
    scale=None,
    causal_diag=None,
    *,
    enable_gqa=False,
    allow_attn_mask=True,
):
    """Shared host path for the math and math_for_mps overrides."""
    if attn_mask is not None:
        if is_causal:
            raise RuntimeError(
                "Explicit attn_mask should not be set when is_causal=True"
            )
        if not allow_attn_mask:
            raise NotImplementedError("attn_mask is not supported")

    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        raise RuntimeError("expected 4D (batch, heads, seq_len, head_dim) tensors")
    batch, heads, q_seq_len, head_dim = query.shape
    key_batch, key_heads, kv_seq_len, key_dim = key.shape
    value_batch, value_heads, value_seq_len, value_dim = value.shape
    if key_batch != batch or value_batch != batch:
        raise RuntimeError("query, key and value batch sizes must match")
    if key_dim != head_dim:
        raise RuntimeError("query/key head_dim must match")
    if value_seq_len != kv_seq_len:
        raise RuntimeError("key/value sequence lengths must match")

    # Both folded head indices must stay in bounds, including for math_for_mps
    # which has no GQA opt-in. K and V can broadcast independently.
    if enable_gqa:
        if (
            key_heads == 0
            or value_heads == 0
            or heads % key_heads != 0
            or heads % value_heads != 0
        ):
            raise RuntimeError("query heads must be divisible by key and value heads")
    elif key_heads not in (1, heads) or value_heads not in (1, heads):
        raise RuntimeError("key and value heads must match or broadcast to query heads")

    if batch == 0 or heads == 0 or q_seq_len == 0:
        # Valid empty broadcasts require neither group indices nor a launch.
        return (
            query.new_empty((batch, heads, q_seq_len, value_dim)),
            query.new_empty((batch, heads, q_seq_len, kv_seq_len)),
        )

    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    else:
        scale = float(scale)

    if causal_diag is None:
        causal_diag = 0

    bh = batch * heads

    # The head dims are padded up to a power of two so that the kernels can
    # address them with a plain affine index (see `_pad_folded`).
    BLOCK_D = triton.next_power_of_2(head_dim)
    BLOCK_DV = triton.next_power_of_2(value_dim)

    BLOCK_M = _pick_block(q_seq_len, 64)
    BLOCK_N = _pick_block(kv_seq_len, 64)
    # Pad the key axis up to a whole number of tiles with -inf columns.  The
    # kernels then need no clamped block base (a scalar `tl.minimum` on the key
    # loop hangs this compiler). The weights pass zeros the padded lanes,
    # and the extra columns are sliced off the returned weights.
    padded_kv_len = triton.cdiv(kv_seq_len, BLOCK_N) * BLOCK_N

    q2 = _pad_folded(query.view(bh, q_seq_len, head_dim), q_seq_len, BLOCK_D)
    k2 = _pad_folded(
        key.view(batch * key_heads, kv_seq_len, head_dim), padded_kv_len, BLOCK_D
    )
    v2 = _pad_folded(
        value.view(batch * value_heads, kv_seq_len, value_dim), padded_kv_len, BLOCK_DV
    )

    k_group, k_shift = _group_mapping(query, bh, heads // key_heads)
    if value_heads == key_heads:
        v_group, v_shift = k_group, k_shift
    else:
        v_group, v_shift = _group_mapping(query, bh, heads // value_heads)

    # The output carries the value head dim, which may differ from the query
    # head dim.  The buffer is as wide as the padded value dim because the PV
    # kernel writes a full power-of-two tile of columns; the padded columns are
    # zero and are dropped below.
    out_padded = torch.empty(
        (batch, heads, q_seq_len, BLOCK_DV), dtype=query.dtype, device=query.device
    )
    o2 = out_padded.view(bh, q_seq_len, BLOCK_DV)
    # Padded key columns require a mask even when the caller passed none.
    has_attn_mask = attn_mask is not None or padded_kv_len != kv_seq_len
    # A fixed 4096-element tile avoids narrow mixed-precision stores. Don't
    # shrink the tile for a partial row group: use the staged path instead.
    rows = bh * q_seq_len
    full_rows = (
        not has_attn_mask
        and not is_causal
        and 64 <= kv_seq_len <= 1024
        and (kv_seq_len & (kv_seq_len - 1)) == 0
        and rows % (4096 // kv_seq_len) == 0
        and rows * kv_seq_len <= 2**31
    )
    # Scores must be staged and normalised out of place on this backend.
    shape = (bh, q_seq_len, padded_kv_len)
    scores = torch.empty(shape, dtype=torch.float32, device=query.device)
    if not full_rows:
        unnorm = torch.empty(shape, dtype=query.dtype, device=query.device)
    weights = torch.empty(shape, dtype=query.dtype, device=query.device)
    if not full_rows:
        stats_m = torch.empty((bh, q_seq_len), dtype=torch.float32, device=query.device)

    # A boolean mask follows PyTorch's convention: True attends, False is
    # masked out.  It is read as int8 because a load from a `*i1` pointer does
    # not lower on this backend; the reinterpretation is a pure metadata view.
    mask_is_bool = attn_mask is not None and attn_mask.dtype == torch.bool
    if attn_mask is not None:
        if mask_is_bool:
            am = attn_mask.view(torch.int8).expand(batch, heads, q_seq_len, kv_seq_len)
        else:
            am = attn_mask.expand(batch, heads, q_seq_len, kv_seq_len)
    else:
        am = None
    if padded_kv_len != kv_seq_len:
        if am is None:
            am = torch.zeros(
                (batch, heads, q_seq_len, kv_seq_len),
                dtype=query.dtype,
                device=query.device,
            )
        # The padding columns read as masked: -inf for a float mask, False for
        # a boolean one.  Host-side mask padding, a pure data move.
        am = pad(
            am,
            (0, padded_kv_len - kv_seq_len),
            mode="constant",
            value=0 if mask_is_bool else -float("inf"),
        )
    if has_attn_mask:
        # Batch and head strides may broadcast independently.
        sb, sh = am.stride()[:2]
        m_offset = torch.tensor(
            [b * sb + h * sh for b in range(batch) for h in range(heads)],
            dtype=torch.int32,
            device=query.device,
        )
        m_strides = (0, am.stride(2), am.stride(3))
        mask_buf = am
    else:
        mask_buf = query  # unused; HAS_ATTN_MASK guards every access
        m_offset = query  # unused
        m_strides = (0, 0, 0)

    # The scale pass holds an fp32 tile, its running sum and a cast in one
    # kernel; the full key tile overflows uni_sram, so it walks the key axis in
    # narrower slices.
    scale_block_n = min(BLOCK_N, 16)

    grid = (triton.cdiv(q_seq_len, BLOCK_M), bh)

    # Every pass walks the whole padded key axis, so the padding columns of the
    # score matrix are written (as -inf) and normalised to 0 as well.
    kv_ctx = padded_kv_len
    exact_m = q_seq_len % BLOCK_M == 0

    with torch_device_fn.device(query.device):
        _sdpa_scores_kernel[grid](
            q2,
            k2,
            mask_buf,
            scores,
            scale,
            causal_diag,
            q2.stride(0),
            q2.stride(1),
            q2.stride(2),
            k2.stride(0),
            k2.stride(1),
            k2.stride(2),
            m_strides[0],
            m_strides[1],
            m_strides[2],
            scores.stride(0),
            scores.stride(1),
            scores.stride(2),
            q_seq_len,
            kv_ctx,
            HEAD_DIM=head_dim,
            BLOCK_D=BLOCK_D,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            EXACT_M=exact_m,
            IS_CAUSAL=is_causal,
            HAS_ATTN_MASK=has_attn_mask,
            MASK_IS_BOOL=mask_is_bool,
            K_GROUP=k_group,
            K_SHIFT=k_shift,
            M_OFFSET=m_offset,
        )
        if full_rows:
            tile_rows = 4096 // kv_ctx
            _sdpa_full_rows_kernel[(rows // tile_rows,)](
                scores, weights, ROWS=tile_rows, N=kv_ctx
            )
        else:
            _sdpa_stats_kernel[grid](
                scores,
                stats_m,
                scores.stride(0),
                scores.stride(1),
                scores.stride(2),
                q_seq_len,
                kv_ctx,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                EXACT_M=exact_m,
            )
            _sdpa_weights_kernel[grid](
                scores,
                unnorm,
                stats_m,
                scores.stride(0),
                scores.stride(1),
                scores.stride(2),
                unnorm.stride(0),
                unnorm.stride(1),
                unnorm.stride(2),
                q_seq_len,
                kv_ctx,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                EXACT_M=exact_m,
                USE_FINITE_SENTINEL=mask_is_bool or is_causal,
            )
            # Decode has only one query row per head. Prefill benefits from
            # normalising several query rows together in the tiled kernel.
            if q_seq_len == 1 and 64 <= kv_ctx <= 1024 and (kv_ctx & (kv_ctx - 1)) == 0:
                _sdpa_scale_row_kernel[(bh,)](unnorm, weights, N=kv_ctx)
            else:
                _sdpa_scale_kernel[grid](
                    unnorm,
                    weights,
                    unnorm.stride(0),
                    unnorm.stride(1),
                    unnorm.stride(2),
                    weights.stride(0),
                    weights.stride(1),
                    weights.stride(2),
                    q_seq_len,
                    kv_ctx,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=scale_block_n,
                    EXACT_M=exact_m,
                )
        _sdpa_pv_kernel[grid](
            weights,
            v2,
            o2,
            weights.stride(0),
            weights.stride(1),
            weights.stride(2),
            v2.stride(0),
            v2.stride(1),
            v2.stride(2),
            o2.stride(0),
            o2.stride(1),
            o2.stride(2),
            q_seq_len,
            kv_ctx,
            VALUE_DIM=value_dim,
            BLOCK_DV=BLOCK_DV,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            EXACT_M=exact_m,
            V_GROUP=v_group,
            V_SHIFT=v_shift,
        )

    weights = weights.view(bh, q_seq_len, padded_kv_len)[:, :, :kv_seq_len]
    # The ATen op returns a contiguous tensor, so a value dim that is not a
    # power of two leaves padding columns that are dropped with a copy.
    out = out_padded[..., :value_dim]
    if not out.is_contiguous():
        out = out.contiguous()
    return out, weights.view(batch, heads, q_seq_len, kv_seq_len)


def _scaled_dot_product_attention_math(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    dropout_mask=None,
    *,
    scale=None,
    enable_gqa=False,
):
    """Kunlunxin override: math SDPA returning (output, attention weights)."""
    logger.debug("GEMS_KUNLUNXIN _SCALED_DOT_PRODUCT_ATTENTION_MATH")
    assert dropout_p == 0.0, "dropout_p != 0.0 is not supported"

    return _sdpa_math_impl(
        query,
        key,
        value,
        attn_mask=attn_mask,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


# conf/operators.yaml registers this operator without the leading underscore.
scaled_dot_product_attention_math = _scaled_dot_product_attention_math
