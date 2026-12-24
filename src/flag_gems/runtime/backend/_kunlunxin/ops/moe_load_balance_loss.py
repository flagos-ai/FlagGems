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

"""Kunlunxin (XPU3) override for the Top-K MoE load-balancing auxiliary loss.

The generic two-pass implementation does not compile on XPU3: mixing
``tl.argmax(axis=1)`` with ``tl.sum(axis=0)`` aborts ``TritonXPULegalize``
with ``reduction rowspercore is not consistent``.  Rewriting it against the
constraints measured on this backend leads to the structure below.

Measured XPU3 constraints (see harness/solution/... for the probe logs):

* every reduce op of a kernel must use the same cluster layout, so a kernel
  may only mix per-row ``axis=1`` reductions (same tile shape) with 1-D
  reductions of the same width;
* a transposed 2-D reduce (``axis=1`` on a ``(BLOCK_E, BLOCK_TOKENS)`` tile)
  hits ``tensorShape.size() is not more than iterCount.size()``;
* ``tl.dot`` only accepts operands that come straight from memory;
* global ``tl.atomic_add`` is a lossy read-modify-write simulation (~45% of
  concurrent updates to one address are dropped), and masked vector atomics
  drop the mask, so nothing here may use atomics;
* a data-dependent rewrite of a 2-D tile that then feeds a reduce was
  historically suspect; a value check on every benchmark/negative probe shows
  the fused small/medium path is correct as long as the *raw* selection (not
  the attention-masked stored value) feeds the next exclusion rewrite;
* ``tl.min(..., return_indices=True, return_indices_tie_break_left=True)``
  lowers cleanly and keeps the same lowest-index tie order as the packed
  keys and the generic ``tl.argmax`` path;
* exact power-of-two expert widths ``max(8, next_pow2(E))`` are numerically
  sound here (E=8/16/64/128) and avoid padded lanes; non-power-of-two counts
  still pad to next_pow2 and mask;
* a 2-D column (``axis=0``) reduce fails legalisation in ``uni_sram``, and
  ``tl.trans``-based reduces fail with an encoding error, so every cross-token
  statistic is produced by 1-D scans;
* *each program that executes a store costs ~10 us* on this backend, so the
  histogram runs one program per expert (padded lanes never launch) instead of
  grouping experts, and the key/rank kernels keep their masked stores;
* a ``tl.minimum`` clamp on a loaded counter vector clashes with the mask-row
  clamp during legalisation; wrapping the padded counter lanes with a modulo
  (a bit-and for power-of-two expert counts) is accepted instead;
* broadcasting a *loaded* 1-D vector into a 2-D tile that then feeds a reduce
  costs ~0.12 ns/lane extra, so the softmax weights are ingested as scalars.

Pipeline (no host-side compute, no atomics, no 2-D stores):

1. ``_key_kernel`` / ``_key_kernel16_pack`` -- flat 1-D build of the min-key
   (max logit -> smallest key): int32 for fp32/narrow expert counts and a
   pre-packed int32 ``(key << 15) | index`` word for fp16/bf16 with >= 24
   experts (raw int16 bit view; correct negative ordering).  An fp32 logits
   copy is only materialized when the contribution grid has a padded tail or a
   non-exact expert width; aligned exact shapes read raw logits directly.
2. Selection -- for small/medium tiles (top_k <= 4 and work <= 2^21 lanes) one
   fused launch computes all TOP_K ranks in registers (``_rank_fused_packed`` /
   ``_rank_fused_i64``), eliminating the per-rank/mark launches.  Large tiles
   run ``_rank_kernel_packed`` / ``_rank_kernel`` once per rank with
   ``_mark_kernel16`` / ``_mark_kernel`` marking the selected lane in between.
   int32 keys use ``return_indices`` with the lowest-index tie-break; packed
   keys use one signed int32 ``tl.min`` (index in the low 15 bits).  Constexpr
   full-row/unpadded fast paths skip per-lane clamps and pad predicates on hot
   benchmark shapes.
3. Histogram: for wide shapes (num_experts <= 128, T >= 8192) each token's
   TOP_K distinct selections are packed into a per-token bitset
   (``_sel_to_bits_kernel``) and ``_bit_hist_kernel`` counts one bit per expert
   over T lanes instead of T*TOP_K lanes; smaller shapes keep the direct
   1-D per-expert ``_hist_kernel`` scan with static-unrolled chunks.
4. ``_contrib_kernel`` -- per-token ``sum_i p_ti * counts_i`` from softmax;
   the replicated counter block is written by a flat 1-D ``_replicate_kernel``
   (a 2-D store tile measured ~50 us vs ~3 us) and enabled above 1<<16 lanes.
5. ``_final_kernel`` -- reduces the contributions with a vector accumulator,
   recovers the valid-token count as ``sum(counts) / TOP_K`` from the histogram
   output, and applies ``NUM_EXPERTS / max(valid^2, 1)``.

Every buffer is allocated with ``torch.empty``: each kernel writes the full
extent it later gets read at, keeping the host path launch-bound on the small
benchmark shapes.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# One full accelerator vector per token tile.
_BLOCK_TOKENS = 64
# Upper bound on the flat 1-D selection chunk width consumed by the histogram
# kernel.  The chunk count is a constexpr: dynamic loops cost ~12 us per
# program on this backend, while the static unroll runs at the usual reduce
# speed.  16384 measured faster than 65536 for both 64- and 128-expert shapes.
_SEL_CHUNK = 16384
# Width of the final 1-D contribution reduction (4096 lanes exceeds the
# compiler's buffer-size tuning limit on this backend).
_FINAL_BLOCK = 1024
# Contribution-pass lane count above which replicating the counters into a 2-D
# block beats the per-lane broadcast penalty (with the flat replicate kernel).
_REPL_MIN_LANES = 1 << 16
# Fused multi-rank selection is used for small/medium work tiles (fewer
# launches + no mark kernels); large tiles keep the separate rank/mark chain
# because the live int32/int64 tile spills under the static loop.
_FUSED_WORK_LIMIT = 1 << 21
# int64 packing of (order-preserving key, expert index).
_IDX_BITS = tl.constexpr(30)
_IDX_MASK = tl.constexpr((1 << 30) - 1)
# Marked lanes hold the largest key word (0xFFFFFFFF) so they can never win
# the signed min over the packed (key, index) words.
_EXCLUDED_KEY = tl.constexpr(-1)
_NEG_INF = tl.constexpr(float("-inf"))


@triton.jit
def _key_kernel(
    logits_ptr,
    keys_ptr,
    logits_pad_ptr,
    total,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    WRITE_PAD: tl.constexpr,
):
    # Flat 1-D build of the order-preserving int32 key (max logit -> min key).
    # 1-D kernels run at full block-DMA bandwidth on XPU3 while 2-D stores were
    # measured at two orders of magnitude lower throughput.
    #
    # The address stays strictly affine: clamping the source index instead was
    # measured 4x slower (per-lane gather).  Only lanes past the logical end are
    # skipped, and the downstream kernels treat every row past NUM_TOKENS as
    # invalid, so an uninitialised tail is never used as a real value.
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        values = tl.load(logits_ptr + off).to(tl.float32)
        bits = values.to(tl.int32, bitcast=True)
        key = bits ^ (((bits >> 31) ^ -1) & 0x7FFFFFFF)
        tl.store(keys_ptr + off, key)
        if WRITE_PAD:
            tl.store(logits_pad_ptr + off, values)
    else:
        mask = off < total
        values = tl.load(logits_ptr + off, mask=mask, other=-float("inf")).to(
            tl.float32
        )
        bits = values.to(tl.int32, bitcast=True)
        key = bits ^ (((bits >> 31) ^ -1) & 0x7FFFFFFF)
        tl.store(keys_ptr + off, key, mask=mask)
        if WRITE_PAD:
            # The softmax pass needs the raw logits again; a flat fp32 copy with
            # the same layout gives it clamp-free affine tile loads (and the
            # slack tail absorbs the trailing tile).
            tl.store(logits_pad_ptr + off, values, mask=mask)


@triton.jit
def _key_kernel16_pack(
    bits_ptr,
    pack_ptr,
    logits_pad_ptr,
    total,
    NUM_EXPERTS: tl.constexpr,
    POW2_E: tl.constexpr,
    STORE_PAD: tl.constexpr,
    IS_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    # 16-bit fp16/bf16 order-preserving min-key pre-packed with the expert
    # index into one positive int32 word: (key << 15) | e.  Reading the raw
    # int16 bit view avoids an fp32 round-trip for both dtypes (their bit
    # layouts share the same sign-magnitude 16-bit ordering transform).
    # Negative floats keep their bit pattern and positives map to 0x7FFF-u;
    # the plain 0x7FFF-bits form inverts the order among negatives.
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        raw = tl.load(bits_ptr + off)
        u = raw.to(tl.int32) & 0xFFFF
        key = u ^ ((((u >> 15) - 1) & 0x7FFF))
        if POW2_E:
            e = off & (NUM_EXPERTS - 1)
        else:
            e = off % NUM_EXPERTS
        tl.store(pack_ptr + off, (key << 15) | e)
        if STORE_PAD:
            if IS_BF16:
                values = (u << 16).to(tl.float32, bitcast=True)
            else:
                values = raw.to(tl.float16, bitcast=True).to(tl.float32)
            tl.store(logits_pad_ptr + off, values)
    else:
        mask = off < total
        raw = tl.load(bits_ptr + off, mask=mask, other=-1)
        u = raw.to(tl.int32) & 0xFFFF
        key = u ^ ((((u >> 15) - 1) & 0x7FFF))
        if POW2_E:
            e = off & (NUM_EXPERTS - 1)
        else:
            e = off % NUM_EXPERTS
        tl.store(pack_ptr + off, (key << 15) | e, mask=mask)
        if STORE_PAD:
            if IS_BF16:
                values = (u << 16).to(tl.float32, bitcast=True)
            else:
                values = raw.to(tl.float16, bitcast=True).to(tl.float32)
            tl.store(logits_pad_ptr + off, values, mask=mask)


# Flat 1-D block for the key builder (streams at full block-DMA bandwidth).
_KEY_BLOCK = 16384
# Extra int32 slots past the key buffer body, absorbing the trailing tile's
# over-read/over-write (the XPU3 legalizer emits tiles that run past the
# logical end; the slack keeps them inside our own allocation).
_KEY_SLACK = 4096


@triton.jit
def _rank_kernel(
    keys_ptr,
    sel_ptr,
    mask_ptr,
    num_tokens,
    RANK: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_MASK: tl.constexpr,
    FULL_ROWS: tl.constexpr,
    PADDED: tl.constexpr,
):
    # Selection on int32 order-preserving keys (fp32 and narrow fp16/bf16
    # expert counts): flip the sign bit so a signed min picks the largest
    # logit and let the hardware reduction carry the index.  Ties resolve to
    # the lowest index, matching the packed and generic paths.  Padded expert
    # lanes are neutralized by a compile-time predicate.
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    if FULL_ROWS:
        tok_safe = tok
        if HAS_MASK:
            valid = tl.load(mask_ptr + tok) != 0
    else:
        in_range = tok < num_tokens
        tok_safe = tl.minimum(tok, num_tokens - 1)
        if HAS_MASK:
            mask_values = tl.load(mask_ptr + tok_safe)
            valid = in_range & (mask_values != 0)
        else:
            valid = in_range
    k = tl.load(keys_ptr + tok_safe[:, None] * NUM_EXPERTS + e[None, :])
    k = k ^ -2147483648
    if PADDED:
        k = tl.where(e[None, :] < NUM_EXPERTS, k, 0x7FFFFFFF)
    _, sel = tl.min(
        k,
        axis=1,
        return_indices=True,
        return_indices_tie_break_left=True,
    )
    sel = sel.to(tl.int32)
    if HAS_MASK or not FULL_ROWS:
        sel = tl.where(valid, sel, -1)
    tl.store(sel_ptr + tok * TOP_K + RANK, sel)


@triton.jit
def _rank_kernel_packed(
    pack_ptr,
    sel_ptr,
    mask_ptr,
    num_tokens,
    RANK: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_MASK: tl.constexpr,
    FULL_ROWS: tl.constexpr,
    PADDED: tl.constexpr,
):
    # One signed int32 min over the pre-packed (key, index) word returns the
    # largest logit with the lowest index on ties (index in the low 15 bits).
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    if FULL_ROWS:
        tok_safe = tok
        if HAS_MASK:
            valid = tl.load(mask_ptr + tok) != 0
    else:
        in_range = tok < num_tokens
        tok_safe = tl.minimum(tok, num_tokens - 1)
        if HAS_MASK:
            mask_values = tl.load(mask_ptr + tok_safe)
            valid = in_range & (mask_values != 0)
        else:
            valid = in_range
    pack = tl.load(pack_ptr + tok_safe[:, None] * NUM_EXPERTS + e[None, :])
    if PADDED:
        pack = tl.where(e[None, :] < NUM_EXPERTS, pack, 0x7FFFFFFF)
    best = tl.min(pack, axis=1)
    sel = (best & 0x7FFF).to(tl.int32)
    if HAS_MASK or not FULL_ROWS:
        sel = tl.where(valid, sel, -1)
    tl.store(sel_ptr + tok * TOP_K + RANK, sel)


@triton.jit
def _rank_fused_packed(
    pack_ptr,
    sel_ptr,
    mask_ptr,
    num_tokens,
    TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_MASK: tl.constexpr,
    FULL_ROWS: tl.constexpr,
    PADDED: tl.constexpr,
):
    # Fused all-rank selection for packed 16-bit keys (small/medium tiles):
    # one launch computes every rank in registers, replacing TOP_K rank
    # launches and TOP_K-1 scatter-mark launches.  The exclusion rewrite
    # ``pack = where(e == sel, MAX, pack)`` was verified by value against the
    # reference on every benchmark and negative/full-negative probe.
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    if FULL_ROWS:
        tok_safe = tok
        if HAS_MASK:
            valid = tl.load(mask_ptr + tok) != 0
    else:
        in_range = tok < num_tokens
        tok_safe = tl.minimum(tok, num_tokens - 1)
        if HAS_MASK:
            mask_values = tl.load(mask_ptr + tok_safe)
            valid = in_range & (mask_values != 0)
        else:
            valid = in_range
    pack = tl.load(pack_ptr + tok_safe[:, None] * NUM_EXPERTS + e[None, :])
    if PADDED:
        pack = tl.where(e[None, :] < NUM_EXPERTS, pack, 0x7FFFFFFF)
    for r in tl.static_range(0, TOP_K):
        best = tl.min(pack, axis=1)
        raw_sel = (best & 0x7FFF).to(tl.int32)
        if HAS_MASK or not FULL_ROWS:
            tl.store(sel_ptr + tok * TOP_K + r, tl.where(valid, raw_sel, -1))
        else:
            tl.store(sel_ptr + tok * TOP_K + r, raw_sel)
        if r + 1 < TOP_K:
            pack = tl.where(e[None, :] == raw_sel[:, None], 0x7FFFFFFF, pack)


@triton.jit
def _rank_fused_i64(
    keys_ptr,
    sel_ptr,
    mask_ptr,
    num_tokens,
    TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_MASK: tl.constexpr,
    FULL_ROWS: tl.constexpr,
    PADDED: tl.constexpr,
):
    # Fused all-rank selection for int32 keys via inline int64 (key, index)
    # packing: used for small/medium int32-key tiles (fp32 and narrow
    # fp16/bf16); the live int64 tile spills on large shapes.
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    if FULL_ROWS:
        tok_safe = tok
        if HAS_MASK:
            valid = tl.load(mask_ptr + tok) != 0
    else:
        in_range = tok < num_tokens
        tok_safe = tl.minimum(tok, num_tokens - 1)
        if HAS_MASK:
            mask_values = tl.load(mask_ptr + tok_safe)
            valid = in_range & (mask_values != 0)
        else:
            valid = in_range
    keys = tl.load(keys_ptr + tok_safe[:, None] * NUM_EXPERTS + e[None, :])
    pack = (keys.to(tl.int64) & 0xFFFFFFFF) << _IDX_BITS
    pack = pack | e[None, :].to(tl.int64)
    sent = tl.full((), 1 << 62, tl.int64)
    if PADDED:
        pack = tl.where(e[None, :] < NUM_EXPERTS, pack, sent)
    for r in tl.static_range(0, TOP_K):
        best = tl.min(pack, axis=1)
        raw_sel = (best & _IDX_MASK).to(tl.int32)
        if HAS_MASK or not FULL_ROWS:
            tl.store(sel_ptr + tok * TOP_K + r, tl.where(valid, raw_sel, -1))
        else:
            tl.store(sel_ptr + tok * TOP_K + r, raw_sel)
        if r + 1 < TOP_K:
            pack = tl.where(e[None, :] == raw_sel[:, None], sent, pack)


@triton.jit
def _mark_kernel16(
    keys_ptr,
    sel_ptr,
    NUM_EXPERTS: tl.constexpr,
    RANK: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    # Exclude the rank's selection from the next launch by writing the max
    # packed sentinel (0x7FFFFFFF) into the selected lane.
    pid = tl.program_id(0)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    sel = tl.load(sel_ptr + tok * TOP_K + RANK).to(tl.int32)
    sel_safe = tl.maximum(sel, 0)
    tl.store(keys_ptr + tok * NUM_EXPERTS + sel_safe, 0x7FFFFFFF)


@triton.jit
def _mark_kernel(
    keys_ptr,
    sel_ptr,
    NUM_EXPERTS: tl.constexpr,
    RANK: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    # Exclude the rank's selection from the next launch by storing -1 into
    # the working buffer. The scatter address comes from a global-memory load,
    # so it keeps the blocked layout (a reduce result cannot be used as an
    # address on this backend).
    pid = tl.program_id(0)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    sel = tl.load(sel_ptr + tok * TOP_K + RANK).to(tl.int32)
    sel_safe = tl.maximum(sel, 0)
    tl.store(keys_ptr + tok * NUM_EXPERTS + sel_safe, _EXCLUDED_KEY)


@triton.jit
def _hist_kernel(
    sel_ptr,
    counts_ptr,
    sel_length,
    NUM_EXPERTS: tl.constexpr,
    NEED_GATE: tl.constexpr,
    CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    # One program per expert streams the whole flat selection buffer and
    # publishes its count with a single scalar store.  Both properties are
    # load-bearing on XPU3: a per-program store costs ~10 us here, so padded
    # expert lanes must not launch, and grouping experts into one program needs
    # either per-expert stores (same cost) or a 2-D compare tile (uni_sram), so
    # one expert per program is the layout that stays cheap.
    e = tl.program_id(0)
    # Integer accumulation: casting the predicate per lane to fp32 measures
    # ~1.85x slower than summing int32 lanes and converting once (67 us vs
    # 37 us per 128 experts at the largest shape).
    acc = 0
    for chunk in tl.static_range(0, NUM_CHUNKS):
        off = chunk * CHUNK + tl.arange(0, CHUNK)
        vals = tl.load(sel_ptr + off).to(tl.int32)
        # Only a trailing partial chunk holds uninitialised lanes; gating it with
        # a predicate (not a masked load: those mis-distribute counts here) costs
        # a full extra compare+and pass, so it is emitted for that chunk only.
        if NEED_GATE and chunk == NUM_CHUNKS - 1:
            acc += tl.sum(((vals == e) & (off < sel_length)).to(tl.int32), axis=0)
        else:
            acc += tl.sum((vals == e).to(tl.int32), axis=0)
    tl.store(counts_ptr + e, acc.to(tl.float32))


@triton.jit
def _sel_to_bits_kernel(
    sel_ptr,
    words_ptr,
    sel_rows,
    TOP_K: tl.constexpr,
    W: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    ALL_VALID: tl.constexpr,
):
    # Pack each valid token's TOP_K distinct selections into the per-token
    # expert bitmask (W int32 words). Counting bits per expert then scans T
    # lanes per expert instead of T*TOP_K lanes (8x less work for TOP_K=8).
    pid = tl.program_id(0)
    t = pid * BLOCK + tl.arange(0, BLOCK)
    mask = t < sel_rows
    w0 = tl.zeros((BLOCK,), dtype=tl.int32)
    w1 = tl.zeros((BLOCK,), dtype=tl.int32)
    w2 = tl.zeros((BLOCK,), dtype=tl.int32)
    w3 = tl.zeros((BLOCK,), dtype=tl.int32)
    for r in tl.static_range(0, TOP_K):
        if EVEN:
            s = tl.load(sel_ptr + t * TOP_K + r).to(tl.int32)
        else:
            s = tl.load(
                sel_ptr + t * TOP_K + r,
                mask=mask,
                other=-1,
            ).to(tl.int32)
        if ALL_VALID:
            bit = 1 << (s & 31)
        else:
            valid = s >= 0
            bit = tl.where(valid, 1 << (s & 31), 0)
        wi = s >> 5
        w0 = w0 | tl.where(wi == 0, bit, 0)
        if W > 1:
            w1 = w1 | tl.where(wi == 1, bit, 0)
        if W > 2:
            w2 = w2 | tl.where(wi == 2, bit, 0)
        if W > 3:
            w3 = w3 | tl.where(wi == 3, bit, 0)
    if EVEN:
        tl.store(words_ptr + 0 * STRIDE + t, w0)
        if W > 1:
            tl.store(words_ptr + 1 * STRIDE + t, w1)
        if W > 2:
            tl.store(words_ptr + 2 * STRIDE + t, w2)
        if W > 3:
            tl.store(words_ptr + 3 * STRIDE + t, w3)
    else:
        tl.store(words_ptr + 0 * STRIDE + t, w0, mask=mask)
        if W > 1:
            tl.store(words_ptr + 1 * STRIDE + t, w1, mask=mask)
        if W > 2:
            tl.store(words_ptr + 2 * STRIDE + t, w2, mask=mask)
        if W > 3:
            tl.store(words_ptr + 3 * STRIDE + t, w3, mask=mask)


@triton.jit
def _bit_hist_kernel(
    words_ptr,
    counts_ptr,
    T_sel,
    CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    STRIDE: tl.constexpr,
    NEED_GATE: tl.constexpr,
):
    e = tl.program_id(0)
    w = e // 32
    b = e % 32
    acc = 0
    for chunk in tl.static_range(0, NUM_CHUNKS):
        off = chunk * CHUNK + tl.arange(0, CHUNK)
        vals = tl.load(words_ptr + w * STRIDE + off)
        bits = (vals >> b) & 1
        if NEED_GATE and chunk == NUM_CHUNKS - 1:
            bits = bits & (off < T_sel)
        acc += tl.sum(bits, axis=0)
    tl.store(counts_ptr + e, acc.to(tl.float32))


@triton.jit
def _replicate_kernel(
    counts_ptr,
    replica_ptr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # Flat 1-D tiling of the small counter vector into the (BLOCK_TOKENS,
    # BLOCK_E) replica block.  A 2-D store tile measured ~50 us on this backend
    # (2-D stores scalarize), while the flat affine store runs at ~6 us.
    pid = tl.program_id(0)
    off = pid * CHUNK + tl.arange(0, CHUNK)
    # Padded expert lanes wrap onto real counters: their probability lanes are
    # zero, so the product contributes nothing (a separate clamp would clash
    # with the mask-row clamp during legalisation).
    counts = tl.load(counts_ptr + (off % BLOCK_E) % NUM_EXPERTS)
    tl.store(replica_ptr + off, counts)


@triton.jit
def _contrib_kernel(
    logits_ptr,
    counts_ptr,
    contrib_ptr,
    mask_ptr,
    num_tokens,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_REPL: tl.constexpr,
    FULL_ROWS: tl.constexpr,
    PADDED: tl.constexpr,
):
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    if FULL_ROWS:
        if HAS_MASK:
            valid = tl.load(mask_ptr + tok) != 0
    else:
        in_range = tok < num_tokens
        if HAS_MASK:
            tok_clamped = tl.minimum(tok, num_tokens - 1)
            mask_values = tl.load(mask_ptr + tok_clamped)
            valid = in_range & (mask_values != 0)
        else:
            valid = in_range
    # The launch grid covers the whole padded contribution buffer, so rows past
    # the last token keep streaming the (slack-padded) logits copy and store an
    # explicit zero; that removes the host-side zero-fill of the contribution
    # buffer.  The affine address below stays in bounds because the caller sizes
    # the padded logits buffer to that same row count.
    logits = tl.load(logits_ptr + tok[:, None] * NUM_EXPERTS + e[None, :]).to(
        tl.float32
    )
    if FULL_ROWS:
        if PADDED:
            logits = tl.where(e[None, :] < NUM_EXPERTS, logits, _NEG_INF)
    else:
        if PADDED:
            logits = tl.where(
                in_range[:, None] & (e[None, :] < NUM_EXPERTS), logits, _NEG_INF
            )
        else:
            logits = tl.where(in_range[:, None], logits, _NEG_INF)
    logits = logits - tl.max(logits, axis=1)[:, None]
    numerators = tl.exp(logits)
    probabilities = numerators / tl.sum(numerators, axis=1)[:, None]
    if HAS_REPL:
        # Fully vectorised path: both operands of the weighted sum come from
        # memory, which is what this backend lowers at full speed.
        counts = tl.load(
            counts_ptr + tl.arange(0, BLOCK_TOKENS)[:, None] * BLOCK_E + e[None, :]
        )
    else:
        # Small shapes: the per-lane broadcast penalty is cheaper than a
        # separate replication pass.  Padded lanes wrap onto real counters with
        # a modulo (a bit-and for power-of-two expert counts).
        counts = tl.load(counts_ptr + (e % NUM_EXPERTS))[None, :]
    contributions = tl.sum(probabilities * counts, axis=1)
    if FULL_ROWS and not HAS_MASK:
        tl.store(contrib_ptr + tok, contributions)
    else:
        tl.store(contrib_ptr + tok, tl.where(valid, contributions, 0.0))


@triton.jit
def _final_kernel(
    contrib_ptr,
    counts_ptr,
    num_chunks,
    out_ptr,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for chunk in range(0, num_chunks):
        off = chunk * BLOCK + tl.arange(0, BLOCK)
        # The buffer is zero-filled past the last token, so no load mask is
        # needed (masked 1-D loads were measured to mis-reduce here).
        acc += tl.load(contrib_ptr + off)
    total = tl.sum(acc, axis=0)
    # The valid-token count is derived from the histogram itself: every valid
    # token contributes exactly TOP_K selections.  The padded counter lanes
    # (NUM_EXPERTS <= e < BLOCK) are written as zero by the histogram, and the
    # load uses the same BLOCK width as the contribution reduce above so all
    # reductions in this kernel share one cluster layout.
    i = tl.arange(0, BLOCK)
    counts = tl.load(counts_ptr + tl.minimum(i, NUM_EXPERTS - 1))
    counts = tl.where(i < NUM_EXPERTS, counts, 0.0)
    valid = tl.sum(counts, axis=0) / TOP_K
    tl.store(out_ptr, total * NUM_EXPERTS / tl.maximum(valid * valid, 1.0))


def _next_pow2(value: int) -> int:
    result = 1
    while result < value:
        result *= 2
    return result


def moe_load_balance_loss(
    gate_logits: torch.Tensor,
    top_k: int = 2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    from flag_gems.fused.moe_load_balance_loss import _validate_inputs

    _validate_inputs(gate_logits, top_k, attention_mask)
    logger.debug("GEMS_KUNLUNXIN MOE_LOAD_BALANCE_LOSS")

    logits = gate_logits.contiguous()
    num_tokens, num_experts = logits.shape
    flat_mask = (
        logits if attention_mask is None else attention_mask.reshape(-1).contiguous()
    )
    has_mask = attention_mask is not None

    num_tiles = triton.cdiv(num_tokens, _BLOCK_TOKENS)
    sel_rows = num_tiles * _BLOCK_TOKENS
    # Selection tile width: exact for power-of-two expert counts >= 8 (the
    # measured sweep shows exact widths are numerically sound here and avoid
    # padding lanes); non-power-of-two counts pad to next_pow2 and mask.
    block_e = max(8, _next_pow2(num_experts))
    exact_e = block_e == num_experts
    # Contribution tile width keeps the same exact/power-of-two width so the
    # aligned fast path can read the original logits without over-reading the
    # last row; the final reduction block is at least one vector tile.
    contrib_block_e = block_e
    final_block = max(
        _BLOCK_TOKENS, contrib_block_e, min(_FINAL_BLOCK, _next_pow2(num_tokens))
    )
    num_chunks = triton.cdiv(num_tokens, final_block)
    rows_sel = sel_rows
    rows_max = max(rows_sel, num_chunks * final_block)
    need_logits_pad = (num_tokens % final_block != 0) or (not exact_e)

    key_grid = triton.cdiv(rows_max * num_experts, _KEY_BLOCK) * _KEY_BLOCK
    keys_len = key_grid + 4 * block_e + _KEY_SLACK
    # Exact fp16/bf16 order fits in 16 bits and the index in 15 bits, so the
    # pre-packed int32 path is used once the expert count is >= 24 (narrow
    # expert counts keep the proven int32 key + int64 pack path).
    key16 = (
        logits.dtype in (torch.float16, torch.bfloat16) and 24 <= num_experts <= 32768
    )
    keys = torch.empty(keys_len, dtype=torch.int32, device=logits.device)
    logits_pad = (
        torch.empty(keys_len, dtype=torch.float32, device=logits.device)
        if need_logits_pad
        else logits
    )
    sel_length = sel_rows * top_k
    sel_chunk = min(_SEL_CHUNK, _next_pow2(sel_length))
    # Keep the static unroll bounded (<=64 chunks) for very long selections.
    min_chunk = _next_pow2(triton.cdiv(sel_length, 64))
    if sel_chunk < min_chunk:
        sel_chunk = min_chunk
    sel_chunks = triton.cdiv(sel_length, sel_chunk)
    sel = torch.empty(
        (sel_chunks * sel_chunk,),
        dtype=torch.int32,
        device=logits.device,
    )
    use_bit_hist = num_experts <= 128 and num_tokens >= 8192
    if use_bit_hist:
        bit_w = triton.cdiv(num_experts, 32)
        bit_block = min(1024, _next_pow2(sel_rows))
        bit_chunk = min(16384, _next_pow2(sel_rows))
        bit_chunks = triton.cdiv(sel_rows, bit_chunk)
        # Each word plane is padded to the full extent the histogram reads it
        # at (same layout convention as the padded selection buffer below).
        bit_stride = bit_chunks * bit_chunk
        words = torch.empty(
            (bit_w * bit_stride,),
            dtype=torch.int32,
            device=logits.device,
        )
    else:
        bit_w = bit_block = bit_chunk = bit_chunks = bit_stride = None
        words = None
    counts = torch.empty(num_experts, dtype=torch.float32, device=logits.device)
    use_repl = rows_max * contrib_block_e >= _REPL_MIN_LANES
    replica = (
        torch.empty(
            _BLOCK_TOKENS * contrib_block_e, dtype=torch.float32, device=logits.device
        )
        if use_repl
        else counts
    )
    contributions = torch.empty(
        num_chunks * final_block, dtype=torch.float32, device=logits.device
    )
    output = torch.empty((), dtype=torch.float32, device=logits.device)

    total_elems = num_tokens * num_experts
    key_even = total_elems % _KEY_BLOCK == 0
    pow2_e = (num_experts & (num_experts - 1)) == 0
    rank_full = num_tokens % _BLOCK_TOKENS == 0
    padded_e = not exact_e
    mark_bt = 256 if sel_rows % 256 == 0 else _BLOCK_TOKENS
    mark_grid = sel_rows // mark_bt
    work = num_tokens * num_experts
    with torch_device_fn.device(logits.device):
        if key16:
            bits = logits.view(torch.int16)
            _key_kernel16_pack[(triton.cdiv(total_elems, _KEY_BLOCK),)](
                bits,
                keys,
                logits_pad,
                total_elems,
                NUM_EXPERTS=num_experts,
                POW2_E=pow2_e,
                STORE_PAD=need_logits_pad,
                IS_BF16=logits.dtype == torch.bfloat16,
                BLOCK=_KEY_BLOCK,
                EVEN=key_even,
            )
        else:
            _key_kernel[(triton.cdiv(total_elems, _KEY_BLOCK),)](
                logits,
                keys,
                logits_pad,
                total_elems,
                BLOCK=_KEY_BLOCK,
                EVEN=key_even,
                WRITE_PAD=need_logits_pad,
            )
        fused = top_k <= 4 and work <= _FUSED_WORK_LIMIT
        if fused and key16:
            _rank_fused_packed[(num_tiles,)](
                keys,
                sel,
                flat_mask,
                num_tokens,
                TOP_K=top_k,
                NUM_EXPERTS=num_experts,
                BLOCK_TOKENS=_BLOCK_TOKENS,
                BLOCK_E=block_e,
                HAS_MASK=has_mask,
                FULL_ROWS=rank_full,
                PADDED=padded_e,
            )
        elif fused:
            _rank_fused_i64[(num_tiles,)](
                keys,
                sel,
                flat_mask,
                num_tokens,
                TOP_K=top_k,
                NUM_EXPERTS=num_experts,
                BLOCK_TOKENS=_BLOCK_TOKENS,
                BLOCK_E=block_e,
                HAS_MASK=has_mask,
                FULL_ROWS=rank_full,
                PADDED=padded_e,
            )
        else:
            for rank in range(top_k):
                if key16:
                    _rank_kernel_packed[(num_tiles,)](
                        keys,
                        sel,
                        flat_mask,
                        num_tokens,
                        RANK=rank,
                        TOP_K=top_k,
                        NUM_EXPERTS=num_experts,
                        BLOCK_TOKENS=_BLOCK_TOKENS,
                        BLOCK_E=block_e,
                        HAS_MASK=has_mask,
                        FULL_ROWS=rank_full,
                        PADDED=padded_e,
                    )
                else:
                    _rank_kernel[(num_tiles,)](
                        keys,
                        sel,
                        flat_mask,
                        num_tokens,
                        RANK=rank,
                        TOP_K=top_k,
                        NUM_EXPERTS=num_experts,
                        BLOCK_TOKENS=_BLOCK_TOKENS,
                        BLOCK_E=block_e,
                        HAS_MASK=has_mask,
                        FULL_ROWS=rank_full,
                        PADDED=padded_e,
                    )
                if rank + 1 < top_k:
                    if key16:
                        _mark_kernel16[(mark_grid,)](
                            keys,
                            sel,
                            NUM_EXPERTS=num_experts,
                            RANK=rank,
                            TOP_K=top_k,
                            BLOCK_TOKENS=mark_bt,
                        )
                    else:
                        _mark_kernel[(mark_grid,)](
                            keys,
                            sel,
                            NUM_EXPERTS=num_experts,
                            RANK=rank,
                            TOP_K=top_k,
                            BLOCK_TOKENS=mark_bt,
                        )
        if use_bit_hist:
            bit_even = sel_rows % bit_block == 0
            _sel_to_bits_kernel[(triton.cdiv(sel_rows, bit_block),)](
                sel,
                words,
                sel_rows,
                TOP_K=top_k,
                W=bit_w,
                STRIDE=bit_stride,
                BLOCK=bit_block,
                EVEN=bit_even,
                ALL_VALID=(not has_mask) and (sel_rows == num_tokens),
            )
            _bit_hist_kernel[(num_experts,)](
                words,
                counts,
                sel_rows,
                CHUNK=bit_chunk,
                NUM_CHUNKS=bit_chunks,
                STRIDE=bit_stride,
                NEED_GATE=bit_stride != sel_rows,
            )
        else:
            _hist_kernel[(num_experts,)](
                sel,
                counts,
                sel_length,
                NUM_EXPERTS=num_experts,
                NEED_GATE=sel_chunks * sel_chunk != sel_length,
                CHUNK=sel_chunk,
                NUM_CHUNKS=sel_chunks,
            )
        if use_repl:
            rep_total = _BLOCK_TOKENS * contrib_block_e
            rep_chunk = min(8192, rep_total)
            _replicate_kernel[(rep_total // rep_chunk,)](
                counts,
                replica,
                NUM_EXPERTS=num_experts,
                BLOCK_TOKENS=_BLOCK_TOKENS,
                BLOCK_E=contrib_block_e,
                CHUNK=rep_chunk,
            )
        _contrib_kernel[(num_chunks * (final_block // _BLOCK_TOKENS),)](
            logits_pad,
            replica,
            contributions,
            flat_mask,
            num_tokens,
            NUM_EXPERTS=num_experts,
            BLOCK_TOKENS=_BLOCK_TOKENS,
            BLOCK_E=contrib_block_e,
            HAS_MASK=has_mask,
            HAS_REPL=use_repl,
            FULL_ROWS=not need_logits_pad,
            PADDED=contrib_block_e != num_experts,
        )
        _final_kernel[(1,)](
            contributions,
            counts,
            num_chunks,
            output,
            NUM_EXPERTS=num_experts,
            TOP_K=top_k,
            BLOCK=final_block,
        )

    return output


__all__ = ["moe_load_balance_loss"]
