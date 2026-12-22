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
* a data-dependent rewrite of a 2-D tile that then feeds a reduce can be
  miscompiled (the reduce sees the pre-rewrite value).  Reduce inputs are
  therefore built only from loads plus compile-time-analyzable predicates;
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

1. ``_key_kernel``   -- flat 1-D build of the order-preserving int32 key
   (max logit -> min key) plus an fp32 copy of the logits; 1-D streams at
   block-DMA bandwidth while a 2-D store measured ~20x slower.
2. ``_rank_kernel`` x TOP_K -- one launch per selected expert, ``RANK`` being
   a constexpr; each launch loads the key tile, packs ``(key, index)`` into
   one int64 word and takes a single ``tl.min(axis=1)``.
3. ``_mark_kernel``  -- after each rank, writes the maximum key word into the
   selected lane so the next launch cannot pick it again.  The scatter
   address comes from the *written* selection buffer (reduce results cannot
   be used as addresses on this backend).
4. ``_hist_kernel``  -- 1-D histogram of the flat selection buffer, one
   program per expert, with the chunk loop unrolled on a constexpr count.
5. ``_contrib_kernel`` -- per-token ``sum_i p_ti * counts_i`` from softmax;
   its grid covers the whole padded contribution buffer so the rows past the
   last token are explicitly zeroed (no host-side fill).
6. ``_final_kernel`` -- reduces the contributions, recovers the valid-token
   count as ``sum(counts) / TOP_K`` from the histogram output, and applies
   ``NUM_EXPERTS / max(valid^2, 1)``.

Every buffer is allocated with ``torch.empty``: each kernel writes the full
extent it later gets read at, so the host path stays at five allocations and
``2 * TOP_K + 3`` launches (host-dispatch bound on the small benchmark shapes).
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
# speed.
_SEL_CHUNK = 65536
# Width of the final 1-D contribution reduction (4096 lanes exceeds the
# compiler's buffer-size tuning limit on this backend).
_FINAL_BLOCK = 1024
# Contribution-pass lane count above which replicating the counters into a 2-D
# block beats the per-lane broadcast penalty.
_REPL_MIN_LANES = 1 << 19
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
    mask = off < total
    values = tl.load(logits_ptr + off, mask=mask, other=-float("inf")).to(tl.float32)
    bits = values.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, ~bits, bits ^ -2147483648)
    tl.store(keys_ptr + off, ordered ^ -1, mask=mask)
    # The softmax pass needs the raw logits again; a flat fp32 copy with the
    # same layout gives it clamp-free affine tile loads (and the slack tail
    # absorbs the trailing tile).
    tl.store(logits_pad_ptr + off, values, mask=mask)


@triton.jit
def _key_kernel16(
    logits_ptr,
    keys_ptr,
    logits_pad_ptr,
    total,
    IS_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # 16-bit variant of the key builder: the exact fp16/bf16 order fits in 16
    # bits, so the selection passes read half the bytes.  Same affine flat
    # addressing as the int32 variant (clamping the index instead was measured
    # 4x slower).  The stored code is the min-key form: 0 = largest logit.
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    values = tl.load(logits_ptr + off, mask=mask, other=-float("inf")).to(tl.float32)
    if IS_BF16:
        # bf16 -> fp32 is exact; its top 16 bits are the bf16 bit pattern.
        bits = values.to(tl.int32, bitcast=True) >> 16
    else:
        bits = values.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32)
    key = 32767 - bits
    tl.store(keys_ptr + off, key.to(tl.uint16), mask=mask)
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
):
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    in_range = tok < num_tokens
    tok_safe = tl.minimum(tok, num_tokens - 1)
    if HAS_MASK:
        mask_values = tl.load(mask_ptr + tok_safe)
        valid = in_range & (mask_values != 0)
    else:
        valid = in_range
    keys = tl.load(keys_ptr + tok[:, None] * NUM_EXPERTS + e[None, :])
    # A signed min over the packed (key, index) word returns the largest logit,
    # lowest index on ties. Pad lanes (past NUM_EXPERTS) are neutralized with a
    # compile-time predicate; the trailing tile reads into the slack gap of the
    # key buffer, so the load needs no clamp and stays affine.
    # The key buffer already stores the complemented (min-key) form, so the
    # stored word is used as-is; the max logit has the smallest key.
    key = keys
    # Neutralize lanes past NUM_EXPERTS in the int32 key domain: they point at
    # the neighbouring row's keys and must never win the selection.
    key = tl.where(e[None, :] < NUM_EXPERTS, key, -1)
    pack = (key.to(tl.int64) & 0xFFFFFFFF) << _IDX_BITS
    pack = pack | e[None, :].to(tl.int64)
    best = tl.min(pack, axis=1)
    sel = best & _IDX_MASK
    # Padded tokens read a clamped row, so ``sel`` is always in range.
    tl.store(sel_ptr + tok * TOP_K + RANK, tl.where(valid, sel, -1).to(tl.int32))


@triton.jit
def _rank_kernel16(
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
):
    # Same selection as ``_rank_kernel`` on 16-bit keys: the (key, index) pair
    # is packed into one 31-bit word (the exact 16-bit order plus 15 index bits),
    # so a single signed ``tl.min`` returns the winner without any 64-bit lane
    # arithmetic (measured ~2.6x faster than the int64 pack).
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    in_range = tok < num_tokens
    tok_safe = tl.minimum(tok, num_tokens - 1)
    if HAS_MASK:
        mask_values = tl.load(mask_ptr + tok_safe)
        valid = in_range & (mask_values != 0)
    else:
        valid = in_range
    keys = tl.load(keys_ptr + tok[:, None] * NUM_EXPERTS + e[None, :]).to(tl.int32)
    # Padded expert lanes take the largest code so they never win the min.
    key = tl.where(e[None, :] < NUM_EXPERTS, keys, 65535)
    pack = (key << 15) | e[None, :]
    best = tl.min(pack, axis=1)
    sel = best & 0x7FFF
    tl.store(sel_ptr + tok * TOP_K + RANK, tl.where(valid, sel, -1))


@triton.jit
def _mark_kernel16(
    keys_ptr,
    sel_ptr,
    NUM_EXPERTS: tl.constexpr,
    RANK: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    # Exclude the rank's selection from the next launch; 65535 is the largest
    # 16-bit code, so the next ``tl.min`` can never pick it again.
    pid = tl.program_id(0)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    sel = tl.load(sel_ptr + tok * TOP_K + RANK)
    sel_safe = tl.maximum(sel, 0)
    tl.store(keys_ptr + tok * NUM_EXPERTS + sel_safe, 65535)


@triton.jit
def _mark_kernel(
    keys_ptr,
    sel_ptr,
    NUM_EXPERTS: tl.constexpr,
    RANK: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    # Exclude the rank's selection from the next launch by storing -inf into
    # the working buffer. The scatter address comes from a global-memory load,
    # so it keeps the blocked layout (a reduce result cannot be used as an
    # address on this backend).
    pid = tl.program_id(0)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    sel = tl.load(sel_ptr + tok * TOP_K + RANK)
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
        vals = tl.load(sel_ptr + off)
        # Only a trailing partial chunk holds uninitialised lanes; gating it with
        # a predicate (not a masked load: those mis-distribute counts here) costs
        # a full extra compare+and pass, so it is emitted for that chunk only.
        if NEED_GATE and chunk == NUM_CHUNKS - 1:
            acc += tl.sum(((vals == e) & (off < sel_length)).to(tl.int32), axis=0)
        else:
            acc += tl.sum((vals == e).to(tl.int32), axis=0)
    tl.store(counts_ptr + e, acc.to(tl.float32))


@triton.jit
def _replicate_kernel(
    counts_ptr,
    replica_ptr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    # One program tiles the small counter vector into a (BLOCK_TOKENS, BLOCK_E)
    # block.  Broadcasting a *loaded* 1-D vector inside the contribution tile
    # costs ~0.12 ns/lane (~5x the whole rest of that kernel) on this backend,
    # while multiplying by a *loaded 2-D tile* runs at full speed.  The block is
    # small (tens of KB), so every contribution program re-reads it from L2.
    e = tl.arange(0, BLOCK_E)
    r = tl.arange(0, BLOCK_TOKENS)
    # Padded expert lanes wrap onto real counters: their probability lanes are
    # zero, so the product contributes nothing (a separate clamp would clash
    # with the mask-row clamp during legalisation).
    counts = tl.load(counts_ptr + (e % NUM_EXPERTS))
    tl.store(replica_ptr + r[:, None] * BLOCK_E + e[None, :], counts[None, :])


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
):
    pid = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    tok = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    in_range = tok < num_tokens
    if HAS_MASK:
        tok_clamped = tl.minimum(tok, num_tokens - 1)
        mask_values = tl.load(mask_ptr + tok_clamped)
        valid = in_range & (mask_values != 0)
    else:
        valid = in_range
    # The launch grid covers the whole FINAL_BLOCK-padded contribution buffer,
    # so rows past the last token keep streaming the (slack-padded) logits copy
    # and store an explicit zero; that removes the host-side zero-fill of the
    # contribution buffer.  The affine address below stays in bounds because
    # the caller sizes the padded logits buffer to that same row count.
    logits = tl.load(logits_ptr + tok[:, None] * NUM_EXPERTS + e[None, :])
    logits = tl.where(in_range[:, None] & (e[None, :] < NUM_EXPERTS), logits, _NEG_INF)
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
    total = 0.0
    for chunk in range(0, num_chunks):
        off = chunk * BLOCK + tl.arange(0, BLOCK)
        # The buffer is zero-filled past the last token, so no load mask is
        # needed (masked 1-D loads were measured to mis-reduce here).
        values = tl.load(contrib_ptr + off)
        total += tl.sum(values, axis=0)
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
    # Tiles narrower than 64 expert lanes (fewer than 2048 lanes per 32-token
    # tile) are mis-sliced by the XPU3 legalizer across programs: whole rows of
    # the working buffer were measured to turn into -inf. Keep at least 64
    # expert lanes; the padding stays -inf and never contributes.
    block_e = max(64, _next_pow2(num_experts))
    # The contribution pass covers the whole padded buffer so the final
    # reduction never reads uninitialised memory (no host-side zero-fill).
    final_block = max(_FINAL_BLOCK, block_e)
    num_chunks = triton.cdiv(num_tokens, final_block)
    rows_max = max(num_tiles * _BLOCK_TOKENS, num_chunks * final_block)

    # Flat order-preserving keys with the same layout as the logits, plus a
    # slack gap so the trailing tile (which reads past NUM_EXPERTS lanes and
    # past the last token) stays inside the allocation.
    key_grid = triton.cdiv(rows_max * num_experts, _KEY_BLOCK) * _KEY_BLOCK
    keys_len = key_grid + 4 * block_e + _KEY_SLACK
    # The exact fp16/bf16 order fits in 16 bits, so those dtypes (with enough
    # experts to make the extra pass arithmetic worthwhile) use the 16-bit
    # pipeline: half the key bytes and a 31-bit int32 pack instead of an int64
    # one.  Narrow expert counts keep the proven int32/int64 path -- the int32
    # pack was measured to miscompile there.
    key16 = logits.dtype in (torch.float16, torch.bfloat16) and num_experts >= 24
    keys = torch.empty(
        keys_len,
        dtype=torch.uint16 if key16 else torch.int32,
        device=logits.device,
    )
    logits_pad = torch.empty(keys_len, dtype=torch.float32, device=logits.device)
    # Selected indices live in one flat buffer consumed in fixed-width chunks
    # by the histogram.  The rank kernel writes every lane of
    # [0, num_tiles * BLOCK_TOKENS * top_k); the tail beyond that length is
    # gated out in the histogram, so no host-side fill is needed.
    sel_length = num_tiles * _BLOCK_TOKENS * top_k
    sel_chunk = min(_SEL_CHUNK, _next_pow2(sel_length))
    sel_chunks = triton.cdiv(sel_length, sel_chunk)
    sel = torch.empty(
        (sel_chunks * sel_chunk,), dtype=torch.int32, device=logits.device
    )
    # The histogram launches exactly one program per expert (a per-program
    # store costs ~10 us here, so padded lanes must not launch) and the
    # contribution kernel wraps its padded counter lanes onto real experts with
    # a modulo: their probabilities are zero, so the product is zero and no lane
    # ever reads uninitialised memory.
    counts = torch.empty(num_experts, dtype=torch.float32, device=logits.device)
    # Replicating the counters into a (BLOCK_TOKENS, BLOCK_E) block turns the
    # weighted sum into a tile x tile product; worth one extra small launch once
    # the contribution pass covers enough lanes for the broadcast penalty to
    # dominate (measured ~0.12 ns/lane).
    use_repl = rows_max * block_e >= _REPL_MIN_LANES
    replica = (
        torch.empty(_BLOCK_TOKENS * block_e, dtype=torch.float32, device=logits.device)
        if use_repl
        else counts
    )
    contributions = torch.empty(
        num_chunks * final_block, dtype=torch.float32, device=logits.device
    )
    output = torch.empty((), dtype=torch.float32, device=logits.device)

    with torch_device_fn.device(logits.device):
        if key16:
            _key_kernel16[(triton.cdiv(num_tokens * num_experts, _KEY_BLOCK),)](
                logits,
                keys,
                logits_pad,
                num_tokens * num_experts,
                IS_BF16=logits.dtype == torch.bfloat16,
                BLOCK=_KEY_BLOCK,
            )
        else:
            _key_kernel[(triton.cdiv(num_tokens * num_experts, _KEY_BLOCK),)](
                logits,
                keys,
                logits_pad,
                num_tokens * num_experts,
                BLOCK=_KEY_BLOCK,
            )
        rank_kernel = _rank_kernel16 if key16 else _rank_kernel
        mark_kernel = _mark_kernel16 if key16 else _mark_kernel
        for rank in range(top_k):
            rank_kernel[(num_tiles,)](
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
            )
            if rank + 1 < top_k:
                mark_kernel[(num_tiles,)](
                    keys,
                    sel,
                    NUM_EXPERTS=num_experts,
                    RANK=rank,
                    TOP_K=top_k,
                    BLOCK_TOKENS=_BLOCK_TOKENS,
                )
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
            _replicate_kernel[(1,)](
                counts,
                replica,
                NUM_EXPERTS=num_experts,
                BLOCK_TOKENS=_BLOCK_TOKENS,
                BLOCK_E=block_e,
            )
        _contrib_kernel[(num_chunks * (final_block // _BLOCK_TOKENS),)](
            logits_pad,
            replica,
            contributions,
            flat_mask,
            num_tokens,
            NUM_EXPERTS=num_experts,
            BLOCK_TOKENS=_BLOCK_TOKENS,
            BLOCK_E=block_e,
            HAS_MASK=has_mask,
            HAS_REPL=use_repl,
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
