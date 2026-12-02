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
"""Sort-free top-p (nucleus) filter.

Same result as sorting each row ascending (stable), taking the softmax
cumulative sum and masking every position whose cumulative probability is
<= 1 - p (never the last one), but without sorting the vocabulary.

Logits are mapped to order-preserving int32 keys, so "the top-p cut" is a
threshold on keys. The cut key is found by **MSB-first radix select**: each
pass resolves ``BITS`` bits of the key by summing the softmax weight of the
row into ``2**BITS`` buckets and picking the bucket where the cumulative mass
first exceeds the threshold. No arithmetic on the key range is needed, so
nothing can overflow (MetaX Triton miscompiles int64, which rules out range
subdivision).

Passes over the row:

1. stats: row max, softmax denominator (online rescaling) and the OR / AND of
   all keys, i.e. which key bits actually differ across the row;
2. one search pass per group of ``BITS`` bits that contains a differing bit
   (groups where every key agrees are skipped without reading the row; for
   logits that started as bf16 the low 16 bits never differ);
3. one pass for the tie count and weight at the cut key;
4. one in-place write pass.

The expensive cross-thread reductions run once per pass, never per block:
lanes accumulate elementwise and are reduced after the loop. Weights are
``exp2`` against an absolute threshold, so no per-element division remains.

Only reductions, comparisons and scalar loop-carried values are used, so
the kernel avoids the scan, sort, atomic and int64 constructs that are slow
or broken on some Triton backends.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Annotated constexpr so the kernel may read them (Triton forbids plain
# globals). _MIN32 is the 0x80000000 bit pattern, used to flip a key between
# signed-comparison order and MSB-first radix order.
_MIN32: tl.constexpr = -2147483648
_LOG2E: tl.constexpr = 1.4426950408889634


@triton.jit
def _ordered_key(x):
    """Order-preserving int32 key of a float32 value."""
    # -0.0 + 0.0 == +0.0, so both zeros share one key (value semantics).
    bits = (x + 0.0).to(tl.int32, bitcast=True)
    return tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


@triton.jit
def _lshr(x, s: tl.constexpr):
    """Logical right shift of an int32 (Triton's >> is arithmetic)."""
    if s == 0:
        return x
    return ((x >> 1) & 0x7FFFFFFF) >> (s - 1)


@triton.jit
def _bit_or(a, b):
    return a | b


@triton.jit
def _bit_and(a, b):
    return a & b


@triton.jit
def _top_p_mask_kernel(
    logits_ptr,
    p_ptr,
    stride_row,
    vocab_size,
    BLOCK: tl.constexpr,
    PASSES: tl.constexpr,
    LOG2_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = logits_ptr + row.to(tl.int64) * stride_row
    offs = tl.arange(0, BLOCK)
    thr = 1.0 - tl.load(p_ptr + row).to(tl.float32)

    # ---- pass 1: row max, softmax denominator, OR/AND of the magnitude bits.
    m_vec = tl.full([BLOCK], -3.0e38, tl.float32)
    z_vec = tl.zeros([BLOCK], tl.float32)
    or_vec = tl.zeros([BLOCK], tl.int32)
    and_vec = tl.full([BLOCK], 0x7FFFFFFF, tl.int32)
    for start in range(0, vocab_size, BLOCK):
        idx = start + offs
        valid = idx < vocab_size
        x = tl.load(base + idx, mask=valid, other=float("-inf")).to(tl.float32)
        mag = (x + 0.0).to(tl.int32, bitcast=True) & 0x7FFFFFFF
        or_vec = or_vec | tl.where(valid, mag, 0)
        and_vec = and_vec & tl.where(valid, mag, 0x7FFFFFFF)
        new_m = tl.maximum(m_vec, x)
        # exp2 with a pre-scaled argument: no per-element division later.
        z_vec = z_vec * tl.exp2((m_vec - new_m) * _LOG2E) + tl.where(
            valid, tl.exp2((x - new_m) * _LOG2E), 0.0
        )
        m_vec = new_m
    m = tl.max(m_vec, axis=0)
    z = tl.sum(z_vec * tl.exp2((m_vec - m) * _LOG2E), axis=0)
    m_or = tl.reduce(or_vec, 0, _bit_or)
    m_and = tl.reduce(and_vec, 0, _bit_and)
    # Magnitude bits that differ somewhere in the row. The key flips the
    # magnitude bits of negative values, so a constant magnitude group is
    # constant within a sign, whichever sign the search has settled on.
    differ = m_or ^ m_and
    # Absolute threshold on exp2 weights: sum(w[key <= k]) <= thr * z.
    # Clamped below z so the whole row always exceeds it, which keeps the cut
    # inside the key range (only reachable for p below ~6e-8, which vLLM
    # rejects; valid p <= 1 is unaffected).
    thr_z = tl.minimum(thr * z, z * 0.99999994)

    # ---- pass 2: MSB-first radix select for the smallest radix key u with
    # sum(w[u' <= u]) > thr_z. Two bits per pass: four one-dimensional
    # accumulators, one per bucket, reduced once after the loop.
    prefix = tl.zeros([], tl.int32)  # the bits of u decided so far
    below = tl.zeros([], tl.float32)  # mass of keys below the subtree
    for p_idx in tl.static_range(PASSES):
        # Group 0 holds the sign bit and is always searched. Later groups
        # whose magnitude bits agree across the row are taken without a read.
        if p_idx > 0 and (_lshr(differ, 32 - (p_idx + 1) * 2) & 3) == 0:
            c = _lshr(m_and, 32 - (p_idx + 1) * 2) & 3
            # u's top bit is 1 for positive values; negative values carry
            # the complemented magnitude bits.
            neg = (_lshr(prefix, 2 * p_idx - 1) & 1) == 0
            prefix = (prefix << 2) | tl.where(neg, c ^ 3, c)
        else:
            a0 = tl.zeros([BLOCK], tl.float32)
            a1 = tl.zeros([BLOCK], tl.float32)
            a2 = tl.zeros([BLOCK], tl.float32)
            a3 = tl.zeros([BLOCK], tl.float32)
            for start in range(0, vocab_size, BLOCK):
                idx = start + offs
                valid = idx < vocab_size
                x = tl.load(base + idx, mask=valid, other=float("-inf")).to(tl.float32)
                u = _ordered_key(x) ^ _MIN32
                if p_idx > 0:
                    valid = valid & (_lshr(u, 32 - p_idx * 2) == prefix)
                w = tl.where(valid, tl.exp2((x - m) * _LOG2E), 0.0)
                bucket = _lshr(u, 32 - (p_idx + 1) * 2) & 3
                a0 += tl.where(bucket == 0, w, 0.0)
                a1 += tl.where(bucket == 1, w, 0.0)
                a2 += tl.where(bucket == 2, w, 0.0)
                a3 += tl.where(bucket == 3, w, 0.0)
            s0 = tl.sum(a0, axis=0)
            s1 = tl.sum(a1, axis=0)
            s2 = tl.sum(a2, axis=0)
            c0 = below + s0
            c1 = c0 + s1
            c2 = c1 + s2
            first = tl.where(
                c0 > thr_z, 0, tl.where(c1 > thr_z, 1, tl.where(c2 > thr_z, 2, 3))
            )
            below += (
                tl.where(first > 0, s0, 0.0)
                + tl.where(first > 1, s1, 0.0)
                + tl.where(first > 2, s2, 0.0)
            )
            prefix = (prefix << 2) | first
    kstar = prefix ^ _MIN32

    # ---- pass 3: tie count and weight at the cut key.
    n_vec = tl.zeros([BLOCK], tl.int32)
    w_vec = tl.zeros([BLOCK], tl.float32)
    for start in range(0, vocab_size, BLOCK):
        idx = start + offs
        valid = idx < vocab_size
        x = tl.load(base + idx, mask=valid, other=float("-inf")).to(tl.float32)
        eq = valid & ((_ordered_key(x) ^ _MIN32) == prefix)
        n_vec += eq.to(tl.int32)
        w_vec = tl.maximum(w_vec, tl.where(eq, tl.exp2((x - m) * _LOG2E), 0.0))
    n_eq = tl.sum(n_vec, axis=0)
    w_one = tl.max(w_vec, axis=0)  # all ties share one value, hence one weight

    # Ties dropped: the largest r < n_eq with below + r * w_one <= thr_z.
    r_f = tl.where(w_one > 0.0, (thr_z - below) / w_one, 0.0)
    r_f = tl.minimum(tl.maximum(r_f, 0.0), (n_eq - 1).to(tl.float32))
    r = r_f.to(tl.int32)

    # ---- pass 4: write -inf over dropped logits in place. Every block is
    # stored whole (kept values rewritten unchanged): a masked scatter store
    # is ~8x slower than a dense store on MetaX.
    neg_inf = tl.full([BLOCK], float("-inf"), tl.float32)
    carry = tl.zeros([], tl.int32)
    for start in range(0, vocab_size, BLOCK):
        idx = start + offs
        valid = idx < vocab_size
        x = tl.load(base + idx, mask=valid, other=float("-inf")).to(tl.float32)
        key = _ordered_key(x)
        drop = key < kstar
        if carry < r:
            eq = valid & (key == kstar)
            cnt = tl.sum(eq.to(tl.int32), axis=0)
            need = r - carry
            if need >= cnt:
                drop = drop | eq
            else:
                # Smallest j with count(eq & offs < j) >= need, by bisection
                # on the block (no scan primitive needed).
                jlo = tl.zeros([], tl.int32)
                jhi = tl.zeros([], tl.int32) + BLOCK
                for _ in range(LOG2_BLOCK + 1):
                    jmid = (jlo + jhi) // 2
                    ok = tl.sum((eq & (offs < jmid)).to(tl.int32), axis=0) >= need
                    jhi = tl.where(ok, jmid, jhi)
                    jlo = tl.where(ok, jlo, jmid + 1)
                drop = drop | (eq & (offs < jhi))
            carry += cnt
        out = tl.where(drop, neg_inf, x).to(logits_ptr.dtype.element_ty)
        tl.store(base + idx, out, mask=valid)


def top_p_mask_(
    logits: torch.Tensor,
    p: torch.Tensor,
    block: int = 4096,
    num_warps: int = 8,
    num_stages: int = 2,
) -> torch.Tensor:
    """Apply a top-p filter to ``logits`` [num_rows, vocab] in place.

    ``p`` holds one top-p value per row. Dropped logits become ``-inf``;
    kept logits are unchanged. Returns ``logits``.
    """
    logger.debug("GEMS TOP_P_MASK_")
    assert logits.dim() == 2, f"logits must be 2D, got {logits.dim()}D"
    assert logits.stride(1) == 1, "logits rows must be contiguous"
    assert block > 0 and block & (block - 1) == 0, "block must be a power of 2"
    num_rows, vocab_size = logits.shape
    p = p.to(device=logits.device, dtype=torch.float32).reshape(-1).contiguous()
    assert p.numel() == num_rows, "p must hold one value per row"
    if num_rows == 0:
        return logits
    with torch_device_fn.device(logits.device):
        _top_p_mask_kernel[(num_rows,)](
            logits,
            p,
            logits.stride(0),
            vocab_size,
            BLOCK=block,
            PASSES=16,
            LOG2_BLOCK=block.bit_length() - 1,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return logits
