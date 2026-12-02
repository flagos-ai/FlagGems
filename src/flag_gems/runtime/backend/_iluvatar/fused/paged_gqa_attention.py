# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure Triton + Official FlagTree 0.7.1a2+ (compatible with 0.7.0+) TLE Paged GQA Attention &
`DG-R2-K8V4` KV Cache Engine for Iluvatar CoreX (`ivcore11`).

Architecture & Physical Layout Overview:
  1. `DG-R2-K8V4` Three-Plane Physical Page Layout (`6,272 B/page` for `block_size=16, nkv=2, D=128`):
     - Plane 0 (`K` INT8): `[num_blocks, 16, nkv, D]` (`4,096 B/page`), head-dim contiguous for
       coalesced `[D, 16]` INT8 `Q @ K^T` SME matrix loads.
     - Plane 1 (`V` INT4x2 packed in INT8): `[num_blocks, 16, nkv, D // 2]` (`2,048 B/page`) with
       token-inner stride `(block_stride, 1, 16 * (D // 2), 16)` so all 16 tokens in a page sit
       contiguously along `n16` for conflict-free `P @ V` loads and 2-shift INT4 nibble unpacking.
     - Plane 2 (Packed `BF16x2` Scales): 128B-aligned tail (`128 B/page`) packing `(k_scale, v_scale)`
       into a single `int32` word (`(ks_bf16) | (vs_bf16 << 16)`), halving scale load transactions
       and expanding KV capacity on BI-V150 to `1,562,416` tokens.
  2. 1-Warp Pure-TLE Split-KV Decode (`paged_gqa_decode_split_kv_tle_kernel`):
     Runs at `num_warps=1` (`<= 128 VGPRs`, 2 waves/SIMD across 64 SIMDs), streaming 2 pages
     (`step_tok = 32`) per iteration with INT8 `Q @ K^T` + BF16 `P @ V_lo` / `P @ V_hi` SME dots
     and `tle.insert_tile`, paired with `paged_gqa_splitk_merge_quant_tle_kernel` to fuse Split-K
     LSE reduction directly with `o_proj` input INT8 quantization.
  3. Two-Stage Dual-SME Prefill / Mixed Attention:
     - Short-context / `BF16` path (`paged_gqa_stage1_gather_kv_kernel` +
       `paged_gqa_stage2_colmajor_sme_tle_kernel`, `use_sme=39`): gathers & dequantizes paged
       `K8V4`/`K8V8` into contiguous BF16 scratch `[slots * NKV, KV_STRIDE, D]`, then runs
       Col-Major `ChainDot` (`S^T = K @ Q^T`, `O^T = V^T @ P^T`) with Longest-Processing-Time
       (LPT) reverse causal CTA scheduling and `O(1)` `prefill_seq_idx` (`SEQ_HINT`) lookup.
     - Long-context (`eff_seq_len >= 2560, m_eff >= 2560`) Hybrid `INT8 K @ Q^T + BF16 V^T @ P^T`
       `num_stages=2` (`use_sme=7`) pipeline (`paged_gqa_prequant_q_kscale_kernel` +
       `paged_gqa_stage1_gather_hybrid_kv_kernel` +
       `paged_gqa_stage2_hybrid_colmajor_sme_kernel`) with LinearLayout `ChainDotKRotate`
       (`kRotate=1`) register pass-through and lossless Attention Sink (`tokens 0..63`) isolation.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._iluvatar.ops.gemm_heuristic import (
    FastKernelLauncher,
    int_align_spec,
    mixed_compact_enabled,
    select_decode_splits,
    select_mixed_decode_splits,
)
from flag_gems.utils.quant_precondition import (
    _alloc_q_and_s,
    _clamp_f32,
    _rint_f32,
    quant_input,
)

RCP_LN2 = 1.4426950408889634
_SUPPORTED_HEAD_DIMS = (64, 128, 256)
_BF16_ONE_PACKED_I32 = 0x3F803F80
_TWO_STAGE_MAX_SLOTS = 4
_TWO_STAGE_KV_SCRATCH: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = (
    {}
)
_TWO_STAGE_HYBRID_Q_SCRATCH: dict[
    tuple[int, int, int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}
_SPLIT_KV_SCRATCH: dict[
    tuple[Any, ...], tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]
] = {}
_SPLIT_KV_SCRATCH_RETIRED: list[Any] = []
_cuda_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_is_capturing_fn = getattr(
    torch._C, "_cuda_isCurrentStreamCapturing", torch.cuda.is_current_stream_capturing
)


def _next_pow2(x: int) -> int:
    """Return the smallest power of two >= `x` (minimum 1)."""
    return 1 if x <= 1 else 1 << (x - 1).bit_length()


def compute_bf16x2_page_tail_bytes(block_size: int, num_kv_heads: int) -> int:
    """Compute the 128-byte aligned per-page tail size for packed `BF16x2` `(k_scale, v_scale)` words."""
    return ((int(block_size) * int(num_kv_heads) * 4 + 127) // 128) * 128


def compute_k8v4_page_bytes(block_size: int, num_kv_heads: int, head_dim: int) -> int:
    """Compute total bytes per physical `DG-R2-K8V4` page (INT8 K + packed INT4 V + BF16x2 scale tail)."""
    return 3 * int(block_size) * int(num_kv_heads) * (
        int(head_dim) // 2
    ) + compute_bf16x2_page_tail_bytes(block_size, num_kv_heads)


def _carve_bf16x2_tail_views(
    kv_cache: torch.Tensor, num_blocks: int, block_size: int, nkv: int, data_bytes: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Carve zero-copy `(k_scale, v_scale, packed_i32)` views from the 128B-aligned KV scale tail.

    Falls back to standalone FP32 scale tensors when `kv_cache` storage lacks tail capacity.
    """
    raw = kv_cache.untyped_storage()
    tail_bytes = compute_bf16x2_page_tail_bytes(block_size, nkv)
    if (
        block_size % 16 == 0
        and int(kv_cache.storage_offset()) == 0
        and raw.nbytes() >= data_bytes + num_blocks * tail_bytes
    ):
        dev = kv_cache.device
        base_i32 = torch.tensor([], dtype=torch.int32, device=dev).set_(raw)
        base_bf16 = torch.tensor([], dtype=torch.bfloat16, device=dev).set_(raw)
        # Pack `(k_scale_bf16, v_scale_bf16)` into one int32 word initialized to `(1.0, 1.0)`.
        packed_i32 = torch.as_strided(
            base_i32,
            size=(num_blocks, block_size, nkv),
            stride=(tail_bytes // 4, nkv, 1),
            storage_offset=data_bytes // 4,
        )
        packed_i32.fill_(_BF16_ONE_PACKED_I32)
        k_scale = torch.as_strided(
            base_bf16,
            size=(num_blocks, block_size, nkv),
            stride=(tail_bytes // 2, nkv * 2, 2),
            storage_offset=data_bytes // 2,
        )
        v_scale = torch.as_strided(
            base_bf16,
            size=(num_blocks, block_size, nkv),
            stride=(tail_bytes // 2, nkv * 2, 2),
            storage_offset=data_bytes // 2 + 1,
        )
        return k_scale, v_scale, packed_i32
    ks = torch.ones(
        (num_blocks, block_size, nkv), dtype=torch.float32, device=kv_cache.device
    )
    return ks, torch.ones_like(ks), None


def carve_k8v4_kv_and_scale_views(
    kv_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Carve `(key_cache, value_cache, k_scale, v_scale, packed_i32)` views from 3-plane INT8 KV buffer.

    Given an outer raw INT8 allocation of shape `(num_blocks, 3, block_size, nkv, head_dim // 2)`
    plus a 128-byte aligned scale tail per block, constructs zero-copy `as_strided` views for:
      - `key_cache`: `int8 [num_blocks, block_size, nkv, head_dim]` (D-contiguous)
      - `value_cache`: `int8 [num_blocks, block_size, nkv, head_dim // 2]` (token-contiguous, `stride[1]=1`)
      - `k_scale`, `v_scale`, and `packed_i32` (`BF16x2` packed `(k_scale, v_scale)` in `int32`).
    """
    num_blocks, _, block_size, nkv, half_hs = kv_cache.shape
    hs = half_hs * 2
    k_bytes, v_bytes = (
        num_blocks * block_size * nkv * hs,
        num_blocks * block_size * nkv * half_hs,
    )
    base_off = int(kv_cache.storage_offset())
    base_i8 = torch.tensor([], dtype=torch.int8, device=kv_cache.device).set_(
        kv_cache.untyped_storage()
    )
    key_cache = torch.as_strided(
        base_i8,
        size=(num_blocks, block_size, nkv, hs),
        stride=(block_size * nkv * hs, nkv * hs, hs, 1),
        storage_offset=base_off,
    )
    value_cache = torch.as_strided(
        base_i8,
        size=(num_blocks, block_size, nkv, half_hs),
        stride=(block_size * nkv * half_hs, 1, block_size * half_hs, block_size),
        storage_offset=base_off + k_bytes,
    )
    ks, vs, ps = _carve_bf16x2_tail_views(
        kv_cache, num_blocks, block_size, nkv, k_bytes + v_bytes
    )
    return key_cache, value_cache, ks, vs, ps


def build_k8v8_tail_scale_views(
    kv_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Carve `BF16x2` scale views from the tail of a 2-plane `K8V8` KV cache buffer."""
    num_blocks, _, block_size, nkv, hs = kv_cache.shape
    return _carve_bf16x2_tail_views(
        kv_cache,
        num_blocks,
        block_size,
        nkv,
        num_blocks * 2 * block_size * nkv * hs * kv_cache.element_size(),
    )


@triton.jit
def _locate_prefill_seq(
    CU,
    NSEQS,
    slot_id,
    CUS: tl.constexpr,
    FILTER: tl.constexpr,
    NO_ZERO_LEN: tl.constexpr,
):
    """Resolve the `slot_id`-th active prefill sequence `(seq, begin, qlen)` from `CU` (`query_start_loc`)."""
    seq, begin, qlen = -1, 0, 0
    if FILTER == 0 and NSEQS == 1:
        b0, b1 = tl.load(CU), tl.load(CU + CUS)
        if (slot_id == 0) & ((b1 - b0) >= 1):
            seq, begin, qlen = 0, b0, b1 - b0
    elif FILTER == 1:
        b_last, b_end = tl.load(CU + (NSEQS - 1) * CUS), tl.load(CU + NSEQS * CUS)
        if (slot_id == 0) & ((b_end - b_last) > 1):
            seq, begin, qlen = NSEQS - 1, b_last, b_end - b_last
        elif (slot_id == 1) & (NSEQS >= 2) & ((b_end - b_last) > 1):
            b_prev = tl.load(CU + (NSEQS - 2) * CUS)
            if (b_last - b_prev) > 1:
                seq, begin, qlen = NSEQS - 2, b_prev, b_last - b_prev
    if seq < 0:
        c0 = tl.load(CU) if (NO_ZERO_LEN and FILTER == 1) else 0
        found, s = 0, NSEQS - 1
        while (s >= 0) & (seq < 0):
            b0 = tl.load(CU + s * CUS)
            ql = tl.load(CU + (s + 1) * CUS) - b0
            if (ql > 1) if FILTER == 1 else (ql >= 1):
                if found == slot_id:
                    seq, begin, qlen = s, b0, ql
                found += 1
            s = (
                (
                    -1
                    if ((seq < 0) & (((b0 - c0) - s) < (slot_id + 1 - found)))
                    else (s - 1)
                )
                if (NO_ZERO_LEN and FILTER == 1)
                else (s - 1)
            )
    return seq, begin, qlen


# `O(1)` Prefill Sequence Resolver (`SEQ_HINT` / `prefill_seq_idx`):
# In Mixed Chunked-Prefill + Decode batches (typically 1 prefill sequence + up to 255 decodes),
# scanning `CU` (`query_start_loc`) inside every Stage-1/Stage-2 CTA wastes scalar memory reads.
# Passing host-known `seq_hint = prefill_seq_idx` resolves `(seq, begin, qlen)` in two `O(1)` loads.
@triton.jit
def _locate_prefill_seq_hint(
    CU,
    NSEQS,
    slot_id,
    seq_hint,
    CUS: tl.constexpr,
    FILTER: tl.constexpr,
    NO_ZERO_LEN: tl.constexpr,
):
    """Fast-path `O(1)` prefill sequence lookup using host `seq_hint`, falling back to `_locate_prefill_seq`."""
    if (slot_id == 0) & (seq_hint >= 0):
        b0 = tl.load(CU + seq_hint * CUS)
        b1 = tl.load(CU + (seq_hint + 1) * CUS)
        return seq_hint, b0, b1 - b0
    return _locate_prefill_seq(CU, NSEQS, slot_id, CUS, FILTER, NO_ZERO_LEN)


# ==============================================================================
# Kernel 1: Fused Optional Per-Head QK-Norm + Q+K RoPE + `DG-R2-K8V4` Cache Write
# ==============================================================================
@triton.jit(do_not_specialize=["rms_eps"])
def reshape_and_cache_k8v4_kernel(
    q_in_ptr,
    q_out_ptr,
    k_in_ptr,
    v_in_ptr,
    positions_ptr,
    cos_sin_ptr,
    slot_mapping_ptr,
    key_cache_ptr,
    value_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    q_norm_ptr,
    k_norm_ptr,
    rms_eps,
    stride_qi_tok,
    stride_qo_tok,
    stride_ki_tok,
    stride_vi_tok,
    stride_cs_pos,
    KC0: tl.constexpr,
    KC1: tl.constexpr,
    KC2: tl.constexpr,
    VC0: tl.constexpr,
    VC1: tl.constexpr,
    VC2: tl.constexpr,
    VC3: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    KS2: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    VS2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_PER_CTA: tl.constexpr,
    KV_PER_CTA: tl.constexpr,
    NUM_Q_GROUPS: tl.constexpr,
    TOTAL_GROUPS: tl.constexpr,
    KV_MODE: tl.constexpr,
    FUSED_ROPE: tl.constexpr,
    PACKED_BF16X2: tl.constexpr,
    USE_DB_LSQ: tl.constexpr,
    APPLY_V_H64: tl.constexpr,
    WIDE_KV: tl.constexpr,
    HAS_QK_NORM: tl.constexpr = False,
):
    """Fused QK-Norm, NeoX RoPE, and paged KV cache writer (`KV_MODE=0`: BF16, `1`: K8V8, `2`: DG-R2-K8V4)."""
    HALF_DIM: tl.constexpr = HEAD_DIM // 2
    pid = tl.program_id(0)
    tok, grp = pid // TOTAL_GROUPS, pid % TOTAL_GROUPS
    d = tl.max_contiguous(tl.multiple_of(tl.arange(0, HALF_DIM), HALF_DIM), HALF_DIM)

    if FUSED_ROPE:
        pos = tl.maximum(tl.load(positions_ptr + tok).to(tl.int64), 0)
        cs_base = cos_sin_ptr + pos * stride_cs_pos + d
        cos, sin = tl.load(cs_base).to(tl.float32), tl.load(cs_base + HALF_DIM).to(
            tl.float32
        )

    if FUSED_ROPE and grp < NUM_Q_GROUPS:
        qh_base = grp * Q_PER_CTA
        qi_tok, qo_tok = (
            q_in_ptr + tok.to(tl.int64) * stride_qi_tok + d,
            q_out_ptr + tok.to(tl.int64) * stride_qo_tok + d,
        )
        if HAS_QK_NORM:
            qi_dtype: tl.constexpr = q_in_ptr.dtype.element_ty
            qw1, qw2 = tl.load(q_norm_ptr + d), tl.load(q_norm_ptr + HALF_DIM + d)
        for i in tl.static_range(0, Q_PER_CTA):
            qh = qh_base + i
            if qh < NUM_Q_HEADS:
                q1, q2 = tl.load(qi_tok + qh * HEAD_DIM).to(tl.float32), tl.load(
                    qi_tok + qh * HEAD_DIM + HALF_DIM
                ).to(tl.float32)
                if HAS_QK_NORM:
                    rrms_q = 1.0 / tl.sqrt(
                        tl.sum(q1 * q1 + q2 * q2, axis=0) * (1.0 / HEAD_DIM) + rms_eps
                    )
                    q1 = ((q1 * rrms_q).to(qi_dtype) * qw1).to(tl.float32)
                    q2 = ((q2 * rrms_q).to(qi_dtype) * qw2).to(tl.float32)
                tl.store(
                    qo_tok + qh * HEAD_DIM,
                    (q1 * cos - q2 * sin).to(q_out_ptr.dtype.element_ty),
                )
                tl.store(
                    qo_tok + qh * HEAD_DIM + HALF_DIM,
                    (q2 * cos + q1 * sin).to(q_out_ptr.dtype.element_ty),
                )
        return

    slot = tl.load(slot_mapping_ptr + tok)
    if slot < 0:
        return
    slot_i = slot.to(tl.int64) if WIDE_KV else slot.to(tl.int32)
    if BLOCK_SIZE == 16:
        blk, slot_in_blk = slot_i >> 4, slot_i & 15
    else:
        blk, slot_in_blk = slot_i // BLOCK_SIZE, slot_i % BLOCK_SIZE

    kvh_base = (grp - NUM_Q_GROUPS) * KV_PER_CTA
    ki_tok, vi_tok = (
        k_in_ptr + tok.to(tl.int64) * stride_ki_tok + d,
        v_in_ptr + tok.to(tl.int64) * stride_vi_tok + d,
    )
    kc_base = key_cache_ptr + blk * KC0 + slot_in_blk * KC1 + d
    if HAS_QK_NORM:
        ki_dtype: tl.constexpr = k_in_ptr.dtype.element_ty
        kw1, kw2 = tl.load(k_norm_ptr + d), tl.load(k_norm_ptr + HALF_DIM + d)

    for i in tl.static_range(0, KV_PER_CTA):
        kvh = kvh_base + i
        if kvh < NUM_KV_HEADS:
            k1, k2 = tl.load(ki_tok + kvh * HEAD_DIM).to(tl.float32), tl.load(
                ki_tok + kvh * HEAD_DIM + HALF_DIM
            ).to(tl.float32)
            if HAS_QK_NORM:
                rrms_k = 1.0 / tl.sqrt(
                    tl.sum(k1 * k1 + k2 * k2, axis=0) * (1.0 / HEAD_DIM) + rms_eps
                )
                k1 = ((k1 * rrms_k).to(ki_dtype) * kw1).to(tl.float32)
                k2 = ((k2 * rrms_k).to(ki_dtype) * kw2).to(tl.float32)
            v1, v2 = tl.load(vi_tok + kvh * HEAD_DIM).to(tl.float32), tl.load(
                vi_tok + kvh * HEAD_DIM + HALF_DIM
            ).to(tl.float32)
            if FUSED_ROPE:
                ok1, ok2 = (k1 * cos - k2 * sin).to(tl.bfloat16).to(tl.float32), (
                    k2 * cos + k1 * sin
                ).to(tl.bfloat16).to(tl.float32)
            else:
                ok1, ok2 = k1, k2

            if APPLY_V_H64 and HALF_DIM == 64:
                for _vh in tl.static_range(0, 2):
                    vx = tl.reshape(v1 if _vh == 0 else v2, (1, 32, 2))
                    for _ in tl.static_range(6):
                        va, vb = tl.split(vx)
                        vx = tl.reshape(
                            tl.permute(tl.join(va + vb, va - vb), (0, 2, 1)), (1, 32, 2)
                        )
                    vx_out = tl.reshape(vx, (64,)) * 0.125
                    if _vh == 0:
                        v1 = vx_out
                    else:
                        v2 = vx_out

            if KV_MODE == 0:
                vc_base = value_cache_ptr + blk * VC0 + slot_in_blk * VC1 + kvh * VC2
                tl.store(kc_base + kvh * KC2, ok1.to(key_cache_ptr.dtype.element_ty))
                tl.store(
                    kc_base + kvh * KC2 + HALF_DIM,
                    ok2.to(key_cache_ptr.dtype.element_ty),
                )
                tl.store(vc_base + d * VC3, v1.to(value_cache_ptr.dtype.element_ty))
                tl.store(
                    vc_base + (d + HALF_DIM) * VC3,
                    v2.to(value_cache_ptr.dtype.element_ty),
                )
            else:
                k_amax = tl.maximum(
                    tl.max(tl.abs(ok1), axis=0), tl.max(tl.abs(ok2), axis=0)
                )
                ks0 = tl.maximum(k_amax * (1.0 / 127.0), 1e-6)
                kt0_1, kt0_2 = ok1 * (1.0 / ks0), ok2 * (1.0 / ks0)
                kq1 = tl.clamp(
                    tl.where(kt0_1 >= 0.0, kt0_1 + 0.5, kt0_1 - 0.5), -128.0, 127.0
                ).to(tl.int8)
                kq2 = tl.clamp(
                    tl.where(kt0_2 >= 0.0, kt0_2 + 0.5, kt0_2 - 0.5), -128.0, 127.0
                ).to(tl.int8)
                if USE_DB_LSQ:
                    ks_floor = tl.maximum(k_amax * (1.0 / 127.49), 1e-6)
                    kqf0_1, kqf0_2 = kq1.to(tl.float32), kq2.to(tl.float32)
                    kxq0 = tl.sum(ok1 * kqf0_1 + ok2 * kqf0_2, axis=0)
                    kqq0 = tl.sum(kqf0_1 * kqf0_1 + kqf0_2 * kqf0_2, axis=0)
                    ks_ls = tl.where(kqq0 > 0.0, tl.maximum(kxq0 / kqq0, 1e-6), ks0)
                    ks_ce = tl.maximum(ks_ls.to(tl.bfloat16).to(tl.float32), 1e-6)
                    ku_ce = ks_ce.to(tl.int32, bitcast=True)
                    ku_lo_raw = tl.maximum(ku_ce - 65536, 8388608)
                    ku_lo = tl.where(
                        ku_lo_raw.to(tl.float32, bitcast=True) >= ks_floor,
                        ku_lo_raw,
                        ku_ce,
                    )
                    ks_lo, ku_hi = ku_lo.to(tl.float32, bitcast=True), ku_ce + 65536
                    ks_hi = ku_hi.to(tl.float32, bitcast=True)
                    k_scale, ks_u32, k_phi = (
                        ks_ce,
                        ku_ce,
                        ks_ce * (ks_ce * kqq0 - 2.0 * kxq0),
                    )
                    for _kc in tl.static_range(0, 3):
                        sc_c = ks_ce if _kc == 0 else (ks_lo if _kc == 1 else ks_hi)
                        uc_c = ku_ce if _kc == 0 else (ku_lo if _kc == 1 else ku_hi)
                        inv_c = 1.0 / tl.maximum(sc_c, ks_floor)
                        tc1, tc2 = ok1 * inv_c, ok2 * inv_c
                        qc1 = tl.clamp(
                            tl.where(tc1 >= 0.0, tc1 + 0.5, tc1 - 0.5), -128.0, 127.0
                        ).to(tl.int8)
                        qc2 = tl.clamp(
                            tl.where(tc2 >= 0.0, tc2 + 0.5, tc2 - 0.5), -128.0, 127.0
                        ).to(tl.int8)
                        qfc1, qfc2 = qc1.to(tl.float32), qc2.to(tl.float32)
                        xqc, qqc = tl.sum(ok1 * qfc1 + ok2 * qfc2, axis=0), tl.sum(
                            qfc1 * qfc1 + qfc2 * qfc2, axis=0
                        )
                        phi_c = sc_c * (sc_c * qqc - 2.0 * xqc)
                        win = phi_c < k_phi
                        kq1, kq2 = tl.where(win, qc1, kq1), tl.where(win, qc2, kq2)
                        k_scale, ks_u32, k_phi = (
                            tl.where(win, sc_c, k_scale),
                            tl.where(win, uc_c, ks_u32),
                            tl.minimum(k_phi, phi_c),
                        )
                else:
                    k_scale = ks0
                    ks_u32 = (
                        ks0.to(tl.bfloat16).to(tl.float32).to(tl.int32, bitcast=True)
                    )

                tl.store(kc_base + kvh * KC2, kq1)
                tl.store(kc_base + kvh * KC2 + HALF_DIM, kq2)

                if KV_MODE == 2:
                    v_amax = tl.maximum(
                        tl.max(tl.abs(v1), axis=0), tl.max(tl.abs(v2), axis=0)
                    )
                    if USE_DB_LSQ:
                        safe_vv = tl.maximum(tl.sum(v1 * v1 + v2 * v2, axis=0), 1e-12)
                        vs0 = tl.maximum(v_amax * (0.94 / 7.25), 1e-6)
                        vt0_1, vt0_2 = v1 * (1.0 / vs0), v2 * (1.0 / vs0)
                        vq0_1 = tl.clamp(
                            tl.where(vt0_1 >= 0.0, vt0_1 + 0.5, vt0_1 - 0.5), -8.0, 7.0
                        ).to(tl.int8)
                        vq0_2 = tl.clamp(
                            tl.where(vt0_2 >= 0.0, vt0_2 + 0.5, vt0_2 - 0.5), -8.0, 7.0
                        ).to(tl.int8)
                        vqf0_1, vqf0_2 = vq0_1.to(tl.float32), vq0_2.to(tl.float32)
                        vxq0, vqq0 = tl.sum(v1 * vqf0_1 + v2 * vqf0_2, axis=0), tl.sum(
                            vqf0_1 * vqf0_1 + vqf0_2 * vqf0_2, axis=0
                        )
                        vs1 = tl.where(vqq0 > 0.0, tl.maximum(vxq0 / vqq0, 1e-6), vs0)
                        vt1_1, vt1_2 = v1 * (1.0 / vs1), v2 * (1.0 / vs1)
                        vq1 = tl.clamp(
                            tl.where(vt1_1 >= 0.0, vt1_1 + 0.5, vt1_1 - 0.5), -8.0, 7.0
                        ).to(tl.int8)
                        vq2 = tl.clamp(
                            tl.where(vt1_2 >= 0.0, vt1_2 + 0.5, vt1_2 - 0.5), -8.0, 7.0
                        ).to(tl.int8)
                        vqf1_1, vqf1_2 = vq1.to(tl.float32), vq2.to(tl.float32)
                        vxq1, vqq1 = tl.sum(v1 * vqf1_1 + v2 * vqf1_2, axis=0), tl.sum(
                            vqf1_1 * vqf1_1 + vqf1_2 * vqf1_2, axis=0
                        )
                        vs_ls = tl.where(vqq1 > 0.0, tl.maximum(vxq1 / vqq1, 1e-6), vs1)
                        eff_qq1 = 0.75 * vqq1 + 0.25 * (vxq1 * vxq1 / safe_vv)
                        vs_tgt = tl.where(
                            vqq1 > 0.0,
                            vs_ls
                            * tl.clamp(vqq1 / tl.maximum(eff_qq1, 1e-12), 1.0, 1.025),
                            vs1,
                        )
                        vs_ce = tl.maximum(vs_tgt.to(tl.bfloat16).to(tl.float32), 1e-6)
                        vu_ce = vs_ce.to(tl.int32, bitcast=True)
                        vu_lo, vu_hi = tl.maximum(vu_ce - 65536, 8388608), vu_ce + 65536
                        vs_lo, vs_hi = vu_lo.to(tl.float32, bitcast=True), vu_hi.to(
                            tl.float32, bitcast=True
                        )
                        v_scale, vs_u32, v_phi = (
                            vs_ce,
                            vu_ce,
                            vs_ce * (vs_ce * eff_qq1 - 2.0 * vxq1),
                        )
                        for _vc in tl.static_range(0, 3):
                            sc_c = vs_ce if _vc == 0 else (vs_lo if _vc == 1 else vs_hi)
                            uc_c = vu_ce if _vc == 0 else (vu_lo if _vc == 1 else vu_hi)
                            tc1, tc2 = v1 * (1.0 / sc_c), v2 * (1.0 / sc_c)
                            qc1 = tl.clamp(
                                tl.where(tc1 >= 0.0, tc1 + 0.5, tc1 - 0.5), -8.0, 7.0
                            ).to(tl.int8)
                            qc2 = tl.clamp(
                                tl.where(tc2 >= 0.0, tc2 + 0.5, tc2 - 0.5), -8.0, 7.0
                            ).to(tl.int8)
                            qfc1, qfc2 = qc1.to(tl.float32), qc2.to(tl.float32)
                            xqc, qqc = tl.sum(v1 * qfc1 + v2 * qfc2, axis=0), tl.sum(
                                qfc1 * qfc1 + qfc2 * qfc2, axis=0
                            )
                            phi_c = sc_c * (
                                sc_c * (0.75 * qqc + 0.25 * (xqc * xqc / safe_vv))
                                - 2.0 * xqc
                            )
                            win = phi_c < v_phi
                            vq1, vq2 = tl.where(win, qc1, vq1), tl.where(win, qc2, vq2)
                            v_scale, vs_u32, v_phi = (
                                tl.where(win, sc_c, v_scale),
                                tl.where(win, uc_c, vs_u32),
                                tl.minimum(v_phi, phi_c),
                            )
                    else:
                        v_scale = tl.maximum(v_amax * (1.0 / 7.0), 1e-6)
                        vs_u32 = (
                            v_scale.to(tl.bfloat16)
                            .to(tl.float32)
                            .to(tl.int32, bitcast=True)
                        )
                        vt1, vt2 = v1 * (1.0 / v_scale), v2 * (1.0 / v_scale)
                        vq1 = tl.clamp(
                            tl.where(vt1 >= 0.0, vt1 + 0.5, vt1 - 0.5), -8.0, 7.0
                        ).to(tl.int8)
                        vq2 = tl.clamp(
                            tl.where(vt2 >= 0.0, vt2 + 0.5, vt2 - 0.5), -8.0, 7.0
                        ).to(tl.int8)
                    tl.store(
                        value_cache_ptr
                        + blk * VC0
                        + slot_in_blk * VC1
                        + kvh * VC2
                        + d * VC3,
                        ((vq1 & 0x0F) | (vq2 << 4)).to(tl.int8),
                    )
                else:
                    v_amax = tl.maximum(
                        tl.max(tl.abs(v1), axis=0), tl.max(tl.abs(v2), axis=0)
                    )
                    v_scale = tl.maximum(v_amax * (1.0 / 127.0), 1e-6)
                    vs_u32 = (
                        v_scale.to(tl.bfloat16)
                        .to(tl.float32)
                        .to(tl.int32, bitcast=True)
                    )
                    vt1, vt2 = v1 * (1.0 / v_scale), v2 * (1.0 / v_scale)
                    vq1 = tl.clamp(
                        tl.where(vt1 >= 0.0, vt1 + 0.5, vt1 - 0.5), -128.0, 127.0
                    ).to(tl.int8)
                    vq2 = tl.clamp(
                        tl.where(vt2 >= 0.0, vt2 + 0.5, vt2 - 0.5), -128.0, 127.0
                    ).to(tl.int8)
                    vc_base = (
                        value_cache_ptr + blk * VC0 + slot_in_blk * VC1 + kvh * VC2
                    )
                    tl.store(vc_base + d * VC3, vq1)
                    tl.store(vc_base + (d + HALF_DIM) * VC3, vq2)

                ks_off = blk * KS0 + slot_in_blk * KS1 + kvh * KS2
                if PACKED_BF16X2:
                    tl.store(
                        k_scale_ptr + ks_off,
                        ((ks_u32 >> 16) & 0xFFFF) | (vs_u32 & (-65536)),
                    )
                else:
                    tl.store(k_scale_ptr + ks_off, k_scale)
                    tl.store(
                        v_scale_ptr + blk * VS0 + slot_in_blk * VS1 + kvh * VS2, v_scale
                    )


# ==============================================================================
# Kernel 2: 1-Warp Pure-TLE Split-KV Decode (`USE_K8V4: tl.constexpr`)
#   - Uses `num_warps=1` (Wave64) keeping register footprint <= 128 VGPRs (2 waves/SIMD).
#   - Quantizes `Q` online to INT8 for `Q @ K^T` INT32 SME dot, unrolls 2 physical pages
#     (`step_tok = 32`) per loop in `K8V4` mode, unpacks signed INT4 `V` halves via arithmetic
#     shifts (`(v << 4) >> 4` and `v >> 4`), and merges `[acc_lo, acc_hi]` via `tle.insert_tile`.
# ==============================================================================
@triton.jit
def paged_gqa_decode_split_kv_tle_kernel(
    Q,
    K,
    V,
    CU,
    LEN,
    BT,
    KS,
    VS,
    OUT,
    PA,
    PM,
    PL,
    NSEQS,
    TOTAL_Q,
    SM_SCALE_LOG2E,
    QS: tl.constexpr,
    QH: tl.constexpr,
    QD: tl.constexpr,
    CUS: tl.constexpr,
    LS: tl.constexpr,
    BTS: tl.constexpr,
    BTC: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    K3: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    V2: tl.constexpr,
    V3: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    T2: tl.constexpr,
    NKV: tl.constexpr,
    GQA: tl.constexpr,
    PADDED_GQA: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    SPLITS: tl.constexpr,
    USE_K8V4: tl.constexpr,
    INT8_KV: tl.constexpr,
    FLAGS: tl.constexpr,
):
    """1-warp TLE Split-KV paged GQA decode kernel supporting `DG-R2-K8V4`, `K8V8`, and `BF16` caches."""
    FILTER: tl.constexpr = FLAGS & 7
    SEQ_SCRATCH: tl.constexpr = (FLAGS & 64) != 0
    WIDE_KV: tl.constexpr = (FLAGS & 128) != 0
    ADAPTIVE_SPLITS: tl.constexpr = (FLAGS & 256) != 0
    PACKED_BF16X2_SCALE: tl.constexpr = (FLAGS & 2048) != 0
    FILTER_DECODE_ONLY: tl.constexpr = (FLAGS & 8192) != 0
    MAX_Q_GT_1: tl.constexpr = (FLAGS & 16384) != 0
    DB_LSQ_Q: tl.constexpr = (FLAGS & 32768) != 0
    NHEADS: tl.constexpr = NKV * GQA
    D_HALF: tl.constexpr = D // 2
    qrows: tl.constexpr = M // PADDED_GQA
    step_tok: tl.constexpr = 32 if USE_K8V4 else 16

    sh, qb, sp = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    kh, seq = sh % NKV, sh // NKV

    if FILTER_DECODE_ONLY or FILTER == 2:
        if qb != 0:
            return
        q_start, q_end = tl.load(CU + seq * CUS).to(tl.int64), tl.load(
            CU + (seq + 1) * CUS
        ).to(tl.int64)
        if (q_end - q_start) != 1:
            return
        q_tok_idx, r = q_start, tl.arange(0, M)
        h, length = kh * GQA + (r % PADDED_GQA), tl.load(LEN + seq * LS)
        valid_dec, effective_splits = (r < GQA) & (q_tok_idx < TOTAL_Q), SPLITS
        if ADAPTIVE_SPLITS and SPLITS >= 8 and (not USE_K8V4):
            effective_splits = tl.where(
                (length <= 6144) & (NSEQS >= 48),
                4,
                tl.where((length <= 10240) & (NSEQS >= 32), 8, SPLITS),
            )
            if sp >= effective_splits:
                nix = (
                    (seq * SPLITS + sp) * NHEADS + h
                    if SEQ_SCRATCH
                    else ((q_tok_idx + r // PADDED_GQA) * SPLITS + sp) * NHEADS + h
                )
                tl.store(PM + nix, -float("inf"), valid_dec)
                tl.store(PL + nix, 0.0, valid_dec)
                return
        run_kv = True
    else:
        r = tl.arange(0, M)
        qi, gqa_lane = qb * qrows + r // PADDED_GQA, r % PADDED_GQA
        h = kh * GQA + gqa_lane
        begin = tl.load(CU + seq * CUS)
        qlen, length, qblock = (
            tl.load(CU + (seq + 1) * CUS) - begin,
            tl.load(LEN + seq * LS),
            qb * qrows,
        )
        selected, effective_splits = True, SPLITS
        if ADAPTIVE_SPLITS and SPLITS >= 8 and FILTER == 0 and (not USE_K8V4):
            live_decode = tl.load(CU + NSEQS * CUS)
            effective_splits = tl.where(
                (length <= 6144) & (live_decode >= 48),
                4,
                tl.where((length <= 10240) & (live_decode >= 32), 8, SPLITS),
            )
            if selected & (qblock < qlen) & (sp >= effective_splits):
                nv0 = (
                    (qi < qlen) & (begin + qi < TOTAL_Q)
                    if PADDED_GQA == GQA
                    else (gqa_lane < GQA) & (qi < qlen) & (begin + qi < TOTAL_Q)
                )
                nix = (
                    (seq * SPLITS + sp) * NHEADS + h
                    if SEQ_SCRATCH
                    else ((begin + qi) * SPLITS + sp) * NHEADS + h
                )
                tl.store(PM + nix, -float("inf"), nv0)
                tl.store(PL + nix, 0.0, nv0)
            selected = selected & (sp < effective_splits)
        run_kv = (qblock < qlen) & selected

    if not run_kv:
        return
    valid = (
        valid_dec
        if (FILTER_DECODE_ONLY or FILTER == 2)
        else (
            (qi < qlen) & (begin + qi < TOTAL_Q)
            if PADDED_GQA == GQA
            else (gqa_lane < GQA) & (qi < qlen) & (begin + qi < TOTAL_Q)
        )
    )

    tiles = tl.cdiv(length, step_tok)
    if ADAPTIVE_SPLITS and SPLITS >= 8 and USE_K8V4:
        per = tl.maximum(8, tl.cdiv(tiles, SPLITS))
    elif (
        ADAPTIVE_SPLITS
        and SPLITS >= 8
        and (FILTER == 0 or FILTER == 2 or FILTER_DECODE_ONLY)
    ):
        per = tl.where(
            effective_splits == 4,
            tl.cdiv(tiles, 4),
            tl.where(effective_splits == 8, tl.cdiv(tiles, 8), tl.cdiv(tiles, SPLITS)),
        )
    else:
        per = tl.cdiv(tiles, SPLITS)
    lo, end = sp * per * step_tok, tl.minimum(length, (sp + 1) * per * step_tok)
    if not (FILTER_DECODE_ONLY or FILTER == 2):
        end = tl.minimum(end, length - qlen + tl.minimum(qblock + qrows, qlen))
    if ADAPTIVE_SPLITS and SPLITS >= 8 and USE_K8V4 and (lo >= end):
        if SPLITS > 1:
            stx_e = (
                ((seq * SPLITS + sp) * NHEADS + h)
                if SEQ_SCRATCH
                else (
                    (((q_tok_idx + r // PADDED_GQA) * SPLITS + sp) * NHEADS + h)
                    if (FILTER_DECODE_ONLY or FILTER == 2)
                    else (((begin + qi) * SPLITS + sp) * NHEADS + h)
                )
            )
            tl.store(PM + stx_e, -float("inf"), valid)
            tl.store(PL + stx_e, 0.0, valid)
        return
    last_page = tl.maximum(0, (end - 1) >> 4)

    mx = tl.where(valid, -float("inf"), 0.0)
    den, acc_lo, acc_hi = (
        tl.zeros((M,), tl.float32),
        tl.zeros((M, D_HALF), tl.float32),
        tl.zeros((M, D_HALF), tl.float32),
    )
    bt_seq_ptr = BT + seq * BTS

    d, d_half, n16 = tl.arange(0, D), tl.arange(0, D_HALF), tl.arange(0, 16)
    q_off = (
        q_tok_idx * QS
        if (FILTER_DECODE_ONLY or FILTER == 2)
        else (begin + qi[:, None]) * QS
    )
    q_f32 = tl.load(
        Q + q_off + h[:, None] * QH + d[None, :] * QD, valid[:, None], 0
    ).to(tl.float32)

    if USE_K8V4:
        c4 = tl.full((), 4, tl.int8)
        q_amax = tl.maximum(tl.max(tl.abs(q_f32), 1), 1e-8)
        q_scaled = q_f32 * (127.0 / q_amax)[:, None]
        q_dot = tl.where(q_scaled >= 0.0, q_scaled + 0.5, q_scaled - 0.5).to(tl.int8)
        if DB_LSQ_Q:
            qf = q_dot.to(tl.float32)
            q_scale = (
                tl.sum(q_f32 * qf, 1) / tl.maximum(tl.sum(qf * qf, 1), 1e-8)
            ) * SM_SCALE_LOG2E
        else:
            q_scale = (q_amax * (1.0 / 127.0)) * SM_SCALE_LOG2E

        k_base = K + n16[None, :] * K1 + kh * K2 + d[:, None] * K3
        v_base = V + n16[:, None] * V1 + kh * V2 + d_half[None, :] * V3
        ks_base = KS + n16 * S1 + kh * S2
        if not PACKED_BF16X2_SCALE:
            vs_base = VS + n16 * T1 + kh * T2
        has_multi_q: tl.constexpr = (
            not (FILTER_DECODE_ONLY or FILTER == 2)
        ) and MAX_Q_GT_1
        lim = tl.minimum(end - 1, length - qlen + qi)[:, None] if has_multi_q else None

        # Single unified 32-token loop (`<= 122 VGPRs`, 2 waves/SIMD) overlapping `v0` before `k1`,
        # `v1` before `v0` MMA, and fusing `s0`/`s1` softmax max+sum reductions.
        for start in range(lo, end, step_tok):
            base_page = start >> 4
            p0, p1 = tl.load(bt_seq_ptr + base_page * BTC), tl.load(
                bt_seq_ptr + tl.minimum(base_page + 1, last_page) * BTC
            )
            if WIDE_KV:
                p0, p1 = p0.to(tl.int64), p1.to(tl.int64)

            if PACKED_BF16X2_SCALE:
                ks0_i32 = tl.load(ks_base + p0 * S0)
                ks1_i32 = tl.load(ks_base + p1 * S0)
                k0 = tl.load(k_base + p0 * K0, cache_modifier=".cg")
                s0 = (
                    tl.dot(q_dot, k0, out_dtype=tl.int32).to(tl.float32)
                    * q_scale[:, None]
                ) * ((ks0_i32 << 16).to(tl.float32, bitcast=True)[None, :])
                v0 = tl.load(v_base + p0 * V0, cache_modifier=".cg")
                k1 = tl.load(k_base + p1 * K0, cache_modifier=".cg")
                s1 = (
                    tl.dot(q_dot, k1, out_dtype=tl.int32).to(tl.float32)
                    * q_scale[:, None]
                ) * ((ks1_i32 << 16).to(tl.float32, bitcast=True)[None, :])
            else:
                ks0_raw, vs0 = tl.load(ks_base + p0 * S0).to(tl.float32), tl.load(
                    vs_base + p0 * T0
                ).to(tl.float32)
                ks1_raw, vs1 = tl.load(ks_base + p1 * S0).to(tl.float32), tl.load(
                    vs_base + p1 * T0
                ).to(tl.float32)
                k0 = tl.load(k_base + p0 * K0, cache_modifier=".cg")
                s0 = (
                    tl.dot(q_dot, k0, out_dtype=tl.int32).to(tl.float32)
                    * q_scale[:, None]
                ) * ks0_raw[None, :]
                v0 = tl.load(v_base + p0 * V0, cache_modifier=".cg")
                k1 = tl.load(k_base + p1 * K0, cache_modifier=".cg")
                s1 = (
                    tl.dot(q_dot, k1, out_dtype=tl.int32).to(tl.float32)
                    * q_scale[:, None]
                ) * ks1_raw[None, :]

            if has_multi_q:
                s0 = tl.where((start + n16)[None, :] <= lim, s0, -float("inf"))
                s1 = tl.where((start + 16 + n16)[None, :] <= lim, s1, -float("inf"))
            elif start + 32 > end:
                s0 = tl.where((start + n16)[None, :] < end, s0, -float("inf"))
                s1 = tl.where((start + 16 + n16)[None, :] < end, s1, -float("inf"))

            nm = tl.maximum(mx, tl.max(tl.maximum(s0, s1), 1))
            safe = tl.where(nm == -float("inf"), 0.0, nm) if has_multi_q else nm
            a = tl.exp2(mx - safe)
            pr0 = tl.exp2(s0 - safe[:, None])
            pr1 = tl.exp2(s1 - safe[:, None])
            den = den * a + tl.sum(pr0 + pr1, 1)

            if PACKED_BF16X2_SCALE:
                vs0 = (ks0_i32 & (-65536)).to(tl.float32, bitcast=True)
                vs1 = (ks1_i32 & (-65536)).to(tl.float32, bitcast=True)
            pp0 = (pr0 * vs0[None, :]).to(tl.bfloat16)
            v1 = tl.load(v_base + p1 * V0, cache_modifier=".cg")
            acc_lo = acc_lo * a[:, None] + tl.dot(
                pp0, ((v0 << c4) >> c4).to(tl.bfloat16)
            )
            acc_hi = acc_hi * a[:, None] + tl.dot(pp0, (v0 >> c4).to(tl.bfloat16))

            pp1 = (pr1 * vs1[None, :]).to(tl.bfloat16)
            acc_lo += tl.dot(pp1, ((v1 << c4) >> c4).to(tl.bfloat16))
            acc_hi += tl.dot(pp1, (v1 >> c4).to(tl.bfloat16))
            mx = nm
    elif INT8_KV:
        q_amax = tl.maximum(tl.max(tl.abs(q_f32), 1), 1e-8)
        q_scale, q_scaled = (q_amax * (1.0 / 127.0)) * SM_SCALE_LOG2E, q_f32 * (
            127.0 / q_amax
        )[:, None]
        q_dot = tl.where(q_scaled >= 0.0, q_scaled + 0.5, q_scaled - 0.5).to(tl.int8)
        k_base = K + n16[None, :] * K1 + kh * K2 + d[:, None] * K3
        v_lo_base, v_hi_base = (
            V + n16[:, None] * V1 + kh * V2 + d_half[None, :] * V3,
            V + n16[:, None] * V1 + kh * V2 + (D_HALF + d_half)[None, :] * V3,
        )
        ks_base = KS + n16 * S1 + kh * S2
        if not PACKED_BF16X2_SCALE:
            vs_base = VS + n16 * T1 + kh * T2
        for start in range(lo, end, 16):
            p0 = tl.load(bt_seq_ptr + (start // 16) * BTC)
            if WIDE_KV:
                p0 = p0.to(tl.int64)
            k0 = tl.load(k_base + p0 * K0, cache_modifier=".cg")
            if PACKED_BF16X2_SCALE:
                ks_i32 = tl.load(ks_base + p0 * S0)
                ks0, vs0 = (ks_i32 << 16).to(tl.float32, bitcast=True), (
                    ks_i32 & (-65536)
                ).to(tl.float32, bitcast=True)
            else:
                ks0, vs0 = tl.load(ks_base + p0 * S0).to(tl.float32), tl.load(
                    vs_base + p0 * T0
                ).to(tl.float32)
            s0 = (
                tl.dot(q_dot, k0, out_dtype=tl.int32).to(tl.float32) * q_scale[:, None]
            ) * ks0[None, :]
            s0 = (
                tl.where((start + n16)[None, :] < end, s0, -float("inf"))
                if (FILTER_DECODE_ONLY or FILTER == 2)
                else tl.where(
                    (start + n16)[None, :]
                    <= tl.minimum(end - 1, length - qlen + qi)[:, None],
                    s0,
                    -float("inf"),
                )
            )
            nm = tl.maximum(mx, tl.max(s0, 1))
            safe = tl.where(nm == -float("inf"), 0.0, nm)
            a, pr0 = tl.exp2(mx - safe), tl.exp2(s0 - safe[:, None])
            den = den * a + tl.sum(pr0, 1)
            pp0 = (pr0 * vs0[None, :]).to(tl.bfloat16)
            acc_lo = acc_lo * a[:, None] + tl.dot(
                pp0, tl.load(v_lo_base + p0 * V0, cache_modifier=".cg").to(tl.bfloat16)
            )
            acc_hi = acc_hi * a[:, None] + tl.dot(
                pp0, tl.load(v_hi_base + p0 * V0, cache_modifier=".cg").to(tl.bfloat16)
            )
            mx = nm
    else:
        q_bf16 = (q_f32 * SM_SCALE_LOG2E).to(tl.bfloat16)
        k_base = K + n16[None, :] * K1 + kh * K2 + d[:, None] * K3
        v_lo_base, v_hi_base = (
            V + n16[:, None] * V1 + kh * V2 + d_half[None, :] * V3,
            V + n16[:, None] * V1 + kh * V2 + (D_HALF + d_half)[None, :] * V3,
        )
        for start in range(lo, end, 16):
            p0 = tl.load(bt_seq_ptr + (start // 16) * BTC)
            if WIDE_KV:
                p0 = p0.to(tl.int64)
            s0 = tl.dot(
                q_bf16,
                tl.load(k_base + p0 * K0, cache_modifier=".cg").to(tl.bfloat16),
                out_dtype=tl.float32,
            )
            s0 = (
                tl.where((start + n16)[None, :] < end, s0, -float("inf"))
                if (FILTER_DECODE_ONLY or FILTER == 2)
                else tl.where(
                    (start + n16)[None, :]
                    <= tl.minimum(end - 1, length - qlen + qi)[:, None],
                    s0,
                    -float("inf"),
                )
            )
            nm = tl.maximum(mx, tl.max(s0, 1))
            safe = tl.where(nm == -float("inf"), 0.0, nm)
            a, pr0 = tl.exp2(mx - safe), tl.exp2(s0 - safe[:, None])
            den = den * a + tl.sum(pr0, 1)
            pp0 = pr0.to(tl.bfloat16)
            acc_lo = acc_lo * a[:, None] + tl.dot(
                pp0, tl.load(v_lo_base + p0 * V0, cache_modifier=".cg").to(tl.bfloat16)
            )
            acc_hi = acc_hi * a[:, None] + tl.dot(
                pp0, tl.load(v_hi_base + p0 * V0, cache_modifier=".cg").to(tl.bfloat16)
            )
            mx = nm

    if SPLITS == 1:
        inv_den = (1.0 / tl.where(den > 0, den, 1.0))[:, None]
        o_full = tl.zeros((M, D), OUT.dtype.element_ty)
        o_full = tle.insert_tile(
            o_full, (acc_lo * inv_den).to(OUT.dtype.element_ty), [0, 0]
        )
        o_full = tle.insert_tile(
            o_full, (acc_hi * inv_den).to(OUT.dtype.element_ty), [0, 1]
        )
        o_base = (
            (OUT + q_tok_idx * (NHEADS * D) + h[:, None] * D)
            if (FILTER_DECODE_ONLY or FILTER == 2)
            else (OUT + (begin + qi)[:, None] * (NHEADS * D) + h[:, None] * D)
        )
        tl.store(o_base + d[None, :], o_full, valid[:, None])
    else:
        stx = (
            ((seq * SPLITS + sp) * NHEADS + h)
            if SEQ_SCRATCH
            else (
                (((q_tok_idx + r // PADDED_GQA) * SPLITS + sp) * NHEADS + h)
                if (FILTER_DECODE_ONLY or FILTER == 2)
                else (((begin + qi) * SPLITS + sp) * NHEADS + h)
            )
        )
        tl.store(PM + stx, tl.where(lo < end, mx, -float("inf")), valid)
        tl.store(PL + stx, den, valid)
        if lo < end:
            pa_base = PA + stx[:, None] * D
            tl.store(pa_base + d_half[None, :], acc_lo, valid[:, None])
            tl.store(pa_base + D_HALF + d_half[None, :], acc_hi, valid[:, None])


# ==============================================================================
# Kernel 3: Stage-1 Paged KV Gather (`K8V4` / `K8V8` / `BF16` -> Contiguous BF16)
# ==============================================================================
@triton.jit
def paged_gqa_stage1_gather_kv_kernel(
    K,
    V,
    KS,
    VS,
    BT,
    CU,
    LEN,
    K_OUT,
    V_OUT,
    NSEQS,
    SLOT_OFFSET,
    SEQ_HINT=-1,
    CUS: tl.constexpr = 1,
    LS: tl.constexpr = 1,
    BTS: tl.constexpr = 1,
    BTC: tl.constexpr = 1,
    K0: tl.constexpr = 0,
    K1: tl.constexpr = 0,
    K2: tl.constexpr = 0,
    K3: tl.constexpr = 1,
    V0: tl.constexpr = 0,
    V1: tl.constexpr = 1,
    V2: tl.constexpr = 0,
    V3: tl.constexpr = 1,
    S0: tl.constexpr = 0,
    S1: tl.constexpr = 0,
    S2: tl.constexpr = 0,
    T0: tl.constexpr = 0,
    T1: tl.constexpr = 0,
    T2: tl.constexpr = 0,
    KV_STRIDE: tl.constexpr = 16640,
    NKV: tl.constexpr = 2,
    D: tl.constexpr = 128,
    PAGES_PER_CTA: tl.constexpr = 4,
    FILTER: tl.constexpr = 0,
    PACKED_BF16X2_SCALE: tl.constexpr = True,
    WIDE_KV: tl.constexpr = False,
    USE_K8V4: tl.constexpr = False,
    INT8_KV: tl.constexpr = True,
    NO_ZERO_LEN: tl.constexpr = False,
):
    """Stage-1 prefill gather kernel dequantizing paged `K8V4`/`K8V8`/`BF16` KV into contiguous BF16 scratch."""
    pid_blk, kh, local_slot = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    seq, _, _ = _locate_prefill_seq_hint(
        CU, NSEQS, SLOT_OFFSET + local_slot, SEQ_HINT, CUS, FILTER, NO_ZERO_LEN
    )
    if seq < 0:
        return
    length = tl.load(LEN + seq * LS)
    num_pages, base_page = tl.cdiv(length, 16), pid_blk * PAGES_PER_CTA
    if length <= 0 or base_page >= num_pages:
        return

    out_dtype: tl.constexpr = K_OUT.dtype.element_ty
    D_HALF: tl.constexpr = D // 2
    slot_base = (local_slot * NKV + kh) * (KV_STRIDE * D)

    if USE_K8V4 and V1 == 1:
        k_dst_base, v_dst_base = K_OUT + slot_base, V_OUT + slot_base
        n16, d, d_half, c4 = (
            tl.arange(0, 16),
            tl.arange(0, D),
            tl.arange(0, D_HALF),
            tl.full((), 4, tl.int8),
        )
        bt_seq_ptr = BT + seq * BTS
        for p in range(0, PAGES_PER_CTA):
            page_idx = base_page + p
            if page_idx < num_pages:
                phys_page = tl.load(bt_seq_ptr + page_idx * BTC)
                if WIDE_KV:
                    phys_page = phys_page.to(tl.int64)
                tok_offs = page_idx * 16 + n16
                tmask = tok_offs < length
                k_i8 = tl.load(
                    K + phys_page * K0 + n16[:, None] * K1 + kh * K2 + d[None, :] * K3,
                    mask=tmask[:, None],
                    other=0,
                )
                if PACKED_BF16X2_SCALE:
                    pks_i32 = tl.load(
                        KS + phys_page * S0 + n16 * S1 + kh * S2, mask=tmask, other=0
                    )
                    ks_f, vs_f = (pks_i32 << 16).to(tl.float32, bitcast=True), (
                        pks_i32 & (-65536)
                    ).to(tl.float32, bitcast=True)
                else:
                    ks_f, vs_f = tl.load(
                        KS + phys_page * S0 + n16 * S1 + kh * S2, mask=tmask, other=0.0
                    ), tl.load(
                        VS + phys_page * T0 + n16 * T1 + kh * T2, mask=tmask, other=0.0
                    )
                k_fp = (k_i8.to(tl.float32) * ks_f[:, None]).to(out_dtype)
                v_pk = tl.trans(
                    tl.load(
                        V
                        + phys_page * V0
                        + n16[None, :] * V1
                        + kh * V2
                        + d_half[:, None] * V3,
                        mask=tmask[None, :],
                        other=0,
                    )
                )
                v_fp = tl.zeros((16, D), out_dtype)
                v_fp = tle.insert_tile(
                    v_fp,
                    (((v_pk << c4) >> c4).to(tl.float32) * vs_f[:, None]).to(out_dtype),
                    [0, 0],
                )
                v_fp = tle.insert_tile(
                    v_fp,
                    ((v_pk >> c4).to(tl.float32) * vs_f[:, None]).to(out_dtype),
                    [0, 1],
                )
                tl.store(
                    k_dst_base + tok_offs[:, None] * D + d[None, :],
                    k_fp,
                    mask=tmask[:, None],
                )
                tl.store(
                    v_dst_base + tok_offs[:, None] * D + d[None, :],
                    v_fp,
                    mask=tmask[:, None],
                )
    else:
        d, t = tl.arange(0, D), tl.arange(0, PAGES_PER_CTA * 16)
        out_tok, p_idx, slot = base_page * 16 + t, base_page + (t >> 4), t & 15
        p_valid = out_tok < length
        phys_page = tl.load(BT + seq * BTS + tl.minimum(p_idx, num_pages - 1) * BTC)
        if WIDE_KV:
            phys_page = phys_page.to(tl.int64)
        k_raw = tl.load(
            K
            + phys_page[:, None] * K0
            + slot[:, None] * K1
            + kh * K2
            + d[None, :] * K3,
            mask=p_valid[:, None],
            other=0,
        )
        if not INT8_KV:
            k_fp = k_raw.to(out_dtype)
            v_fp = tl.load(
                V
                + phys_page[:, None] * V0
                + slot[:, None] * V1
                + kh * V2
                + d[None, :] * V3,
                mask=p_valid[:, None],
                other=0,
            ).to(out_dtype)
        else:
            if USE_K8V4:
                v_pk = tl.load(
                    V
                    + phys_page[:, None] * V0
                    + slot[:, None] * V1
                    + kh * V2
                    + (d % D_HALF)[None, :] * V3,
                    mask=p_valid[:, None],
                    other=0,
                ).to(tl.int32)
                v_i8 = tl.where((d >= D_HALF)[None, :], v_pk >> 4, (v_pk << 28) >> 28)
            else:
                v_i8 = tl.load(
                    V
                    + phys_page[:, None] * V0
                    + slot[:, None] * V1
                    + kh * V2
                    + d[None, :] * V3,
                    mask=p_valid[:, None],
                    other=0,
                )
            if PACKED_BF16X2_SCALE:
                ks_i32 = tl.load(
                    KS + phys_page * S0 + slot * S1 + kh * S2, mask=p_valid, other=0
                )
                ks_f, vs_f = (ks_i32 << 16).to(tl.float32, bitcast=True), (
                    ks_i32 & (-65536)
                ).to(tl.float32, bitcast=True)
            else:
                ks_f, vs_f = tl.load(
                    KS + phys_page * S0 + slot * S1 + kh * S2, mask=p_valid, other=0.0
                ), tl.load(
                    VS + phys_page * T0 + slot * T1 + kh * T2, mask=p_valid, other=0.0
                )
            k_fp, v_fp = (k_raw.to(tl.float32) * ks_f[:, None]).to(out_dtype), (
                v_i8.to(tl.float32) * vs_f[:, None]
            ).to(out_dtype)
        base_out = slot_base + out_tok[:, None] * D + d[None, :]
        tl.store(K_OUT + base_out, k_fp, mask=p_valid[:, None])
        tl.store(V_OUT + base_out, v_fp, mask=p_valid[:, None])


# ==============================================================================
# Kernel 4: Stage-2 Col-Major Dual-SME (`use_sme=39`) Mixed / Prefill Kernel
#   - Transposes the FlashAttention recurrence into Col-Major `ChainDot` form:
#     `s_t = K @ Q^T` (`[N, M]`) and `acc_t = V^T @ P^T` (`[D, M]`), aligning `M`
#     (`qrows * EFF_GQA`) with `ivcore11` Dual-SME's wide output columns (`use_sme=39`).
#   - Longest-Processing-Time (LPT) Reverse Causal Scheduling: reverses both `local_slot`
#     (`(num_programs(1) - 1) - program_id(1)`) and `qblock` (`(num_qb - 1 - idx) * qrows_step`)
#     so the heaviest causal prefix tiles launch in the first wave across the 16 CUs while
#     short causal tiles pack into the tail waves, eliminating causal tail stragglers.
# ==============================================================================
@triton.jit
def paged_gqa_stage2_colmajor_sme_tle_kernel(
    Q,
    K_CONTIG,
    V_CONTIG,
    CU,
    LEN,
    OUT,
    NSEQS,
    TOTAL_Q,
    SLOT_OFFSET,
    SM_SCALE_LOG2E,
    SEQ_HINT=-1,
    QS: tl.constexpr = 2048,
    QH: tl.constexpr = 128,
    QD: tl.constexpr = 1,
    CUS: tl.constexpr = 1,
    LS: tl.constexpr = 1,
    KV_STRIDE: tl.constexpr = 16640,
    NHEADS: tl.constexpr = 16,
    NKV: tl.constexpr = 2,
    GQA: tl.constexpr = 8,
    D: tl.constexpr = 128,
    M: tl.constexpr = 128,
    N: tl.constexpr = 64,
    FILTER: tl.constexpr = 1,
    PRECISE: tl.constexpr = False,
    NO_ZERO_LEN: tl.constexpr = False,
    PADDED_GQA: tl.constexpr = 0,
):
    """Stage-2 Col-Major Dual-SME (`use_sme=39`) FlashAttention over contiguous BF16 KV scratch."""
    EFF_GQA: tl.constexpr = GQA if PADDED_GQA == 0 else PADDED_GQA
    sh = tl.program_id(0)
    local_slot = (tl.num_programs(1) - 1) - tl.program_id(1)
    kh, idx = sh % NKV, sh // NKV
    qrows_step: tl.constexpr = M // EFF_GQA
    kv_dtype: tl.constexpr = K_CONTIG.dtype.element_ty

    seq, begin, qlen = _locate_prefill_seq_hint(
        CU, NSEQS, SLOT_OFFSET + local_slot, SEQ_HINT, CUS, FILTER, NO_ZERO_LEN
    )
    if seq < 0:
        return
    num_qb = tl.cdiv(qlen, qrows_step)
    if idx >= num_qb:
        return
    qblock = (num_qb - 1 - idx) * qrows_step

    length, r = tl.load(LEN + seq * LS), tl.arange(0, M)
    qi, gqa_lane = qblock + r // EFF_GQA, r % EFF_GQA
    h = kh * GQA + gqa_lane
    valid = (
        (qi < qlen) & (begin + qi < TOTAL_Q)
        if EFF_GQA == GQA
        else (gqa_lane < GQA) & (qi < qlen) & (begin + qi < TOTAL_Q)
    )
    d, n = tl.arange(0, D), tl.arange(0, N)

    qt_raw = tl.load(
        Q + (begin + qi[None, :]) * QS + h[None, :] * QH + d[:, None] * QD,
        valid[None, :],
        0,
    )
    if PRECISE and kv_dtype == tl.float16:
        qt32 = qt_raw.to(tl.float32)
        qmax = tl.max(tl.abs(qt32), 0)
        qnorm = tl.where(
            qmax > 256.0,
            (qmax.to(tl.uint32, bitcast=True) & 0x7F800000).to(
                tl.float32, bitcast=True
            ),
            1.0,
        )
        q_t_init, q_scale = (qt32 / qnorm[None, :]).to(kv_dtype), (
            SM_SCALE_LOG2E * qnorm
        )[None, :]
    else:
        q_t_init = (qt_raw.to(tl.float32) * SM_SCALE_LOG2E).to(kv_dtype)

    end = tl.minimum(length, length - qlen + tl.minimum(qblock + qrows_step, qlen))
    mx, den, acc_t = (
        tl.full((M,), -float("inf"), tl.float32),
        tl.zeros((M,), tl.float32),
        tl.zeros((D, M), tl.float32),
    )
    slot_offset = (local_slot * NKV + kh) * (KV_STRIDE * D)
    K_base, V_base = K_CONTIG + slot_offset, V_CONTIG + slot_offset

    full_tiles = tl.minimum(end, tl.maximum(0, length - qlen + qblock + 1)) // N
    full_end = full_tiles * N
    rd, rn0 = tl.max_contiguous(tl.multiple_of(d, D), D), tl.max_contiguous(
        tl.multiple_of(n, N), N
    )
    kp, vtp = (
        K_base + rn0[:, None] * D + rd[None, :],
        V_base + rd[:, None] + rn0[None, :] * D,
    )

    for _ in range(0, full_tiles):
        s_t = tl.dot(tl.load(kp), q_t_init, out_dtype=tl.float32, allow_tf32=True)
        if PRECISE and kv_dtype == tl.float16:
            s_t = s_t * q_scale
        nm = tl.maximum(mx, tl.max(s_t, 0))
        a, p_t = tl.exp2(mx - nm), tl.exp2(s_t - nm[None, :])
        den = den * a + tl.sum(p_t, 0)
        acc_t = tl.dot(
            tl.load(vtp),
            p_t.to(kv_dtype),
            acc_t * a[None, :],
            out_dtype=tl.float32,
            allow_tf32=True,
        )
        mx = nm
        kp += N * D
        vtp += N * D

    last_tok = tl.maximum(0, end - 1)
    for start in range(full_end, end, N):
        tok_k = tl.minimum(start + n, last_tok)
        s_t = tl.dot(
            tl.load(K_base + tok_k[:, None] * D + d[None, :]),
            q_t_init,
            out_dtype=tl.float32,
            allow_tf32=True,
        )
        if PRECISE and kv_dtype == tl.float16:
            s_t = s_t * q_scale
        s_t = tl.where(
            (start + n)[:, None] <= tl.minimum(end - 1, length - qlen + qi)[None, :],
            s_t,
            -float("inf"),
        )
        nm = tl.maximum(mx, tl.max(s_t, 0))
        safe = tl.where(nm == -float("inf"), 0.0, nm)
        a, p_t = tl.exp2(mx - safe), tl.exp2(s_t - safe[None, :])
        den = den * a + tl.sum(p_t, 0)
        tok_v = tl.minimum(start + n, last_tok)
        acc_t = tl.dot(
            tl.load(V_base + d[:, None] + tok_v[None, :] * D),
            p_t.to(kv_dtype),
            acc_t * a[None, :],
            out_dtype=tl.float32,
            allow_tf32=True,
        )
        mx = nm

    inv_den = 1.0 / tl.where(den > 0, den, 1.0)
    tl.store(
        OUT + (begin + qi)[:, None] * (NHEADS * D) + h[:, None] * D + d[None, :],
        tl.trans(acc_t * inv_den[None, :]).to(OUT.dtype.element_ty),
        valid[:, None],
    )


# ==============================================================================
# Kernel 5: Column-Wise INT8 Q^T Pre-Quantization & BOS-Free Body K-Scale Extraction
#   - Emits `[D, M]` INT8 `Q^T` tiles in reverse-LPT `qblock` order matching Stage-2 Hybrid.
#   - Computes per-head `ks_body` over `pages >= 4` (`tokens >= 64`), excluding BOS spike pages.
# ==============================================================================
@triton.jit
def paged_gqa_prequant_q_kscale_kernel(
    Q,
    KS,
    BT,
    CU,
    LEN,
    QT_OUT,
    QS_OUT,
    KS_PARTIAL_OUT,
    NSEQS,
    TOTAL_Q,
    SLOT_OFFSET,
    MAX_QB,
    SM_SCALE_LOG2E,
    SEQ_HINT=-1,
    QS: tl.constexpr = 2048,
    QH: tl.constexpr = 128,
    QD: tl.constexpr = 1,
    CUS: tl.constexpr = 1,
    LS: tl.constexpr = 1,
    BTS: tl.constexpr = 1,
    BTC: tl.constexpr = 1,
    S0: tl.constexpr = 0,
    S1: tl.constexpr = 0,
    S2: tl.constexpr = 0,
    NKV: tl.constexpr = 2,
    GQA: tl.constexpr = 8,
    D: tl.constexpr = 128,
    M: tl.constexpr = 256,
    KS_SPLITS: tl.constexpr = 8,
    FILTER: tl.constexpr = 1,
    PACKED_BF16X2_SCALE: tl.constexpr = True,
    WIDE_KV: tl.constexpr = False,
    NO_ZERO_LEN: tl.constexpr = False,
    PADDED_GQA: tl.constexpr = 0,
):
    """Pre-quantize `Q^T` (`SUB_M=128`) and extract partial BOS-free `ks_body` max scales."""
    pid0, local_slot = tl.program_id(0), tl.program_id(1)
    seq, begin, qlen = _locate_prefill_seq_hint(
        CU, NSEQS, SLOT_OFFSET + local_slot, SEQ_HINT, CUS, FILTER, NO_ZERO_LEN
    )
    if seq < 0:
        return
    length = tl.load(LEN + seq * LS)

    KS_CTAS: tl.constexpr = NKV * KS_SPLITS
    if pid0 < KS_CTAS:
        kh, sp = pid0 % NKV, pid0 // NKV
        slot_kh = local_slot * NKV + kh
        num_pages = tl.cdiv(length, 16)
        body_pages = tl.maximum(num_pages - 4, 0)
        pages_per_sp = tl.cdiv(body_pages, KS_SPLITS)
        p_start = 4 + sp * pages_per_sp
        p_end = tl.minimum(num_pages, p_start + pages_per_sp)

        bmax = tl.zeros((256,), tl.float32)
        t256 = tl.arange(0, 256)
        p_off, slot16 = t256 >> 4, t256 & 15
        bt_seq_ptr = BT + seq * BTS
        for base_p in range(p_start, p_end, 16):
            p_idx = base_p + p_off
            m = (p_idx < p_end) & ((base_p * 16 + t256) < length)
            phys_page = tl.load(
                bt_seq_ptr + tl.minimum(p_idx, tl.maximum(num_pages - 1, 0)) * BTC,
                mask=m,
                other=0,
            )
            if WIDE_KV:
                phys_page = phys_page.to(tl.int64)
            if PACKED_BF16X2_SCALE:
                raw = tl.load(
                    KS + phys_page * S0 + slot16 * S1 + kh * S2, mask=m, other=0
                )
                ks_f = (raw << 16).to(tl.float32, bitcast=True)
            else:
                ks_f = tl.load(
                    KS + phys_page * S0 + slot16 * S1 + kh * S2, mask=m, other=0.0
                ).to(tl.float32)
            bmax = tl.maximum(bmax, tl.abs(ks_f))
        tl.store(
            KS_PARTIAL_OUT + slot_kh * KS_SPLITS + sp,
            tl.maximum(tl.max(bmax, 0), 1e-12),
        )
        return

    SUB_M: tl.constexpr = 128 if M >= 128 else M
    SUBS_PER_TILE: tl.constexpr = M // SUB_M
    sub_global = pid0 - KS_CTAS
    kh, tile_sub = sub_global % NKV, sub_global // NKV
    idx, sub_id = tile_sub // SUBS_PER_TILE, tile_sub % SUBS_PER_TILE

    EFF_GQA: tl.constexpr = GQA if PADDED_GQA == 0 else PADDED_GQA
    qrows_step: tl.constexpr = M // EFF_GQA
    num_qb = tl.cdiv(qlen, qrows_step)
    if idx >= num_qb:
        return
    qblock = (num_qb - 1 - idx) * qrows_step

    tile_id = (local_slot * NKV + kh) * MAX_QB + idx
    r_sub = tl.max_contiguous(tl.multiple_of(tl.arange(0, SUB_M), SUB_M), SUB_M)
    r = sub_id * SUB_M + r_sub
    qi, gqa_lane = qblock + r // EFF_GQA, r % EFF_GQA
    h = kh * GQA + gqa_lane
    valid = (
        (qi < qlen) & (begin + qi < TOTAL_Q)
        if EFF_GQA == GQA
        else (gqa_lane < GQA) & (qi < qlen) & (begin + qi < TOTAL_Q)
    )
    d = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    q_f32 = tl.load(
        Q + (begin + qi[:, None]) * QS + h[:, None] * QH + d[None, :] * QD,
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    q_amax = tl.maximum(tl.max(tl.abs(q_f32), 1), 1e-12)
    q_i8 = _clamp_f32(_rint_f32(q_f32 * (127.0 / q_amax)[:, None]), -127.0, 127.0).to(
        tl.int8
    )
    tl.store(
        QT_OUT + tile_id * (D * M) + sub_id * SUB_M + d[:, None] * M + r_sub[None, :],
        tl.trans(q_i8),
    )
    tl.store(QS_OUT + tile_id * M + r, (q_amax * (1.0 / 127.0)) * SM_SCALE_LOG2E)


# ==============================================================================
# Kernel 6: Stage-1 Hybrid KV Gather (Lossless Sink-64 INT8 K + Body-Rescaled INT8 K + BF16 V)
#   - Reduces `KS_PARTIAL[KS_SPLITS]` -> `ks_body` (`KS_BODY_OUT`) in registers.
#   - Copies raw `INT8 K` + per-token `KS_SINK[64]` losslessly for `tokens < 64` (`page_idx < 4`).
#   - Rescales `tokens >= 64` `INT8 K` by `1 / ks_body` into uniform body scale & unpacks `BF16 V`.
# ==============================================================================
@triton.jit
def paged_gqa_stage1_gather_hybrid_kv_kernel(
    K,
    V,
    KS,
    VS,
    BT,
    CU,
    LEN,
    K_OUT,
    V_OUT,
    KS_SINK,
    KS_PARTIAL,
    KS_BODY_OUT,
    NSEQS,
    SLOT_OFFSET,
    SEQ_HINT=-1,
    CUS: tl.constexpr = 1,
    LS: tl.constexpr = 1,
    BTS: tl.constexpr = 1,
    BTC: tl.constexpr = 1,
    K0: tl.constexpr = 0,
    K1: tl.constexpr = 0,
    K2: tl.constexpr = 0,
    K3: tl.constexpr = 1,
    V0: tl.constexpr = 0,
    V1: tl.constexpr = 1,
    V2: tl.constexpr = 0,
    V3: tl.constexpr = 1,
    S0: tl.constexpr = 0,
    S1: tl.constexpr = 0,
    S2: tl.constexpr = 0,
    T0: tl.constexpr = 0,
    T1: tl.constexpr = 0,
    T2: tl.constexpr = 0,
    KV_STRIDE: tl.constexpr = 16640,
    NKV: tl.constexpr = 2,
    D: tl.constexpr = 128,
    PAGES_PER_CTA: tl.constexpr = 4,
    KS_SPLITS: tl.constexpr = 8,
    FLAGS: tl.constexpr = 0,
):
    """Stage-1 hybrid gather emitting lossless Sink-64/rescaled-body INT8 `K` and BF16 `V` scratch."""
    FILTER: tl.constexpr = FLAGS & 7
    PACKED_BF16X2_SCALE: tl.constexpr = (FLAGS & 8) != 0
    WIDE_KV: tl.constexpr = (FLAGS & 16) != 0
    USE_K8V4: tl.constexpr = (FLAGS & 32) != 0
    NO_ZERO_LEN: tl.constexpr = (FLAGS & 64) != 0

    pid_blk, kh, local_slot = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    seq, _, _ = _locate_prefill_seq_hint(
        CU, NSEQS, SLOT_OFFSET + local_slot, SEQ_HINT, CUS, FILTER, NO_ZERO_LEN
    )
    if seq < 0:
        return
    length = tl.load(LEN + seq * LS)
    num_pages, base_page = tl.cdiv(length, 16), pid_blk * PAGES_PER_CTA
    if length <= 0 or base_page >= num_pages:
        return

    out_dtype: tl.constexpr = V_OUT.dtype.element_ty
    D_HALF: tl.constexpr = D // 2
    slot_kh = local_slot * NKV + kh
    slot_base = slot_kh * (KV_STRIDE * D)
    ks_body = tl.max(
        tl.load(KS_PARTIAL + slot_kh * KS_SPLITS + tl.arange(0, KS_SPLITS)), 0
    )
    if pid_blk == 0:
        tl.store(KS_BODY_OUT + slot_kh, ks_body)
    inv_ks_body = 1.0 / ks_body

    if USE_K8V4 and V1 == 1:
        k_dst_base, v_dst_base = K_OUT + slot_base, V_OUT + slot_base
        ks_sink_base = KS_SINK + slot_kh * 64
        n16, d, d_half, c4 = (
            tl.arange(0, 16),
            tl.arange(0, D),
            tl.arange(0, D_HALF),
            tl.full((), 4, tl.int8),
        )
        bt_seq_ptr = BT + seq * BTS
        for p in range(0, PAGES_PER_CTA):
            page_idx = base_page + p
            if page_idx < num_pages:
                phys_page = tl.load(bt_seq_ptr + page_idx * BTC)
                if WIDE_KV:
                    phys_page = phys_page.to(tl.int64)
                tok_offs = page_idx * 16 + n16
                tmask = tok_offs < length
                k_i8 = tl.load(
                    K + phys_page * K0 + n16[:, None] * K1 + kh * K2 + d[None, :] * K3,
                    mask=tmask[:, None],
                    other=0,
                )
                if PACKED_BF16X2_SCALE:
                    pks_i32 = tl.load(
                        KS + phys_page * S0 + n16 * S1 + kh * S2, mask=tmask, other=0
                    )
                    ks_f, vs_f = (pks_i32 << 16).to(tl.float32, bitcast=True), (
                        pks_i32 & (-65536)
                    ).to(tl.float32, bitcast=True)
                else:
                    ks_f, vs_f = tl.load(
                        KS + phys_page * S0 + n16 * S1 + kh * S2, mask=tmask, other=0.0
                    ), tl.load(
                        VS + phys_page * T0 + n16 * T1 + kh * T2, mask=tmask, other=0.0
                    )
                if page_idx < 4:
                    tl.store(
                        k_dst_base + tok_offs[:, None] * D + d[None, :],
                        k_i8,
                        mask=tmask[:, None],
                    )
                    tl.store(ks_sink_base + page_idx * 16 + n16, ks_f, mask=tmask)
                else:
                    k_rescaled = _clamp_f32(
                        _rint_f32(k_i8.to(tl.float32) * (ks_f[:, None] * inv_ks_body)),
                        -127.0,
                        127.0,
                    ).to(tl.int8)
                    tl.store(
                        k_dst_base + tok_offs[:, None] * D + d[None, :],
                        k_rescaled,
                        mask=tmask[:, None],
                    )
                v_pk = tl.trans(
                    tl.load(
                        V
                        + phys_page * V0
                        + n16[None, :] * V1
                        + kh * V2
                        + d_half[:, None] * V3,
                        mask=tmask[None, :],
                        other=0,
                    )
                )
                v_fp = tl.zeros((16, D), out_dtype)
                v_fp = tle.insert_tile(
                    v_fp,
                    (((v_pk << c4) >> c4).to(tl.float32) * vs_f[:, None]).to(out_dtype),
                    [0, 0],
                )
                v_fp = tle.insert_tile(
                    v_fp,
                    ((v_pk >> c4).to(tl.float32) * vs_f[:, None]).to(out_dtype),
                    [0, 1],
                )
                tl.store(
                    v_dst_base + tok_offs[:, None] * D + d[None, :],
                    v_fp,
                    mask=tmask[:, None],
                )
    else:
        d, t = tl.arange(0, D), tl.arange(0, PAGES_PER_CTA * 16)
        out_tok, p_idx, slot = base_page * 16 + t, base_page + (t >> 4), t & 15
        p_valid = out_tok < length
        phys_page = tl.load(BT + seq * BTS + tl.minimum(p_idx, num_pages - 1) * BTC)
        if WIDE_KV:
            phys_page = phys_page.to(tl.int64)
        k_i8 = tl.load(
            K
            + phys_page[:, None] * K0
            + slot[:, None] * K1
            + kh * K2
            + d[None, :] * K3,
            mask=p_valid[:, None],
            other=0,
        )
        if USE_K8V4:
            v_pk = tl.load(
                V
                + phys_page[:, None] * V0
                + slot[:, None] * V1
                + kh * V2
                + (d % D_HALF)[None, :] * V3,
                mask=p_valid[:, None],
                other=0,
            ).to(tl.int32)
            v_i8 = tl.where((d >= D_HALF)[None, :], v_pk >> 4, (v_pk << 28) >> 28)
        else:
            v_i8 = tl.load(
                V
                + phys_page[:, None] * V0
                + slot[:, None] * V1
                + kh * V2
                + d[None, :] * V3,
                mask=p_valid[:, None],
                other=0,
            )
        if PACKED_BF16X2_SCALE:
            ks_i32 = tl.load(
                KS + phys_page * S0 + slot * S1 + kh * S2, mask=p_valid, other=0
            )
            ks_f, vs_f = (ks_i32 << 16).to(tl.float32, bitcast=True), (
                ks_i32 & (-65536)
            ).to(tl.float32, bitcast=True)
        else:
            ks_f, vs_f = tl.load(
                KS + phys_page * S0 + slot * S1 + kh * S2, mask=p_valid, other=0.0
            ), tl.load(
                VS + phys_page * T0 + slot * T1 + kh * T2, mask=p_valid, other=0.0
            )
        is_sink_tok = out_tok < 64
        k_rescaled = _clamp_f32(
            _rint_f32(k_i8.to(tl.float32) * (ks_f[:, None] * inv_ks_body)),
            -127.0,
            127.0,
        ).to(tl.int8)
        k_out_i8 = tl.where(is_sink_tok[:, None], k_i8, k_rescaled)
        v_fp = (v_i8.to(tl.float32) * vs_f[:, None]).to(out_dtype)
        base_out = slot_base + out_tok[:, None] * D + d[None, :]
        tl.store(K_OUT + base_out, k_out_i8, mask=p_valid[:, None])
        tl.store(V_OUT + base_out, v_fp, mask=p_valid[:, None])
        tl.store(
            KS_SINK + slot_kh * 64 + tl.minimum(out_tok, 63),
            ks_f,
            mask=p_valid & is_sink_tok,
        )


# ==============================================================================
# Kernel 7: Stage-2 Hybrid INT8 K@Q^T + Register-Direct BF16 V^T@P^T Dual-Stage SME (use_sme=7, num_stages=2)
#   - LinearLayout `ChainDotKRotate` (`kRotate=1`) register pass-through eliminates `ml_slb_store_b8`.
#   - Host-sliced `K_I8_OFF64` / `V_BF16_OFF64` preserve 2D SME backward stride analysis.
#   - Hoisted `qk_body = q_scale * ks_body` avoids `num_stages=2` Loop-1 scale barriers.
#   - Loop 2 uses branchless `start == 0` selection for lossless Sink-64 + causal tail tiles.
# ==============================================================================
@triton.jit
def paged_gqa_stage2_hybrid_colmajor_sme_kernel(
    QT,
    QS_PTR,
    K_CONTIG,
    K_I8_OFF64,
    V_CONTIG,
    V_BF16_OFF64,
    KS_SINK,
    KS_BODY,
    CU,
    LEN,
    OUT,
    NSEQS,
    TOTAL_Q,
    SLOT_OFFSET,
    SEQ_HINT=-1,
    CUS: tl.constexpr = 1,
    LS: tl.constexpr = 1,
    KV_STRIDE: tl.constexpr = 16640,
    NHEADS: tl.constexpr = 16,
    NKV: tl.constexpr = 2,
    GQA: tl.constexpr = 8,
    D: tl.constexpr = 128,
    M: tl.constexpr = 256,
    N: tl.constexpr = 64,
    FILTER: tl.constexpr = 1,
    NO_ZERO_LEN: tl.constexpr = False,
    PADDED_GQA: tl.constexpr = 0,
):
    """Stage-2 Hybrid Dual-SME (`use_sme=7`) prefill kernel with INT8 `K @ Q^T` and BF16 `V^T @ P^T`."""
    EFF_GQA: tl.constexpr = GQA if PADDED_GQA == 0 else PADDED_GQA
    sh = tl.program_id(0)
    local_slot = (tl.num_programs(1) - 1) - tl.program_id(1)
    kh, idx = sh % NKV, sh // NKV
    qrows_step: tl.constexpr = M // EFF_GQA
    max_qb = tl.num_programs(0) // NKV

    seq, begin, qlen = _locate_prefill_seq_hint(
        CU, NSEQS, SLOT_OFFSET + local_slot, SEQ_HINT, CUS, FILTER, NO_ZERO_LEN
    )
    if seq < 0:
        return
    num_qb = tl.cdiv(qlen, qrows_step)
    if idx >= num_qb:
        return
    qblock = (num_qb - 1 - idx) * qrows_step
    length = tl.load(LEN + seq * LS)

    slot_kh = local_slot * NKV + kh
    tile_id = slot_kh * max_qb + idx
    r, d, n = tl.arange(0, M), tl.arange(0, D), tl.arange(0, N)
    qi, gqa_lane = qblock + r // EFF_GQA, r % EFF_GQA
    h = kh * GQA + gqa_lane
    valid = (
        (qi < qlen) & (begin + qi < TOTAL_Q)
        if EFF_GQA == GQA
        else (gqa_lane < GQA) & (qi < qlen) & (begin + qi < TOTAL_Q)
    )

    rd = tl.max_contiguous(tl.multiple_of(d, D), D)
    rm = tl.max_contiguous(tl.multiple_of(r, M), M)
    qt_i8 = tl.load(QT + tile_id * (D * M) + rd[:, None] * M + rm[None, :])
    q_scale = tl.load(QS_PTR + tile_id * M + rm)
    ks_body = tl.load(KS_BODY + slot_kh)
    qk_body = q_scale * ks_body

    end = tl.maximum(
        0, tl.minimum(length, length - qlen + tl.minimum(qblock + qrows_step, qlen))
    )
    mx = tl.full((M,), -float("inf"), tl.float32)
    den = tl.zeros((M,), tl.float32)
    acc_t = tl.zeros((D, M), tl.float32)

    slot_offset = slot_kh * (KV_STRIDE * D)
    full_tiles = tl.minimum(end, tl.maximum(0, length - qlen + qblock + 1)) // N
    rn0 = tl.max_contiguous(tl.multiple_of(n, N), N)
    kp = K_I8_OFF64 + slot_offset + rn0[:, None] * D + rd[None, :]
    vtp = V_BF16_OFF64 + slot_offset + rd[:, None] + rn0[None, :] * D

    for _ in range(1, full_tiles):
        s_i32 = tl.dot(tl.load(kp), qt_i8, out_dtype=tl.int32)
        nm = tl.maximum(mx, tl.max(s_i32, 0).to(tl.float32) * qk_body)
        neg_nm = -nm
        a = tl.exp2(mx + neg_nm)
        p_t = tl.exp2(
            tl.math.fma(s_i32.to(tl.float32), qk_body[None, :], neg_nm[None, :])
        )
        den = den * a + tl.sum(p_t, 0)
        acc_t = tl.dot(
            tl.load(vtp),
            p_t.to(tl.bfloat16),
            acc_t * a[None, :],
            out_dtype=tl.float32,
            allow_tf32=True,
        )
        mx = nm
        kp += N * D
        vtp += N * D

    has_sink = tl.where(full_tiles >= 1, 1, 0)
    full_end = full_tiles * N
    tail_tiles = tl.cdiv(tl.maximum(0, end - full_end), N)
    total_bdy = has_sink + tail_tiles
    last_tok = tl.maximum(0, end - 1)
    qi_lim = tl.minimum(last_tok, length - qlen + qi)
    K_base, V_base = K_CONTIG + slot_offset, V_CONTIG + slot_offset
    KS_sink_base = KS_SINK + slot_kh * 64

    for bi in range(0, total_bdy):
        is_sink = bi < has_sink
        start = tl.where(is_sink, 0, full_end + (bi - has_sink) * N)
        tok = tl.minimum(start + n, last_tok)
        s_i32 = tl.dot(
            tl.load(K_base + tok[:, None] * D + rd[None, :]), qt_i8, out_dtype=tl.int32
        )
        ks_vec = tl.where(
            start == 0, tl.load(KS_sink_base + tl.minimum(tok, 63)), ks_body
        )
        s_t = (s_i32.to(tl.float32) * ks_vec[:, None]) * q_scale[None, :]
        s_t = tl.where(
            is_sink | ((start + n)[:, None] <= qi_lim[None, :]), s_t, -float("inf")
        )
        nm = tl.maximum(mx, tl.max(s_t, 0))
        safe = tl.where(nm == -float("inf"), 0.0, nm)
        a, p_t = tl.exp2(mx - safe), tl.exp2(s_t - safe[None, :])
        den = den * a + tl.sum(p_t, 0)
        acc_t = tl.dot(
            tl.load(V_base + rd[:, None] + tok[None, :] * D),
            p_t.to(tl.bfloat16),
            acc_t * a[None, :],
            out_dtype=tl.float32,
            allow_tf32=True,
        )
        mx = nm

    inv_den = 1.0 / tl.where(den > 0, den, 1.0)
    tl.store(
        OUT + (begin + qi)[:, None] * (NHEADS * D) + h[:, None] * D + rd[None, :],
        tl.trans((acc_t * inv_den[None, :]).to(OUT.dtype.element_ty)),
        valid[:, None],
    )


# ==============================================================================
# Kernel 8: Unified Pure-TLE Split-KV LSE Merge Kernel
# ==============================================================================
@triton.jit
def paged_gqa_splitk_merge_tle_kernel(
    PA,
    PM,
    PL,
    OUT_PTR,
    CU_PTR,
    NSEQS,
    TOTAL_Q,
    STRIDE_CU: tl.constexpr,
    STRIDE_O_TOK: tl.constexpr,
    STRIDE_O_HEAD: tl.constexpr,
    SPLITS: tl.constexpr,
    NHEADS: tl.constexpr,
    D: tl.constexpr,
    FILTER_DECODE_ONLY: tl.constexpr = False,
):
    """Merge `SPLITS` partial attention accumulators `(PA, PM, PL)` via online log-sum-exp."""
    D_HALF: tl.constexpr = D // 2
    row_id, h = tl.program_id(0), tl.program_id(1)
    active_tokens = tl.load(CU_PTR + NSEQS * STRIDE_CU).to(tl.int64)
    if FILTER_DECODE_ONLY:
        q_start = tl.load(CU_PTR + row_id * STRIDE_CU).to(tl.int64)
        if (
            (tl.load(CU_PTR + (row_id + 1) * STRIDE_CU).to(tl.int64) - q_start) != 1
            or (q_start >= active_tokens)
            or (q_start >= TOTAL_Q)
        ):
            return
        out_tok_idx = q_start
    else:
        if (row_id >= active_tokens) or (row_id >= TOTAL_Q):
            return
        out_tok_idx = row_id.to(tl.int64)

    sp, d = tl.arange(0, SPLITS), tl.arange(0, D)
    ix = (row_id * SPLITS + sp) * NHEADS + h
    m, denominator = tl.load(PM + ix), tl.load(PL + ix)
    mm = tl.max(m, 0)
    safe = tl.where(mm == -float("inf"), 0.0, mm)
    a = tl.where(denominator > 0, tl.exp2(m - safe), 0.0)
    total = tl.sum(a * denominator, 0)
    part = tl.load(PA + ix[:, None] * D + d[None, :], denominator[:, None] > 0, 0.0)
    w = (a * (1.0 / tl.where(total > 0, total, 1.0)))[:, None]
    out_lo = tl.sum(tle.extract_tile(part, [0, 0], [SPLITS, D_HALF]) * w, 0).to(
        OUT_PTR.dtype.element_ty
    )
    out_hi = tl.sum(tle.extract_tile(part, [0, 1], [SPLITS, D_HALF]) * w, 0).to(
        OUT_PTR.dtype.element_ty
    )
    out_2d = tl.zeros((1, D), OUT_PTR.dtype.element_ty)
    out_2d = tle.insert_tile(out_2d, tl.reshape(out_lo, (1, D_HALF)), [0, 0])
    out_2d = tle.insert_tile(out_2d, tl.reshape(out_hi, (1, D_HALF)), [0, 1])
    tl.store(
        OUT_PTR + out_tok_idx * STRIDE_O_TOK + h * STRIDE_O_HEAD + d,
        tl.reshape(out_2d, (D,)),
    )


# ==============================================================================
# Kernel 9: Fused Pure-TLE Split-KV LSE Merge + Per-Token INT8 Quantization
#   - Directly emits `(OUT_Q_PTR, OUT_S_PTR)` after exact BF16/FP16 rounding for the
#     downstream `o_proj` W8A8 GEMM, eliminating an intermediate BF16 round-trip and launch.
# ==============================================================================
@triton.jit
def paged_gqa_splitk_merge_quant_tle_kernel(
    PA,
    PM,
    PL,
    OUT_Q_PTR,
    OUT_S_PTR,
    CU_PTR,
    NSEQS,
    TOTAL_Q,
    STRIDE_CU: tl.constexpr,
    SPLITS: tl.constexpr,
    NHEADS: tl.constexpr,
    D: tl.constexpr,
    OUT_DTYPE_BF16: tl.constexpr = True,
):
    """Fused Split-KV LSE merge + per-token symmetric INT8 quantization for downstream `o_proj`."""
    row_id = tl.program_id(0)
    active_tokens = tl.load(CU_PTR + NSEQS * STRIDE_CU).to(tl.int64)
    if row_id >= active_tokens:
        if row_id < TOTAL_Q:
            cols = tl.arange(0, NHEADS * D)
            tl.store(
                OUT_Q_PTR + row_id.to(tl.int64) * (NHEADS * D) + cols,
                tl.zeros((NHEADS * D,), tl.int8),
            )
            tl.store(OUT_S_PTR + row_id, 1e-12)
        return
    if row_id >= TOTAL_Q:
        return

    sp, h = tl.arange(0, SPLITS), tl.arange(0, NHEADS)
    ix = (row_id * SPLITS + sp[:, None]) * NHEADS + h[None, :]
    m, denom = tl.load(PM + ix), tl.load(PL + ix)
    mm = tl.max(m, 0)
    safe = tl.where(mm == -float("inf"), 0.0, mm)
    a = tl.where(denom > 0, tl.exp2(m - safe[None, :]), 0.0)
    total = tl.sum(a * denom, 0)
    w = a * (1.0 / tl.where(total > 0, total, 1.0))[None, :]

    hd_offs = tl.arange(0, NHEADS * D)
    pa_base = PA + (row_id.to(tl.int64) * SPLITS) * (NHEADS * D)
    part_mask = tl.reshape(
        tl.broadcast_to((denom > 0)[:, :, None], (SPLITS, NHEADS, D)),
        (SPLITS, NHEADS * D),
    )
    part = tl.load(
        pa_base + sp[:, None] * (NHEADS * D) + hd_offs[None, :],
        mask=part_mask,
        other=0.0,
    )
    w_hd = tl.reshape(
        tl.broadcast_to(w[:, :, None], (SPLITS, NHEADS, D)), (SPLITS, NHEADS * D)
    )
    merged_exact = (
        tl.sum(part * w_hd, 0)
        .to(tl.bfloat16 if OUT_DTYPE_BF16 else tl.float16)
        .to(tl.float32)
    )

    amax = tl.max(tl.abs(merged_exact), axis=0)
    inv_s = tl.where(amax > 0.0, 127.0 / amax, 0.0)
    tl.store(OUT_S_PTR + row_id, tl.maximum(amax * (1.0 / 127.0), 1e-12))
    q = _clamp_f32(_rint_f32(merged_exact * inv_s), -127.0, 127.0).to(tl.int8)
    tl.store(OUT_Q_PTR + row_id.to(tl.int64) * (NHEADS * D) + hd_offs, q)


_CACHE_WRITE_LAUNCHER = FastKernelLauncher(
    reshape_and_cache_k8v4_kernel, n_runtime_args=19
)
_DECODE_LAUNCHER = FastKernelLauncher(
    paged_gqa_decode_split_kv_tle_kernel, n_runtime_args=15
)
_STAGE1_LAUNCHER = FastKernelLauncher(
    paged_gqa_stage1_gather_kv_kernel, n_runtime_args=12
)
_STAGE2_LAUNCHER = FastKernelLauncher(
    paged_gqa_stage2_colmajor_sme_tle_kernel, n_runtime_args=11
)
_PREQUANT_Q_LAUNCHER = FastKernelLauncher(
    paged_gqa_prequant_q_kscale_kernel, n_runtime_args=14
)
_STAGE1_HYBRID_LAUNCHER = FastKernelLauncher(
    paged_gqa_stage1_gather_hybrid_kv_kernel, n_runtime_args=15
)
_STAGE2_HYBRID_LAUNCHER = FastKernelLauncher(
    paged_gqa_stage2_hybrid_colmajor_sme_kernel, n_runtime_args=15
)
_MERGE_LAUNCHER = FastKernelLauncher(
    paged_gqa_splitk_merge_tle_kernel, n_runtime_args=7
)
_MERGE_QUANT_LAUNCHER = FastKernelLauncher(
    paged_gqa_splitk_merge_quant_tle_kernel, n_runtime_args=8
)


def _get_two_stage_kv_workspace(
    device: torch.device, slots_x_nkv: int, kv_stride: int, head_dim: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a stream-local contiguous BF16 `(K_buf, V_buf)` scratch pair for two-stage prefill."""
    dev_idx = device.index or 0
    stream_id = (
        _cuda_raw_stream(dev_idx)
        if _cuda_raw_stream is not None
        else torch.cuda.current_stream(device).cuda_stream
    )
    key = (dev_idx, stream_id, head_dim)
    entry = _TWO_STAGE_KV_SCRATCH.get(key)
    if (
        entry is None
        or entry[0].shape[0] < slots_x_nkv
        or entry[0].shape[1] < kv_stride
        or entry[0].shape[2] != head_dim
        or entry[0].dtype != torch.bfloat16
    ):
        cap_rows = max(slots_x_nkv, _TWO_STAGE_MAX_SLOTS * 2)
        if entry is not None:
            cap_rows, kv_stride = max(cap_rows, entry[0].shape[0]), max(
                kv_stride, entry[0].shape[1]
            )
            _TWO_STAGE_KV_SCRATCH.pop(key, None)
        k_buf, v_buf = torch.empty(
            (cap_rows, kv_stride, head_dim), dtype=torch.bfloat16, device=device
        ), torch.empty(
            (cap_rows, kv_stride, head_dim), dtype=torch.bfloat16, device=device
        )
        if len(_TWO_STAGE_KV_SCRATCH) < 16:
            _TWO_STAGE_KV_SCRATCH[key] = (k_buf, v_buf)
        return k_buf, v_buf
    return entry


def _get_two_stage_hybrid_q_scratch(
    device: torch.device, need_q_tiles: int, head_dim: int, m_tile: int, rows: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return stream-local `(qt_i8, qs_scale, ks_sink, ks_partial, ks_body)` scratch buffers for hybrid prefill."""
    dev_idx = device.index or 0
    stream_id = (
        _cuda_raw_stream(dev_idx)
        if _cuda_raw_stream is not None
        else torch.cuda.current_stream(device).cuda_stream
    )
    key = (dev_idx, stream_id, head_dim, m_tile)
    entry = _TWO_STAGE_HYBRID_Q_SCRATCH.get(key)
    if entry is None or entry[0].shape[0] < need_q_tiles or entry[2].shape[0] < rows:
        prev_q = entry[0].shape[0] if entry is not None else 0
        prev_rows = entry[2].shape[0] if entry is not None else 0
        cap_q = max(need_q_tiles, 256, prev_q)
        cap_rows = max(rows, _TWO_STAGE_MAX_SLOTS * 2, prev_rows)
        if entry is not None:
            _TWO_STAGE_HYBRID_Q_SCRATCH.pop(key, None)
        qt_i8 = torch.empty((cap_q, head_dim, m_tile), dtype=torch.int8, device=device)
        qs_scale = torch.empty((cap_q, m_tile), dtype=torch.float32, device=device)
        ks_sink = torch.empty((cap_rows, 64), dtype=torch.float32, device=device)
        ks_partial = torch.empty((cap_rows * 8,), dtype=torch.float32, device=device)
        ks_body = torch.empty((cap_rows,), dtype=torch.float32, device=device)
        res = (qt_i8, qs_scale, ks_sink, ks_partial, ks_body)
        if len(_TWO_STAGE_HYBRID_Q_SCRATCH) < 16:
            _TWO_STAGE_HYBRID_Q_SCRATCH[key] = res
        return res
    return entry


def reshape_and_cache_k8v4(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
    *,
    query: torch.Tensor | None = None,
    query_out: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    apply_v_h64: bool = False,
    use_db_lsq: bool = True,
    is_neox: bool = True,
) -> torch.Tensor | None:
    """Write `(key, value)` into `DG-R2-K8V4`, `K8V8`, or `BF16` paged KV cache,
    optionally fusing per-head QK-Norm + Q/K NeoX RoPE.
    """
    _ = is_neox
    num_tokens = int(slot_mapping.shape[0])
    if num_tokens == 0:
        return query_out if query_out is not None else query

    nkv, head_dim, block_size = (
        int(key.shape[1]),
        int(key.shape[2]),
        int(key_cache.shape[1]),
    )
    if key.stride(1) != head_dim or key.stride(2) != 1:
        key = key.contiguous()
    if value.stride(1) != head_dim or value.stride(2) != 1:
        value = value.contiguous()
    fused_rope = (positions is not None) and (cos_sin_cache is not None)
    if fused_rope and query is not None:
        if query.stride(1) != head_dim or query.stride(2) != 1:
            query = query.contiguous()
        num_q_heads = int(query.shape[1])
        q_out = query if query_out is None else query_out
        q_per_cta = (
            16
            if (num_tokens >= 512 and num_q_heads >= 16 and nkv <= 2)
            else (
                8
                if num_q_heads >= 8
                else (4 if num_q_heads >= 4 else max(1, num_q_heads))
            )
        )
        num_q_groups = triton.cdiv(num_q_heads, q_per_cta)
        qi_s0, qo_s0, q_in_t, q_out_t = (
            int(query.stride(0)),
            int(q_out.stride(0)),
            query,
            q_out,
        )
    else:
        num_q_heads, q_per_cta, num_q_groups, qi_s0, qo_s0 = 0, 1, 0, 0, 0
        q_in_t = q_out_t = key

    has_qk_norm = (q_norm_weight is not None) and (k_norm_weight is not None)
    if has_qk_norm:
        qn_t = (
            q_norm_weight
            if q_norm_weight.stride(0) == 1
            else q_norm_weight.contiguous()
        )
        kn_t = (
            k_norm_weight
            if k_norm_weight.stride(0) == 1
            else k_norm_weight.contiguous()
        )
        eps_f = float(rms_eps)
    else:
        qn_t = kn_t = key
        eps_f = 0.0

    # Schedule 1 KV head per CTA so DB-LSQ K/V quantization executes across parallel CUs (`32 VGPRs`).
    kv_per_cta = 1
    total_groups = num_q_groups + triton.cdiv(nkv, kv_per_cta)
    if key_cache.dtype != torch.int8:
        kv_mode, packed_bf16x2, ks_t, vs_t, ks_s, vs_s = (
            0,
            False,
            key,
            key,
            (0, 0, 0),
            (0, 0, 0),
        )
    else:
        kv_mode = 2 if (value_cache.shape[-1] * 2 == head_dim) else 1
        if k_scale_cache is None:
            raise ValueError("INT8/K8V4 cache write requires k_scale_cache")
        packed_bf16x2 = k_scale_cache.dtype == torch.int32
        ks_t, ks_s = k_scale_cache, tuple(int(x) for x in k_scale_cache.stride())
        if packed_bf16x2:
            vs_t, vs_s = k_scale_cache, (0, 0, 0)
        else:
            if v_scale_cache is None:
                raise ValueError(
                    "Unpacked INT8/K8V4 cache write requires v_scale_cache"
                )
            vs_t, vs_s = v_scale_cache, tuple(int(x) for x in v_scale_cache.stride())

    pos_t, cs_t = (positions if fused_rope else slot_mapping), (
        cos_sin_cache if fused_rope else key
    )
    cs_s0 = int(cos_sin_cache.stride(0)) if fused_rope else 0
    ki_s0, vi_s0 = int(key.stride(0)), int(value.stride(0))
    kc_s0, kc_s1, kc_s2, _ = (int(x) for x in key_cache.stride())
    vc_s0, vc_s1, vc_s2, vc_s3 = (int(x) for x in value_cache.stride())
    wide = any(
        sum((sz - 1) * st for sz, st in zip(t.shape, t.stride())) > 2**31 - 1
        for t in (key_cache, value_cache)
    )

    grid_0, dev = num_tokens * total_groups, key.device
    dev_idx = dev.index or 0
    ptr_mask = (
        q_in_t.data_ptr()
        | q_out_t.data_ptr()
        | key.data_ptr()
        | value.data_ptr()
        | pos_t.data_ptr()
        | cs_t.data_ptr()
        | slot_mapping.data_ptr()
        | key_cache.data_ptr()
        | value_cache.data_ptr()
        | ks_t.data_ptr()
        | vs_t.data_ptr()
        | qn_t.data_ptr()
        | kn_t.data_ptr()
    )
    l_key = (
        dev_idx,
        key.dtype,
        key_cache.dtype,
        slot_mapping.dtype,
        pos_t.dtype,
        ks_t.dtype,
        qn_t.dtype,
        int_align_spec(qi_s0),
        int_align_spec(qo_s0),
        int_align_spec(ki_s0),
        int_align_spec(vi_s0),
        int_align_spec(cs_s0),
        kc_s0,
        kc_s1,
        kc_s2,
        vc_s0,
        vc_s1,
        vc_s2,
        vc_s3,
        ks_s,
        vs_s,
        block_size,
        num_q_heads,
        nkv,
        head_dim,
        q_per_cta,
        kv_per_cta,
        num_q_groups,
        total_groups,
        kv_mode,
        fused_rope,
        packed_bf16x2,
        bool(use_db_lsq),
        bool(apply_v_h64),
        wide,
        has_qk_norm,
    )
    entry = _CACHE_WRITE_LAUNCHER.get(l_key) if (ptr_mask & 0xF) == 0 else None
    if entry is not None and _CACHE_WRITE_LAUNCHER.can_fast_launch(ptr_mask):
        _CACHE_WRITE_LAUNCHER.launch(
            entry,
            grid_0,
            1,
            1,
            dev_idx,
            q_in_t,
            q_out_t,
            key,
            value,
            pos_t,
            cs_t,
            slot_mapping,
            key_cache,
            value_cache,
            ks_t,
            vs_t,
            qn_t,
            kn_t,
            eps_f,
            qi_s0,
            qo_s0,
            ki_s0,
            vi_s0,
            cs_s0,
        )
    else:
        with torch_device_fn.device(dev):
            ck = reshape_and_cache_k8v4_kernel[(grid_0,)](
                q_in_t,
                q_out_t,
                key,
                value,
                pos_t,
                cs_t,
                slot_mapping,
                key_cache,
                value_cache,
                ks_t,
                vs_t,
                qn_t,
                kn_t,
                eps_f,
                qi_s0,
                qo_s0,
                ki_s0,
                vi_s0,
                cs_s0,
                KC0=kc_s0,
                KC1=kc_s1,
                KC2=kc_s2,
                VC0=vc_s0,
                VC1=vc_s1,
                VC2=vc_s2,
                VC3=vc_s3,
                KS0=ks_s[0],
                KS1=ks_s[1],
                KS2=ks_s[2],
                VS0=vs_s[0],
                VS1=vs_s[1],
                VS2=vs_s[2],
                BLOCK_SIZE=block_size,
                NUM_Q_HEADS=num_q_heads,
                NUM_KV_HEADS=nkv,
                HEAD_DIM=head_dim,
                Q_PER_CTA=q_per_cta,
                KV_PER_CTA=kv_per_cta,
                NUM_Q_GROUPS=num_q_groups,
                TOTAL_GROUPS=total_groups,
                KV_MODE=kv_mode,
                FUSED_ROPE=fused_rope,
                PACKED_BF16X2=packed_bf16x2,
                USE_DB_LSQ=bool(use_db_lsq),
                APPLY_V_H64=bool(apply_v_h64),
                WIDE_KV=wide,
                HAS_QK_NORM=has_qk_norm,
                num_warps=1 if (head_dim // 2) <= 64 else 2,
                num_stages=1,
            )
        if (ptr_mask & 0xF) == 0:
            _CACHE_WRITE_LAUNCHER.record(l_key, ck)
    return q_out_t if (fused_rope and query is not None) else None


def reshape_and_cache_flash(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str = "auto",
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None:
    """Standard `FlagGems` `reshape_and_cache_flash` entrypoint."""
    ks = (
        k_scale
        if (key_cache.dtype == torch.int8 and k_scale is not None and k_scale.ndim == 3)
        else None
    )
    vs = (
        v_scale
        if (key_cache.dtype == torch.int8 and v_scale is not None and v_scale.ndim == 3)
        else None
    )
    reshape_and_cache_k8v4(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        k_scale_cache=ks,
        v_scale_cache=vs,
    )


def launch_tle_k8v4_decode_1w(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    output: torch.Tensor,
    pa: torch.Tensor,
    pm: torch.Tensor,
    pl: torch.Tensor,
    *,
    kc_strides: tuple[int, int, int, int],
    vc_strides: tuple[int, int, int, int],
    ks_strides: tuple[int, int, int],
    vs_strides: tuple[int, int, int],
    sm_scale_log2e: float,
    splits: int,
    block_n: int = 32,
    max_query_len: int = 1,
    num_seqs: int | None = None,
    total_q: int | None = None,
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
    gqa: int | None = None,
    filter_decode_only: bool = False,
    packed_bf16x2: bool = True,
    wide_kv: bool = False,
    precise: bool = False,
    adaptive_splits: bool = True,
    optimize_int8_address: bool = True,
    v7_fast_int8: bool = True,
    db_lsq_q: bool | None = None,
    int8_kv: bool | None = None,
    use_k8v4: bool | None = None,
    out_q: torch.Tensor | None = None,
    out_s: torch.Tensor | None = None,
) -> None:
    """Launch 1-warp pure-TLE Split-KV Decode + optional LSE merge (or fused LSE merge + INT8 quant)."""
    _ = (block_n, precise, optimize_int8_address, v7_fast_int8)
    heads, head_dim, kv_heads = (
        (int(query.shape[1]) if num_heads is None else num_heads),
        int(query.shape[2]),
        (int(key_cache.shape[2]) if num_kv_heads is None else num_kv_heads),
    )
    gqa_ratio = (heads // kv_heads) if gqa is None else gqa
    padded_gqa = _next_pow2(gqa_ratio)
    m_tile, n_seqs, tot_q = (
        max(16, padded_gqa),
        (int(cu_seqlens_q.shape[0] - 1) if num_seqs is None else num_seqs),
        (int(query.shape[0]) if total_q is None else total_q),
    )
    if n_seqs <= 0 or tot_q <= 0:
        return

    is_int8 = (key_cache.dtype == torch.int8) if int8_kv is None else bool(int8_kv)
    is_k8v4 = (
        (is_int8 and value_cache.shape[-1] * 2 == head_dim)
        if use_k8v4 is None
        else bool(use_k8v4)
    )
    q_s0, q_s1, q_s2 = int(query.stride(0)), int(query.stride(1)), int(query.stride(2))
    cu_s0, len_s0, bt_s0, bt_s1 = (
        int(cu_seqlens_q.stride(0)),
        int(seq_lens.stride(0)),
        int(block_table.stride(0)),
        int(block_table.stride(1)),
    )
    sm_scale_f, use_db_lsq, dev, dev_idx = (
        float(sm_scale_log2e),
        ((splits == 1) if db_lsq_q is None else bool(db_lsq_q)),
        query.device,
        (query.device.index or 0),
    )
    g0 = n_seqs * kv_heads
    if filter_decode_only:
        g1, filt, seq_scratch = 1, 2, True
    else:
        qrows_d = m_tile // padded_gqa
        g1, filt, seq_scratch = (max_query_len + qrows_d - 1) // qrows_d, 0, False

    flags = (
        (filt & 7)
        | (64 if seq_scratch else 0)
        | (128 if wide_kv else 0)
        | (256 if adaptive_splits else 0)
        | (2048 if packed_bf16x2 else 0)
        | (8192 if filter_decode_only else 0)
        | (16384 if ((not filter_decode_only) and (max_query_len > 1)) else 0)
        | (32768 if use_db_lsq else 0)
    )
    warps = 1 if (is_int8 or head_dim <= 128) else 2
    ptr_mask = (
        query.data_ptr()
        | key_cache.data_ptr()
        | value_cache.data_ptr()
        | cu_seqlens_q.data_ptr()
        | seq_lens.data_ptr()
        | block_table.data_ptr()
        | key_scale.data_ptr()
        | value_scale.data_ptr()
        | output.data_ptr()
        | pa.data_ptr()
        | pm.data_ptr()
        | pl.data_ptr()
    )
    d_key = (
        dev_idx,
        query.dtype,
        key_cache.dtype,
        cu_seqlens_q.dtype,
        block_table.dtype,
        key_scale.dtype,
        int_align_spec(n_seqs),
        int_align_spec(tot_q),
        q_s0,
        q_s1,
        q_s2,
        cu_s0,
        len_s0,
        bt_s0,
        bt_s1,
        kc_strides,
        vc_strides,
        ks_strides,
        vs_strides,
        kv_heads,
        gqa_ratio,
        padded_gqa,
        head_dim,
        m_tile,
        splits,
        is_k8v4,
        is_int8,
        flags,
        warps,
    )
    d_entry = _DECODE_LAUNCHER.get(d_key) if (ptr_mask & 0xF) == 0 else None
    if d_entry is not None and _DECODE_LAUNCHER.can_fast_launch(ptr_mask):
        _DECODE_LAUNCHER.launch(
            d_entry,
            g0,
            g1,
            splits,
            dev_idx,
            query,
            key_cache,
            value_cache,
            cu_seqlens_q,
            seq_lens,
            block_table,
            key_scale,
            value_scale,
            output,
            pa,
            pm,
            pl,
            n_seqs,
            tot_q,
            sm_scale_f,
        )
    else:
        with torch_device_fn.device(dev):
            ck_d = paged_gqa_decode_split_kv_tle_kernel[(g0, g1, splits)](
                query,
                key_cache,
                value_cache,
                cu_seqlens_q,
                seq_lens,
                block_table,
                key_scale,
                value_scale,
                output,
                pa,
                pm,
                pl,
                n_seqs,
                tot_q,
                sm_scale_f,
                QS=q_s0,
                QH=q_s1,
                QD=q_s2,
                CUS=cu_s0,
                LS=len_s0,
                BTS=bt_s0,
                BTC=bt_s1,
                K0=kc_strides[0],
                K1=kc_strides[1],
                K2=kc_strides[2],
                K3=kc_strides[3],
                V0=vc_strides[0],
                V1=vc_strides[1],
                V2=vc_strides[2],
                V3=vc_strides[3],
                S0=ks_strides[0],
                S1=ks_strides[1],
                S2=ks_strides[2],
                T0=vs_strides[0],
                T1=vs_strides[1],
                T2=vs_strides[2],
                NKV=kv_heads,
                GQA=gqa_ratio,
                PADDED_GQA=padded_gqa,
                D=head_dim,
                M=m_tile,
                SPLITS=splits,
                USE_K8V4=is_k8v4,
                INT8_KV=is_int8,
                FLAGS=flags,
                num_warps=warps,
                num_stages=1,
            )
        if (ptr_mask & 0xF) == 0:
            _DECODE_LAUNCHER.record(d_key, ck_d)

    if splits > 1:
        if out_q is not None and out_s is not None and not filter_decode_only:
            mq_mask = ptr_mask | out_q.data_ptr() | out_s.data_ptr()
            is_bf16 = query.dtype == torch.bfloat16
            mq_warps = 8 if (heads * head_dim) >= 2048 else 4
            mq_key = (
                dev_idx,
                cu_seqlens_q.dtype,
                int_align_spec(n_seqs),
                int_align_spec(tot_q),
                cu_s0,
                splits,
                heads,
                head_dim,
                is_bf16,
                mq_warps,
            )
            mq_entry = (
                _MERGE_QUANT_LAUNCHER.get(mq_key) if (mq_mask & 0xF) == 0 else None
            )
            if mq_entry is not None and _MERGE_QUANT_LAUNCHER.can_fast_launch(mq_mask):
                _MERGE_QUANT_LAUNCHER.launch(
                    mq_entry,
                    tot_q,
                    1,
                    1,
                    dev_idx,
                    pa,
                    pm,
                    pl,
                    out_q,
                    out_s,
                    cu_seqlens_q,
                    n_seqs,
                    tot_q,
                )
            else:
                with torch_device_fn.device(dev):
                    ck_mq = paged_gqa_splitk_merge_quant_tle_kernel[(tot_q,)](
                        pa,
                        pm,
                        pl,
                        out_q,
                        out_s,
                        cu_seqlens_q,
                        n_seqs,
                        tot_q,
                        STRIDE_CU=cu_s0,
                        SPLITS=splits,
                        NHEADS=heads,
                        D=head_dim,
                        OUT_DTYPE_BF16=is_bf16,
                        num_warps=mq_warps,
                        num_stages=1,
                    )
                if (mq_mask & 0xF) == 0:
                    _MERGE_QUANT_LAUNCHER.record(mq_key, ck_mq)
            return

        m_rows, o_s0, o_s1, m_warps = (
            (n_seqs if filter_decode_only else tot_q),
            int(output.stride(0)),
            int(output.stride(1)),
            (1 if splits <= 16 else 4),
        )
        m_key = (
            dev_idx,
            output.dtype,
            cu_seqlens_q.dtype,
            int_align_spec(n_seqs),
            int_align_spec(tot_q),
            cu_s0,
            o_s0,
            o_s1,
            splits,
            heads,
            head_dim,
            filter_decode_only,
            m_warps,
        )
        m_entry = _MERGE_LAUNCHER.get(m_key) if (ptr_mask & 0xF) == 0 else None
        if m_entry is not None and _MERGE_LAUNCHER.can_fast_launch(ptr_mask):
            _MERGE_LAUNCHER.launch(
                m_entry,
                m_rows,
                heads,
                1,
                dev_idx,
                pa,
                pm,
                pl,
                output,
                cu_seqlens_q,
                n_seqs,
                tot_q,
            )
        else:
            with torch_device_fn.device(dev):
                ck_m = paged_gqa_splitk_merge_tle_kernel[(m_rows, heads)](
                    pa,
                    pm,
                    pl,
                    output,
                    cu_seqlens_q,
                    n_seqs,
                    tot_q,
                    STRIDE_CU=cu_s0,
                    STRIDE_O_TOK=o_s0,
                    STRIDE_O_HEAD=o_s1,
                    SPLITS=splits,
                    NHEADS=heads,
                    D=head_dim,
                    FILTER_DECODE_ONLY=filter_decode_only,
                    num_warps=m_warps,
                    num_stages=1,
                )
            if (ptr_mask & 0xF) == 0:
                _MERGE_LAUNCHER.record(m_key, ck_m)


def launch_two_stage_int8_prefill_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    output: torch.Tensor,
    *,
    max_query_len: int,
    max_seq_len: int,
    sm_scale_log2e: float,
    kc_strides: tuple[int, int, int, int],
    vc_strides: tuple[int, int, int, int],
    ks_strides: tuple[int, int, int],
    vs_strides: tuple[int, int, int],
    filter_mode: int,
    packed_bf16x2: bool,
    wide_kv: bool,
    precise: bool = False,
    allow_zero_len: bool = False,
    num_prefills: int | None = None,
    max_prefill_seq_len: int | None = None,
    prefill_seq_idx: int | None = None,
) -> None:
    """Dispatch Two-Stage Dual-SME FlashAttention (short-context BF16 use_sme=39
    or long-context Hybrid INT8+BF16 S=2 use_sme=7).
    """
    num_seqs, total_q, heads, head_dim, kv_heads = (
        int(query_start_loc.shape[0] - 1),
        int(query.shape[0]),
        int(query.shape[1]),
        int(query.shape[2]),
        int(key_cache.shape[2]),
    )
    gqa, padded_gqa, is_int8 = (
        heads // kv_heads,
        _next_pow2(heads // kv_heads),
        (key_cache.dtype == torch.int8),
    )
    is_k8v4 = is_int8 and (value_cache.shape[-1] * 2 == head_dim)

    use_pod = (filter_mode == 1) or (
        num_prefills is not None and int(num_prefills) == num_seqs
    )
    if use_pod and num_prefills is not None:
        if int(num_prefills) <= 0:
            return
        max_active = min(num_seqs, int(num_prefills))
    elif filter_mode == 1:
        max_active = (
            min(num_seqs, 1 + max(0, (total_q - max_query_len) - max(0, num_seqs - 1)))
            if not allow_zero_len
            else min(num_seqs, max(1, total_q // 2))
        )
    else:
        max_active = num_seqs

    eff_seq_len = (
        int(max_prefill_seq_len)
        if (
            use_pod and max_prefill_seq_len is not None and int(max_prefill_seq_len) > 0
        )
        else max_seq_len
    )
    if eff_seq_len <= 0 or total_q <= 0 or max_active <= 0:
        return

    n_slots_cap = max(1, min(_TWO_STAGE_MAX_SLOTS, max_active))
    kv_stride = (
        16640
        if eff_seq_len <= 16384
        else (((eff_seq_len + 16383) // 16384) * 16384 + 256)
    )
    dev, dev_idx = query.device, (query.device.index or 0)
    k_bf16, v_bf16 = _get_two_stage_kv_workspace(
        dev, n_slots_cap * kv_heads, kv_stride, head_dim
    )

    num_pages = (eff_seq_len + 15) >> 4
    pages_per_cta = (
        2
        if (num_pages * kv_heads * n_slots_cap) <= 256
        else (8 if (eff_seq_len >= 12288 and kv_heads <= 4) else 4)
    )
    s1_warps = 8 if (is_int8 and kv_heads <= 4) else 4
    g1_0, m_eff = ((num_pages + pages_per_cta - 1) // pages_per_cta), (
        max_query_len * padded_gqa
    )
    use_hybrid_s2 = (
        is_int8
        and (not precise)
        and (head_dim == 128)
        and (eff_seq_len >= 2560)
        and (m_eff >= 2560)
        and (max_query_len > 0)
    )
    q_s0, q_s1, q_s2 = int(query.stride(0)), int(query.stride(1)), int(query.stride(2))
    cu_s0, len_s0, bt_s0, bt_s1, sm_scale_f = (
        int(query_start_loc.stride(0)),
        int(seq_lens.stride(0)),
        int(block_table.stride(0)),
        int(block_table.stride(1)),
        float(sm_scale_log2e),
    )
    no_zero_len = not allow_zero_len

    if use_hybrid_s2:
        s2_m, s2_n, ks_splits = 256, 64, 8
        rows = n_slots_cap * kv_heads
        k_i8 = (
            k_bf16.reshape(-1)
            .view(torch.int8)[: rows * kv_stride * head_dim]
            .view(rows, kv_stride, head_dim)
        )
        v_bf16_use = v_bf16.reshape(-1)[: rows * kv_stride * head_dim].view(
            rows, kv_stride, head_dim
        )
        k_i8_off64, v_bf16_off64 = k_i8[:, 64:, :], v_bf16_use[:, 64:, :]
        qrows_s2 = s2_m // padded_gqa
        max_qb = (max_query_len + qrows_s2 - 1) // qrows_s2
        need_q_tiles = rows * max_qb
        qt_i8, qs_scale, ks_sink, ks_partial, ks_body = _get_two_stage_hybrid_q_scratch(
            dev, need_q_tiles, head_dim, s2_m, rows
        )
        pq_grid0 = (ks_splits + max_qb * (s2_m // min(128, s2_m))) * kv_heads
        g2_0 = max_qb * kv_heads
        s1_flags = (
            (filter_mode & 7)
            | (8 if packed_bf16x2 else 0)
            | (16 if wide_kv else 0)
            | (32 if is_k8v4 else 0)
            | (64 if no_zero_len else 0)
        )
        ptr_mask = (
            query.data_ptr()
            | key_cache.data_ptr()
            | value_cache.data_ptr()
            | key_scale.data_ptr()
            | value_scale.data_ptr()
            | block_table.data_ptr()
            | query_start_loc.data_ptr()
            | seq_lens.data_ptr()
            | k_i8.data_ptr()
            | k_i8_off64.data_ptr()
            | v_bf16_use.data_ptr()
            | v_bf16_off64.data_ptr()
            | qt_i8.data_ptr()
            | qs_scale.data_ptr()
            | ks_sink.data_ptr()
            | ks_partial.data_ptr()
            | ks_body.data_ptr()
            | output.data_ptr()
        )
        for slot_off in range(0, max_active, _TWO_STAGE_MAX_SLOTS):
            cur_slots = min(_TWO_STAGE_MAX_SLOTS, max_active - slot_off)
            seq_hint = (
                int(prefill_seq_idx)
                if (
                    use_pod
                    and prefill_seq_idx is not None
                    and max_active == 1
                    and slot_off == 0
                    and 0 <= int(prefill_seq_idx) < num_seqs
                )
                else -1
            )
            pq_key = (
                dev_idx,
                query.dtype,
                key_scale.dtype,
                block_table.dtype,
                query_start_loc.dtype,
                seq_lens.dtype,
                int_align_spec(num_seqs),
                int_align_spec(total_q),
                int_align_spec(slot_off),
                int_align_spec(max_qb),
                int_align_spec(seq_hint),
                q_s0,
                q_s1,
                q_s2,
                cu_s0,
                len_s0,
                bt_s0,
                bt_s1,
                ks_strides,
                kv_heads,
                gqa,
                padded_gqa,
                head_dim,
                s2_m,
                ks_splits,
                8,
                filter_mode,
                packed_bf16x2,
                wide_kv,
                no_zero_len,
            )
            s1h_key = (
                dev_idx,
                key_cache.dtype,
                value_cache.dtype,
                key_scale.dtype,
                value_scale.dtype,
                block_table.dtype,
                query_start_loc.dtype,
                seq_lens.dtype,
                int_align_spec(num_seqs),
                int_align_spec(slot_off),
                int_align_spec(seq_hint),
                cu_s0,
                len_s0,
                bt_s0,
                bt_s1,
                kc_strides,
                vc_strides,
                ks_strides,
                vs_strides,
                kv_stride,
                kv_heads,
                head_dim,
                pages_per_cta,
                ks_splits,
                s1_warps,
                s1_flags,
            )
            s2h_key = (
                dev_idx,
                query_start_loc.dtype,
                seq_lens.dtype,
                output.dtype,
                int_align_spec(num_seqs),
                int_align_spec(total_q),
                int_align_spec(slot_off),
                int_align_spec(seq_hint),
                cu_s0,
                len_s0,
                kv_stride,
                heads,
                kv_heads,
                gqa,
                padded_gqa,
                head_dim,
                s2_m,
                s2_n,
                filter_mode,
                no_zero_len,
                2,
                7,
            )
            epq = _PREQUANT_Q_LAUNCHER.get(pq_key) if (ptr_mask & 0xF) == 0 else None
            e1 = _STAGE1_HYBRID_LAUNCHER.get(s1h_key) if (ptr_mask & 0xF) == 0 else None
            e2 = _STAGE2_HYBRID_LAUNCHER.get(s2h_key) if (ptr_mask & 0xF) == 0 else None
            if (
                epq is not None
                and e1 is not None
                and e2 is not None
                and _STAGE2_HYBRID_LAUNCHER.can_fast_launch(ptr_mask)
            ):
                _PREQUANT_Q_LAUNCHER.launch(
                    epq,
                    pq_grid0,
                    cur_slots,
                    1,
                    dev_idx,
                    query,
                    key_scale,
                    block_table,
                    query_start_loc,
                    seq_lens,
                    qt_i8,
                    qs_scale,
                    ks_partial,
                    num_seqs,
                    total_q,
                    slot_off,
                    max_qb,
                    sm_scale_f,
                    seq_hint,
                )
                _STAGE1_HYBRID_LAUNCHER.launch(
                    e1,
                    g1_0,
                    kv_heads,
                    cur_slots,
                    dev_idx,
                    key_cache,
                    value_cache,
                    key_scale,
                    value_scale,
                    block_table,
                    query_start_loc,
                    seq_lens,
                    k_i8,
                    v_bf16_use,
                    ks_sink,
                    ks_partial,
                    ks_body,
                    num_seqs,
                    slot_off,
                    seq_hint,
                )
                _STAGE2_HYBRID_LAUNCHER.launch(
                    e2,
                    g2_0,
                    cur_slots,
                    1,
                    dev_idx,
                    qt_i8,
                    qs_scale,
                    k_i8,
                    k_i8_off64,
                    v_bf16_use,
                    v_bf16_off64,
                    ks_sink,
                    ks_body,
                    query_start_loc,
                    seq_lens,
                    output,
                    num_seqs,
                    total_q,
                    slot_off,
                    seq_hint,
                )
            else:
                with torch_device_fn.device(dev):
                    ck_pq = paged_gqa_prequant_q_kscale_kernel[(pq_grid0, cur_slots)](
                        query,
                        key_scale,
                        block_table,
                        query_start_loc,
                        seq_lens,
                        qt_i8,
                        qs_scale,
                        ks_partial,
                        num_seqs,
                        total_q,
                        slot_off,
                        max_qb,
                        sm_scale_f,
                        seq_hint,
                        QS=q_s0,
                        QH=q_s1,
                        QD=q_s2,
                        CUS=cu_s0,
                        LS=len_s0,
                        BTS=bt_s0,
                        BTC=bt_s1,
                        S0=ks_strides[0],
                        S1=ks_strides[1],
                        S2=ks_strides[2],
                        NKV=kv_heads,
                        GQA=gqa,
                        D=head_dim,
                        M=s2_m,
                        KS_SPLITS=ks_splits,
                        FILTER=filter_mode,
                        PACKED_BF16X2_SCALE=packed_bf16x2,
                        WIDE_KV=wide_kv,
                        NO_ZERO_LEN=no_zero_len,
                        PADDED_GQA=padded_gqa,
                        num_warps=8,
                        num_stages=1,
                    )
                    ck1 = paged_gqa_stage1_gather_hybrid_kv_kernel[
                        (g1_0, kv_heads, cur_slots)
                    ](
                        key_cache,
                        value_cache,
                        key_scale,
                        value_scale,
                        block_table,
                        query_start_loc,
                        seq_lens,
                        k_i8,
                        v_bf16_use,
                        ks_sink,
                        ks_partial,
                        ks_body,
                        num_seqs,
                        slot_off,
                        seq_hint,
                        CUS=cu_s0,
                        LS=len_s0,
                        BTS=bt_s0,
                        BTC=bt_s1,
                        K0=kc_strides[0],
                        K1=kc_strides[1],
                        K2=kc_strides[2],
                        K3=kc_strides[3],
                        V0=vc_strides[0],
                        V1=vc_strides[1],
                        V2=vc_strides[2],
                        V3=vc_strides[3],
                        S0=ks_strides[0],
                        S1=ks_strides[1],
                        S2=ks_strides[2],
                        T0=vs_strides[0],
                        T1=vs_strides[1],
                        T2=vs_strides[2],
                        KV_STRIDE=kv_stride,
                        NKV=kv_heads,
                        D=head_dim,
                        PAGES_PER_CTA=pages_per_cta,
                        KS_SPLITS=ks_splits,
                        FLAGS=s1_flags,
                        num_warps=s1_warps,
                        num_stages=1,
                    )
                    ck2 = paged_gqa_stage2_hybrid_colmajor_sme_kernel[
                        (g2_0, cur_slots)
                    ](
                        qt_i8,
                        qs_scale,
                        k_i8,
                        k_i8_off64,
                        v_bf16_use,
                        v_bf16_off64,
                        ks_sink,
                        ks_body,
                        query_start_loc,
                        seq_lens,
                        output,
                        num_seqs,
                        total_q,
                        slot_off,
                        seq_hint,
                        CUS=cu_s0,
                        LS=len_s0,
                        KV_STRIDE=kv_stride,
                        NHEADS=heads,
                        NKV=kv_heads,
                        GQA=gqa,
                        D=head_dim,
                        M=s2_m,
                        N=s2_n,
                        FILTER=filter_mode,
                        NO_ZERO_LEN=no_zero_len,
                        PADDED_GQA=padded_gqa,
                        num_warps=8,
                        num_stages=2,
                        use_sme=7,
                    )
                if (ptr_mask & 0xF) == 0:
                    _PREQUANT_Q_LAUNCHER.record(pq_key, ck_pq)
                    _STAGE1_HYBRID_LAUNCHER.record(s1h_key, ck1)
                    _STAGE2_HYBRID_LAUNCHER.record(s2h_key, ck2)
        return

    s2_m, s2_n = (
        (256, 128)
        if (
            (head_dim == 128)
            and (
                (m_eff >= 4096 and eff_seq_len > 4096)
                or (m_eff >= 8192 and eff_seq_len >= 4096)
            )
        )
        else (128, 64)
    )
    qrows_s2 = s2_m // padded_gqa
    g2_0 = ((max_query_len + qrows_s2 - 1) // qrows_s2) * kv_heads

    ptr_mask = (
        query.data_ptr()
        | key_cache.data_ptr()
        | value_cache.data_ptr()
        | key_scale.data_ptr()
        | value_scale.data_ptr()
        | block_table.data_ptr()
        | query_start_loc.data_ptr()
        | seq_lens.data_ptr()
        | k_bf16.data_ptr()
        | v_bf16.data_ptr()
        | output.data_ptr()
    )
    for slot_off in range(0, max_active, _TWO_STAGE_MAX_SLOTS):
        cur_slots = min(_TWO_STAGE_MAX_SLOTS, max_active - slot_off)
        seq_hint = (
            int(prefill_seq_idx)
            if (
                use_pod
                and prefill_seq_idx is not None
                and max_active == 1
                and slot_off == 0
                and 0 <= int(prefill_seq_idx) < num_seqs
            )
            else -1
        )
        s1_key = (
            dev_idx,
            key_cache.dtype,
            query_start_loc.dtype,
            block_table.dtype,
            key_scale.dtype,
            int_align_spec(num_seqs),
            int_align_spec(slot_off),
            int_align_spec(seq_hint),
            cu_s0,
            len_s0,
            bt_s0,
            bt_s1,
            kc_strides,
            vc_strides,
            ks_strides,
            vs_strides,
            kv_stride,
            kv_heads,
            head_dim,
            pages_per_cta,
            s1_warps,
            filter_mode,
            packed_bf16x2,
            wide_kv,
            is_k8v4,
            is_int8,
            no_zero_len,
        )
        s2_key = (
            dev_idx,
            query.dtype,
            query_start_loc.dtype,
            int_align_spec(num_seqs),
            int_align_spec(total_q),
            int_align_spec(slot_off),
            int_align_spec(seq_hint),
            q_s0,
            q_s1,
            q_s2,
            cu_s0,
            len_s0,
            kv_stride,
            heads,
            kv_heads,
            gqa,
            padded_gqa,
            head_dim,
            s2_m,
            s2_n,
            filter_mode,
            precise,
            no_zero_len,
            39,
        )
        e1 = _STAGE1_LAUNCHER.get(s1_key) if (ptr_mask & 0xF) == 0 else None
        e2 = _STAGE2_LAUNCHER.get(s2_key) if (ptr_mask & 0xF) == 0 else None
        if (
            e1 is not None
            and e2 is not None
            and _STAGE2_LAUNCHER.can_fast_launch(ptr_mask)
        ):
            _STAGE1_LAUNCHER.launch(
                e1,
                g1_0,
                kv_heads,
                cur_slots,
                dev_idx,
                key_cache,
                value_cache,
                key_scale,
                value_scale,
                block_table,
                query_start_loc,
                seq_lens,
                k_bf16,
                v_bf16,
                num_seqs,
                slot_off,
                seq_hint,
            )
            _STAGE2_LAUNCHER.launch(
                e2,
                g2_0,
                cur_slots,
                1,
                dev_idx,
                query,
                k_bf16,
                v_bf16,
                query_start_loc,
                seq_lens,
                output,
                num_seqs,
                total_q,
                slot_off,
                sm_scale_f,
                seq_hint,
            )
        else:
            with torch_device_fn.device(dev):
                ck1 = paged_gqa_stage1_gather_kv_kernel[(g1_0, kv_heads, cur_slots)](
                    key_cache,
                    value_cache,
                    key_scale,
                    value_scale,
                    block_table,
                    query_start_loc,
                    seq_lens,
                    k_bf16,
                    v_bf16,
                    num_seqs,
                    slot_off,
                    seq_hint,
                    CUS=cu_s0,
                    LS=len_s0,
                    BTS=bt_s0,
                    BTC=bt_s1,
                    K0=kc_strides[0],
                    K1=kc_strides[1],
                    K2=kc_strides[2],
                    K3=kc_strides[3],
                    V0=vc_strides[0],
                    V1=vc_strides[1],
                    V2=vc_strides[2],
                    V3=vc_strides[3],
                    S0=ks_strides[0],
                    S1=ks_strides[1],
                    S2=ks_strides[2],
                    T0=vs_strides[0],
                    T1=vs_strides[1],
                    T2=vs_strides[2],
                    KV_STRIDE=kv_stride,
                    NKV=kv_heads,
                    D=head_dim,
                    PAGES_PER_CTA=pages_per_cta,
                    FILTER=filter_mode,
                    PACKED_BF16X2_SCALE=packed_bf16x2,
                    WIDE_KV=wide_kv,
                    USE_K8V4=is_k8v4,
                    INT8_KV=is_int8,
                    NO_ZERO_LEN=no_zero_len,
                    num_warps=s1_warps,
                    num_stages=1,
                )
                ck2 = paged_gqa_stage2_colmajor_sme_tle_kernel[(g2_0, cur_slots)](
                    query,
                    k_bf16,
                    v_bf16,
                    query_start_loc,
                    seq_lens,
                    output,
                    num_seqs,
                    total_q,
                    slot_off,
                    sm_scale_f,
                    seq_hint,
                    QS=q_s0,
                    QH=q_s1,
                    QD=q_s2,
                    CUS=cu_s0,
                    LS=len_s0,
                    KV_STRIDE=kv_stride,
                    NHEADS=heads,
                    NKV=kv_heads,
                    GQA=gqa,
                    D=head_dim,
                    M=s2_m,
                    N=s2_n,
                    FILTER=filter_mode,
                    PRECISE=precise,
                    NO_ZERO_LEN=no_zero_len,
                    PADDED_GQA=padded_gqa,
                    num_warps=8,
                    num_stages=1,
                    use_sme=39,
                )
            if (ptr_mask & 0xF) == 0:
                _STAGE1_LAUNCHER.record(s1_key, ck1)
                _STAGE2_LAUNCHER.record(s2_key, ck2)


def prewarm_attention_scratch(
    device: torch.device, num_heads: int, head_size: int
) -> None:
    """Pre-allocate stream-shared Split-KV scratch buffers prior to CUDAGraph capture."""
    if bool(_is_capturing_fn()):
        return
    dev_idx = device.index or 0
    sid = (
        _cuda_raw_stream(dev_idx)
        if _cuda_raw_stream is not None
        else torch.cuda.current_stream(device).cuda_stream
    )
    for kind, splits, cap in (
        ("token", 4, 512),
        ("token", 8, 512),
        ("token", 16, 64),
        ("token", 32, 16),
        ("sequence", 4, 64),
        ("sequence", 16, 64),
    ):
        key = (dev_idx, sid, int(num_heads), int(head_size), splits, kind)
        if key not in _SPLIT_KV_SCRATCH or _SPLIT_KV_SCRATCH[key][0] < cap:
            pa = torch.empty(
                (cap * splits, num_heads, head_size), dtype=torch.float32, device=device
            )
            pm = torch.empty(
                (cap * splits, num_heads), dtype=torch.float32, device=device
            )
            _SPLIT_KV_SCRATCH[key] = (cap, pa, pm, torch.empty_like(pm))


def _get_split_kv_scratch(
    device: torch.device,
    num_heads: int,
    head_size: int,
    cap_needed: int,
    splits: int,
    kind: str,
    is_capturing: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return stream-local Split-KV partial buffers `(pa, pm, pl)` with geometric growth outside capture."""
    dev_idx = device.index or 0
    sid = (
        _cuda_raw_stream(dev_idx)
        if _cuda_raw_stream is not None
        else torch.cuda.current_stream(device).cuda_stream
    )
    key = (dev_idx, sid, num_heads, head_size, splits, kind)
    item = _SPLIT_KV_SCRATCH.get(key)
    if item is None or item[0] < cap_needed:
        if is_capturing:
            pa = torch.empty(
                (cap_needed * splits, num_heads, head_size),
                dtype=torch.float32,
                device=device,
            )
            pm = torch.empty(
                (cap_needed * splits, num_heads), dtype=torch.float32, device=device
            )
            return pa, pm, torch.empty_like(pm)
        if item is not None:
            # Keep replaced buffers alive so any captured CUDAGraph holding old pointers remains valid.
            _SPLIT_KV_SCRATCH_RETIRED.append(item)
        cap = max(cap_needed, item[0] * 2 if item else 64)
        pa = torch.empty(
            (cap * splits, num_heads, head_size), dtype=torch.float32, device=device
        )
        pm = torch.empty((cap * splits, num_heads), dtype=torch.float32, device=device)
        item = (cap, pa, pm, torch.empty_like(pm))
        _SPLIT_KV_SCRATCH[key] = item
    return item[1], item[2], item[3]


def paged_gqa_attention_workspace(
    query: torch.Tensor,
    sequences: int,
    *,
    max_query_len: int,
    compact: bool = False,
    int8_kv: bool = False,
):
    """Pre-allocate caller-owned Split-KV `(pa, pm, pl)` workspace prior to CUDAGraph capture."""
    if bool(_is_capturing_fn()):
        raise ValueError("allocate workspace before capture")
    if max_query_len > 1 and not compact:
        return None
    splits = (32 if compact or not int8_kv else 16) if sequences >= 8 else 64
    capacity = sequences if compact else int(query.shape[0])
    shape = (capacity * splits, int(query.shape[1]))
    return (
        torch.empty(
            (*shape, int(query.shape[-1])), dtype=torch.float32, device=query.device
        ),
        torch.empty(shape, dtype=torch.float32, device=query.device),
        torch.empty(shape, dtype=torch.float32, device=query.device),
    )


def paged_gqa_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    max_query_len: int,
    max_seq_len: int | None = None,
    softmax_scale: float | None = None,
    sm_scale_log2e: float | None = None,
    output: torch.Tensor | None = None,
    key_scale: torch.Tensor | None = None,
    value_scale: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    compact: bool | None = None,
    adaptive_splits: bool = True,
    optimize_int8_address: bool = True,
    allow_zero_len: bool = False,
    num_prefills: int | None = None,
    max_prefill_seq_len: int | None = None,
    max_prefill_q_len: int | None = None,
    prefill_seq_idx: int | None = None,
    num_decodes: int | None = None,
    max_decode_seq_len: int | None = None,
    mean_decode_seq_len: int | None = None,
    is_capturing: bool | None = None,
    kc_strides: tuple[int, int, int, int] | None = None,
    vc_strides: tuple[int, int, int, int] | None = None,
    ks_strides: tuple[int, int, int] | None = None,
    vs_strides: tuple[int, int, int] | None = None,
    wide_kv: bool | None = None,
) -> torch.Tensor:
    """Authoritative Paged GQA Attention entrypoint supporting `BF16`, `K8V8`, and `DG-R2-K8V4` KV caches."""
    _ = optimize_int8_address
    if (
        query.ndim != 3
        or query.dtype != torch.bfloat16
        or int(query.shape[-1]) not in _SUPPORTED_HEAD_DIMS
    ):
        raise ValueError(
            "query must be BF16 (tokens, heads, head_dim in {64, 128, 256})"
        )
    if not query.is_cuda:
        raise ValueError("paged_gqa_attention requires a GPU tensor")
    head_dim = int(query.shape[-1])
    if (
        key_cache.ndim != 4
        or key_cache.shape[1] != 16
        or key_cache.shape[3] != head_dim
    ):
        raise ValueError("key_cache must have shape (pages, 16, kv_heads, head_dim)")
    int8 = key_cache.dtype == torch.int8
    v_is_int4_packed = (
        int8
        and value_cache.dtype == torch.int8
        and value_cache.ndim == 4
        and value_cache.shape[:3] == key_cache.shape[:3]
        and value_cache.shape[3] * 2 == head_dim
    )
    if not v_is_int4_packed and (
        key_cache.shape != value_cache.shape or key_cache.dtype != value_cache.dtype
    ):
        raise ValueError(
            "K and V shapes/dtypes must match (or K8V4 packed V[..., head_dim // 2])"
        )
    if key_cache.dtype not in (torch.bfloat16, torch.int8):
        raise ValueError("KV cache must be BF16 or INT8")

    total_q, heads, kv_heads = (
        int(query.shape[0]),
        int(query.shape[1]),
        int(key_cache.shape[2]),
    )
    gqa = (heads // kv_heads) if kv_heads > 0 else 0
    if kv_heads <= 0 or heads % kv_heads != 0 or not (1 <= gqa <= 32):
        raise ValueError("query/kv head ratio must be an integer in [1, 32]")
    sequences = int(query_start_loc.numel() - 1)
    if sequences < 1 or query_start_loc.ndim != 1 or seq_lens.shape != (sequences,):
        raise ValueError("incompatible CU/LEN shapes")
    if block_table.ndim != 2 or block_table.shape[0] != sequences:
        raise ValueError("block_table must have one row per sequence")
    if (
        not isinstance(max_query_len, int)
        or max_query_len < 1
        or (compact is True and max_query_len == 1)
    ):
        raise ValueError("invalid max_query_len / compact combination")

    packed_bf16x2 = False
    if int8:
        shape = key_cache.shape[:3]
        if (
            key_scale is not None
            and key_scale.dtype == torch.int32
            and key_scale.shape == shape
            and (value_scale is None or value_scale is key_scale)
        ):
            packed_bf16x2, value_scale = True, key_scale
        elif (
            key_scale is None
            or value_scale is None
            or any(
                t.dtype != torch.float32 or t.shape != shape
                for t in (key_scale, value_scale)
            )
        ):
            raise ValueError(
                "scales must be FP32 (pages,16,kv_heads) or packed INT32 BF16x2"
            )
    elif key_scale is not None or value_scale is not None:
        raise ValueError("BF16 cache does not accept INT8 scales")

    if output is None:
        output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    elif (
        output.shape != query.shape
        or output.dtype != query.dtype
        or not output.is_contiguous()
    ):
        raise ValueError("output must be contiguous and match query shape/dtype")
    if total_q <= 0:
        return output

    scale_log2e = (
        float(sm_scale_log2e)
        if sm_scale_log2e is not None
        else (
            (head_dim**-0.5 if softmax_scale is None else float(softmax_scale))
            * RCP_LN2
        )
    )
    ks, vs = (key_scale, value_scale) if int8 else (query, query)
    kc_s = kc_strides if kc_strides is not None else key_cache.stride()
    vc_s = vc_strides if vc_strides is not None else value_cache.stride()
    ss = (
        ks_strides
        if ks_strides is not None
        else (key_scale.stride() if int8 else (0, 0, 0))
    )
    ts = (
        vs_strides
        if vs_strides is not None
        else ((0, 0, 0) if (not int8 or packed_bf16x2) else value_scale.stride())
    )
    wide = (
        wide_kv
        if wide_kv is not None
        else (
            (key_cache.shape[0] * kc_s[0] > 2**31 - 1)
            or (value_cache.shape[0] * vc_s[0] > 2**31 - 1)
        )
    )

    cap_flag = bool(_is_capturing_fn()) if is_capturing is None else bool(is_capturing)
    eff_max_seq = (
        int(max_seq_len)
        if (max_seq_len is not None and int(max_seq_len) > 0)
        else int(block_table.shape[1]) * 16
    )
    is_decode = max_query_len == 1
    has_live_decode = (num_decodes is None) or (int(num_decodes) > 0)
    use_compact = (
        (
            mixed_compact_enabled(sequences, max_query_len, total_q)
            and (has_live_decode or not int8)
        )
        if compact is None
        else bool(compact)
    )

    if use_compact:
        eff_pref_seq = (
            int(max_prefill_seq_len)
            if (max_prefill_seq_len is not None and int(max_prefill_seq_len) > 0)
            else eff_max_seq
        )
        eff_pref_q = (
            int(max_prefill_q_len)
            if (max_prefill_q_len is not None and int(max_prefill_q_len) > 0)
            else max_query_len
        )
        launch_two_stage_int8_prefill_attn(
            query,
            key_cache,
            value_cache,
            query_start_loc,
            seq_lens,
            block_table,
            ks,
            vs,
            output,
            max_query_len=eff_pref_q,
            max_seq_len=eff_pref_seq,
            sm_scale_log2e=scale_log2e,
            kc_strides=kc_s,
            vc_strides=vc_s,
            ks_strides=ss,
            vs_strides=ts,
            filter_mode=1,
            packed_bf16x2=packed_bf16x2,
            wide_kv=wide,
            precise=not int8,
            allow_zero_len=allow_zero_len,
            num_prefills=num_prefills,
            max_prefill_seq_len=eff_pref_seq,
            prefill_seq_idx=prefill_seq_idx,
        )
        if has_live_decode:
            m_splits, m_bn = select_mixed_decode_splits(
                sequences,
                int8,
                v_is_int4_packed,
                kv_heads,
                num_decodes,
                max_decode_seq_len,
                mean_decode_seq_len,
            )
            if m_splits > 1:
                pa, pm, pl = (
                    workspace
                    if workspace is not None
                    else _get_split_kv_scratch(
                        query.device,
                        heads,
                        head_dim,
                        sequences,
                        m_splits,
                        "sequence",
                        cap_flag,
                    )
                )
            else:
                pa = pm = pl = output
            launch_tle_k8v4_decode_1w(
                query,
                key_cache,
                value_cache,
                query_start_loc,
                seq_lens,
                block_table,
                ks,
                vs,
                output,
                pa,
                pm,
                pl,
                kc_strides=kc_s,
                vc_strides=vc_s,
                ks_strides=ss,
                vs_strides=ts,
                sm_scale_log2e=scale_log2e,
                splits=m_splits,
                block_n=m_bn,
                num_seqs=sequences,
                total_q=total_q,
                num_heads=heads,
                num_kv_heads=kv_heads,
                gqa=gqa,
                filter_decode_only=True,
                packed_bf16x2=packed_bf16x2,
                wide_kv=wide,
                adaptive_splits=(bool(adaptive_splits) and m_splits >= 8),
                int8_kv=int8,
                use_k8v4=v_is_int4_packed,
            )
        return output

    if not is_decode and not cap_flag and eff_max_seq <= 32768:
        all_prefill = (not has_live_decode) or (
            num_prefills is not None and int(num_prefills) == sequences
        )
        launch_two_stage_int8_prefill_attn(
            query,
            key_cache,
            value_cache,
            query_start_loc,
            seq_lens,
            block_table,
            ks,
            vs,
            output,
            max_query_len=max_query_len,
            max_seq_len=eff_max_seq,
            sm_scale_log2e=scale_log2e,
            kc_strides=kc_s,
            vc_strides=vc_s,
            ks_strides=ss,
            vs_strides=ts,
            filter_mode=0,
            packed_bf16x2=packed_bf16x2,
            wide_kv=wide,
            precise=not int8,
            allow_zero_len=allow_zero_len,
            num_prefills=num_prefills if all_prefill else None,
            max_prefill_seq_len=max_prefill_seq_len if all_prefill else None,
            prefill_seq_idx=prefill_seq_idx if all_prefill else None,
        )
        return output

    splits, block_n = (
        select_decode_splits(sequences, int8, v_is_int4_packed, kv_heads)
        if is_decode
        else (1, 32 if v_is_int4_packed else 16)
    )
    if splits > 1:
        pa, pm, pl = (
            workspace
            if workspace is not None
            else _get_split_kv_scratch(
                query.device, heads, head_dim, total_q, splits, "token", cap_flag
            )
        )
    else:
        pa = pm = pl = output
    launch_tle_k8v4_decode_1w(
        query,
        key_cache,
        value_cache,
        query_start_loc,
        seq_lens,
        block_table,
        ks,
        vs,
        output,
        pa,
        pm,
        pl,
        kc_strides=kc_s,
        vc_strides=vc_s,
        ks_strides=ss,
        vs_strides=ts,
        sm_scale_log2e=scale_log2e,
        splits=splits,
        block_n=block_n,
        max_query_len=max_query_len,
        num_seqs=sequences,
        total_q=total_q,
        num_heads=heads,
        num_kv_heads=kv_heads,
        gqa=gqa,
        filter_decode_only=False,
        packed_bf16x2=packed_bf16x2,
        wide_kv=wide,
        adaptive_splits=(bool(adaptive_splits) and is_decode and splits >= 8),
        int8_kv=int8,
        use_k8v4=v_is_int4_packed,
    )
    return output


def paged_gqa_decode_attention_quant(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    sm_scale_log2e: float,
    key_scale: torch.Tensor | None = None,
    value_scale: torch.Tensor | None = None,
    is_capturing: bool = False,
    kc_strides: tuple[int, int, int, int],
    vc_strides: tuple[int, int, int, int],
    ks_strides: tuple[int, int, int],
    vs_strides: tuple[int, int, int],
    wide_kv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Pure-Decode Paged GQA + Split-K LSE Merge + Per-Token INT8 Quantization."""
    total_q, heads, head_dim = (
        int(query.shape[0]),
        int(query.shape[1]),
        int(query.shape[2]),
    )
    kv_heads = int(key_cache.shape[2])
    gqa, sequences = heads // kv_heads, int(query_start_loc.numel() - 1)
    int8 = key_cache.dtype == torch.int8
    v_is_int4_packed = int8 and (value_cache.shape[-1] * 2 == head_dim)
    packed_bf16x2 = int8 and key_scale is not None and key_scale.dtype == torch.int32
    ks, vs = (
        (key_scale, key_scale if packed_bf16x2 else value_scale)
        if int8
        else (query, query)
    )
    splits, block_n = select_decode_splits(sequences, int8, v_is_int4_packed, kv_heads)
    k_tot = heads * head_dim
    can_fuse_mq = (
        splits > 1
        and (heads & (heads - 1)) == 0
        and (k_tot & (k_tot - 1)) == 0
        and (splits & (splits - 1)) == 0
        and k_tot <= 4096
        and splits * k_tot <= 65536
        and total_q == sequences
    )
    if not can_fuse_mq:
        out = paged_gqa_attention(
            query,
            key_cache,
            value_cache,
            query_start_loc,
            seq_lens,
            block_table,
            max_query_len=1,
            sm_scale_log2e=sm_scale_log2e,
            key_scale=key_scale,
            value_scale=value_scale,
            is_capturing=is_capturing,
            kc_strides=kc_strides,
            vc_strides=vc_strides,
            ks_strides=ks_strides,
            vs_strides=vs_strides,
            wide_kv=wide_kv,
        )
        return quant_input(out.view(total_q, k_tot), False, 1)

    out_q, out_s = _alloc_q_and_s(query, total_q, k_tot, 1)
    pa, pm, pl = _get_split_kv_scratch(
        query.device, heads, head_dim, total_q, splits, "token", is_capturing
    )
    launch_tle_k8v4_decode_1w(
        query,
        key_cache,
        value_cache,
        query_start_loc,
        seq_lens,
        block_table,
        ks,
        vs,
        query,
        pa,
        pm,
        pl,
        kc_strides=kc_strides,
        vc_strides=vc_strides,
        ks_strides=ks_strides,
        vs_strides=vs_strides,
        sm_scale_log2e=sm_scale_log2e,
        splits=splits,
        block_n=block_n,
        max_query_len=1,
        num_seqs=sequences,
        total_q=total_q,
        num_heads=heads,
        num_kv_heads=kv_heads,
        gqa=gqa,
        filter_decode_only=False,
        packed_bf16x2=packed_bf16x2,
        wide_kv=wide_kv,
        adaptive_splits=(splits >= 8),
        int8_kv=int8,
        use_k8v4=v_is_int4_packed,
        out_q=out_q,
        out_s=out_s,
    )
    return out_q, out_s


@torch.no_grad()
def prepare_attention_kernels(
    device: torch.device,
    *,
    num_heads: int = 20,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    use_k8v4: bool = True,
    has_qk_norm: bool = False,
) -> None:
    """Pre-compile and bind `FastKernelLauncher` handles for Decode, Mixed, Prefill, and Cache Write."""
    if (
        head_dim not in _SUPPORTED_HEAD_DIMS
        or num_kv_heads <= 0
        or num_heads % num_kv_heads != 0
        or not (1 <= num_heads // num_kv_heads <= 32)
    ):
        return
    prewarm_attention_scratch(device, num_heads, head_dim)
    num_blocks = 160
    if use_k8v4:
        pb = compute_k8v4_page_bytes(16, num_kv_heads, head_dim)
        raw_u8 = torch.zeros((num_blocks * pb,), dtype=torch.uint8, device=device)
        kv_3p = torch.as_strided(
            raw_u8.view(torch.int8),
            size=(num_blocks, 3, 16, num_kv_heads, head_dim // 2),
            stride=(
                pb,
                16 * num_kv_heads * (head_dim // 2),
                num_kv_heads * (head_dim // 2),
                head_dim // 2,
                1,
            ),
        )
        kc, vc, _, _, ps = carve_k8v4_kv_and_scale_views(kv_3p)
        ks = vs = ps
    else:
        kc = torch.zeros(
            (num_blocks, 16, num_kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        vc, ks, vs = torch.zeros_like(kc), None, None

    max_prewarm_tok = 512 if (num_heads >= 16 and num_kv_heads <= 2) else 64
    qkv_buf = torch.zeros(
        (max_prewarm_tok, (num_heads + 2 * num_kv_heads) * head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    q_s = qkv_buf[:, : num_heads * head_dim].view(max_prewarm_tok, num_heads, head_dim)
    k_s = qkv_buf[:, num_heads * head_dim : (num_heads + num_kv_heads) * head_dim].view(
        max_prewarm_tok, num_kv_heads, head_dim
    )
    v_s = qkv_buf[:, (num_heads + num_kv_heads) * head_dim :].view(
        max_prewarm_tok, num_kv_heads, head_dim
    )
    q_c = torch.zeros(
        (max_prewarm_tok, num_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    slots_pw = torch.arange(max_prewarm_tok, dtype=torch.int64, device=device)
    pos, cs = (slots_pw & 63), torch.ones(
        (64, head_dim), dtype=torch.bfloat16, device=device
    )
    qn_w = (
        torch.ones((head_dim,), dtype=torch.bfloat16, device=device)
        if has_qk_norm
        else None
    )
    prewarm_toks = (1, 8, 16, 512) if max_prewarm_tok == 512 else (1, 8, 16)
    for n_tok in prewarm_toks:
        reshape_and_cache_k8v4(
            k_s[:n_tok],
            v_s[:n_tok],
            kc,
            vc,
            slots_pw[:n_tok],
            k_scale_cache=ks,
            v_scale_cache=vs,
            query=q_s[:n_tok],
            query_out=q_c[:n_tok],
            positions=pos[:n_tok],
            cos_sin_cache=cs,
        )
        if qn_w is not None:
            reshape_and_cache_k8v4(
                k_s[:n_tok],
                v_s[:n_tok],
                kc,
                vc,
                slots_pw[:n_tok],
                k_scale_cache=ks,
                v_scale_cache=vs,
                query=q_s[:n_tok],
                query_out=q_c[:n_tok],
                positions=pos[:n_tok],
                cos_sin_cache=cs,
                q_norm_weight=qn_w,
                k_norm_weight=qn_w,
            )
    bt64 = torch.zeros((64, 32), dtype=torch.int32, device=device)
    sl64 = torch.full((64,), 16, dtype=torch.int32, device=device)
    kc_s, vc_s = tuple(int(x) for x in kc.stride()), tuple(int(x) for x in vc.stride())
    ks_s = tuple(int(x) for x in ks.stride()) if ks is not None else (0, 0, 0)
    sm_log2e = (head_dim**-0.5) * RCP_LN2
    for n_seq in (1, 2, 4, 8, 16, 32, 64):
        cu_d = torch.arange(n_seq + 1, dtype=torch.int32, device=device)
        paged_gqa_attention(
            q_c[:n_seq],
            kc,
            vc,
            cu_d,
            sl64[:n_seq],
            bt64[:n_seq],
            max_query_len=1,
            key_scale=ks,
            value_scale=vs,
        )
        if (num_heads & (num_heads - 1)) == 0 and (
            (num_heads * head_dim) & ((num_heads * head_dim) - 1)
        ) == 0:
            paged_gqa_decode_attention_quant(
                q_c[:n_seq],
                kc,
                vc,
                cu_d,
                sl64[:n_seq],
                bt64[:n_seq],
                sm_scale_log2e=sm_log2e,
                key_scale=ks,
                value_scale=vs,
                kc_strides=kc_s,
                vc_strides=vc_s,
                ks_strides=ks_s,
                vs_strides=(0, 0, 0),
            )
    paged_gqa_attention(
        q_c[:16],
        kc,
        vc,
        torch.tensor([0, 16], dtype=torch.int32, device=device),
        sl64[:1],
        bt64[:1],
        max_query_len=16,
        key_scale=ks,
        value_scale=vs,
    )
    cu_m = torch.tensor([0, 1, 16], dtype=torch.int32, device=device)
    paged_gqa_attention(
        q_c[:16],
        kc,
        vc,
        cu_m,
        sl64[:2],
        bt64[:2],
        max_query_len=15,
        key_scale=ks,
        value_scale=vs,
        compact=True,
        num_prefills=1,
        max_prefill_seq_len=16,
        prefill_seq_idx=1,
    )
    if max_prewarm_tok == 512:
        bt_hyb = torch.zeros((2, 160), dtype=torch.int32, device=device)
        sl_hyb = torch.tensor([16, 2560], dtype=torch.int32, device=device)
        paged_gqa_attention(
            q_c[:384],
            kc,
            vc,
            torch.tensor([0, 384], dtype=torch.int32, device=device),
            sl_hyb[1:2],
            bt_hyb[:1],
            max_query_len=384,
            max_seq_len=2560,
            key_scale=ks,
            value_scale=vs,
        )
        cu_hyb_m = torch.tensor([0, 1, 385], dtype=torch.int32, device=device)
        paged_gqa_attention(
            q_c[:385],
            kc,
            vc,
            cu_hyb_m,
            sl_hyb,
            bt_hyb,
            max_query_len=384,
            max_seq_len=2560,
            key_scale=ks,
            value_scale=vs,
            compact=True,
            num_prefills=1,
            max_prefill_seq_len=2560,
            prefill_seq_idx=1,
            num_decodes=1,
            max_decode_seq_len=16,
            mean_decode_seq_len=16,
        )


__all__ = [
    "build_k8v8_tail_scale_views",
    "carve_k8v4_kv_and_scale_views",
    "compute_bf16x2_page_tail_bytes",
    "compute_k8v4_page_bytes",
    "launch_tle_k8v4_decode_1w",
    "launch_two_stage_int8_prefill_attn",
    "paged_gqa_attention",
    "paged_gqa_attention_workspace",
    "paged_gqa_decode_attention_quant",
    "prepare_attention_kernels",
    "prewarm_attention_scratch",
    "reshape_and_cache_flash",
    "reshape_and_cache_k8v4",
]
