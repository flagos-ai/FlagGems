# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure Triton + FlagTree 0.7.0 TLE Top-P, Gumbel-Max, and Greedy sampler for Iluvatar CoreX.

Algorithmic & Microarchitectural Design (`ivcore11`, `16 MiB L2`):
  1. Markov Inequality Overflow-Free Single-Pass Filter (`sum_all / (SMEM_CAND_CAP - 4)`):
     For non-negative unnormalized probabilities summing to `sum_all`, Markov's inequality
     guarantees that strictly fewer than `SMEM_CAND_CAP - 4` tokens can exceed weight
     `w_thr = sum_all / (SMEM_CAND_CAP - 4)`. Whenever the Top-P nucleus contains at most
     `SMEM_CAND_CAP - 4` (`2044`) tokens (>99.9% of LLM steps), a single pass into TLE
     shared memory (`SMEM_CAND_CAP = 2048`) captures the entire nucleus without overflowing;
     high-entropy flat distributions fall back to a 2-pass 512-bin `tle.cumsum` histogram refiner.
  2. L2 Cache Residency (`8.35-8.97 MB < 16 MB L2`, `CACHE_MOD=""`):
     For typical LLM batch sizes (`B <= 64`, `vocab_size ~ 73K-136K` in BF16, ~8.35-9.0 MiB),
     the entire logits matrix fits inside BI-V150's 16 MiB L2 cache (`1.31 TB/s`). Omitting
     `.cv` cache-bypass modifiers on multi-pass Top-P (`vocab_size <= 262144`) keeps Pass-1
     logits hot in L2 for Pass-2 candidate extraction instead of re-reading `409.6 GB/s` HBM.
  3. Pure-Register Binary-Search Nucleus Cutoff + Gumbel-Max Sampling:
     Loads the compacted `<= 2048` shared-memory candidates into VGPRs (`y0, i0`), finds the
     exact Top-P threshold and tie-breaking token index via 24-iteration register binary search
     (zero sorting networks), and samples in one pass via the Gumbel-Max trick
     `argmax_i (y_i - log2(-log2(u_i)))`.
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
    fast_launch_available,
    int_align_spec,
)

_SAMPLING_EPS, _Q_RING_SIZE, _Q_RING_MASK = 1e-5, 2, 1
_Q_NOISE_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_SPLITV_WS_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}
_GRAPH_SEED_CACHE: dict[torch.device, torch.Tensor] = {}
_SV_TRIPLE_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
_FP1_PAIR_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}
_HOST_STEP_COUNTER: int = 1000003


def _get_q_noise_buf(
    device: torch.device,
    batch_size: int,
    generators: dict[int, torch.Generator] | None = None,
) -> tuple[torch.Tensor, int]:
    """Return a cached per-row 2-word uniform noise buffer `(buf, _Q_RING_MASK)` for seeded Philox XOR."""
    cap = max(64, triton.next_power_of_2(max(batch_size, 1)))
    buf = _Q_NOISE_CACHE.get((device, cap))
    capturing = torch.cuda.is_current_stream_capturing()
    if buf is None:
        buf = torch.empty(
            (cap, _Q_RING_SIZE), dtype=torch.float32, device=device
        ).uniform_(1e-6, 1.0)
        _Q_NOISE_CACHE[(device, cap)] = buf
    elif not capturing and (not generators or len(generators) != batch_size):
        buf[:batch_size, :2].uniform_(1e-6, 1.0)
    if generators and not capturing:
        for i, gen in generators.items():
            if i < batch_size:
                buf[i, :2].uniform_(1e-6, 1.0, generator=gen)
    return buf, _Q_RING_MASK


def _get_splitv_ws(device: torch.device) -> dict[str, torch.Tensor]:
    """Return lazily allocated Split-V scratch tensors (`pmax`, `psum`, `pamax`, candidate arrays)."""
    if (ws := _SPLITV_WS_CACHE.get(device)) is None:
        n_sv, n_cand = 256, 256 * 512
        ws = {
            "pmax": torch.empty((n_sv,), dtype=torch.float32, device=device),
            "psum": torch.empty((n_sv,), dtype=torch.float32, device=device),
            "pamax": torch.empty((n_sv,), dtype=torch.int32, device=device),
            "cy": torch.empty((n_cand,), dtype=torch.float32, device=device),
            "ci": torch.empty((n_cand,), dtype=torch.int32, device=device),
            "cnt": torch.empty((n_sv,), dtype=torch.int32, device=device),
            "mass": torch.empty((n_sv,), dtype=torch.float32, device=device),
        }
        _SPLITV_WS_CACHE[device] = ws
    return ws


def _get_graph_seed_buf(device: torch.device) -> torch.Tensor:
    """Return the device-resident int64 step seed mutated in-place during CUDAGraph replay."""
    if (buf := _GRAPH_SEED_CACHE.get(device)) is None:
        buf = _GRAPH_SEED_CACHE.setdefault(
            device, torch.tensor([1000003], dtype=torch.int64, device=device)
        )
    return buf


def fl_apply_temperature(
    logits: torch.Tensor, temp: torch.Tensor, all_random: bool
) -> torch.Tensor:
    """Scale `logits` in-place by per-row `temp`, clamping greedy rows (`temp < 1e-5`) to 1.0."""
    if logits.shape[0] == 0:
        return logits
    return logits.div_(
        (
            temp if all_random else torch.where(temp < _SAMPLING_EPS, 1.0, temp)
        ).unsqueeze(dim=1)
    )


@triton.jit
def _gumbel_score_vec(
    y_rel, keep, idx, q_row_ptr, row_seed, USE_Q_BUF: tl.constexpr, Q_MASK: tl.constexpr
):
    """Compute base-2 Gumbel-Max score `y_rel - log2(-log2(u))` (or exponential noise from `q_row_ptr`)."""
    if USE_Q_BUF and (Q_MASK == 0):
        return tl.where(
            keep,
            y_rel
            - tl.log2(
                tl.maximum(
                    tl.load(q_row_ptr + idx, mask=keep, other=1.0).to(tl.float32), 1e-30
                )
            ),
            -float("inf"),
        )
    u = tl.maximum(tl.rand(row_seed, idx.to(tl.uint32), n_rounds=7), 1e-30)
    return tl.where(keep, y_rel - tl.log2(-tl.log2(u)), -float("inf"))


@triton.jit
def _fl_greedy_or_gumbel_kernel(
    LOGITS_PTR,
    STRIDE_B,
    Q_PTR,
    STRIDE_QB,
    TEMP_PTR,
    PART_SC_PTR,
    PART_ID_PTR,
    OUT_TOKENS_PTR,
    PHILOX_SEED,
    PHILOX_SEED_PTR,
    VOCAB_SIZE: tl.constexpr,
    SPLIT_V: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MODE: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    PURE_GREEDY: tl.constexpr,
    USE_Q_BUF: tl.constexpr,
    Q_MASK: tl.constexpr,
    HAS_SEED_PTR: tl.constexpr,
    CACHE_MOD: tl.constexpr,
):
    """Fused greedy argmax / Gumbel-Max kernel (`MODE=0`: 1D, `MODE=1`: Split-V partial, `MODE=2`: Split-V reduce)."""
    row_idx = tl.program_id(0)
    if MODE == 2:
        # Stage-2 reduction across `SPLIT_V` partial winners with smallest-index tie-breaking.
        sv_offs = tl.arange(0, SPLIT_V)
        part_sc, sv_idx = tl.load(PART_SC_PTR + row_idx * SPLIT_V + sv_offs), tl.load(
            PART_ID_PTR + row_idx * SPLIT_V + sv_offs
        )
        max_sc = tl.max(part_sc, axis=0)
        win = tl.min(tl.where(part_sc == max_sc, sv_idx, VOCAB_SIZE), axis=0)
        tl.store(
            OUT_TOKENS_PTR + row_idx,
            tl.where(max_sc == -float("inf"), 0, win).to(
                OUT_TOKENS_PTR.dtype.element_ty
            ),
        )
    else:
        LOG2E: tl.constexpr = 1.4426950408889634
        if MODE == 1:
            sv, chunk_v = tl.program_id(1), tl.cdiv(VOCAB_SIZE, SPLIT_V)
            start_v, end_v, n_tiles = (
                sv * chunk_v,
                tl.minimum((sv + 1) * chunk_v, VOCAB_SIZE),
                tl.cdiv(chunk_v, BLOCK_SIZE),
            )
        else:
            sv, start_v, end_v, n_tiles = (
                0,
                0,
                VOCAB_SIZE,
                tl.cdiv(VOCAB_SIZE, BLOCK_SIZE),
            )
        if PURE_GREEDY:
            is_greedy, inv_t_log2e = True, LOG2E
        elif HAS_TEMP:
            t_val = tl.load(TEMP_PTR + row_idx).to(tl.float32)
            is_greedy = t_val < 1e-5
            inv_t_log2e = tl.where(is_greedy, LOG2E, LOG2E / t_val)
        else:
            is_greedy, inv_t_log2e = False, LOG2E

        row_ptr, offs = LOGITS_PTR + row_idx * STRIDE_B, tl.arange(0, BLOCK_SIZE)
        v_best_sc, v_best_id = tl.full(
            (BLOCK_SIZE,), -float("inf"), tl.float32
        ), tl.full((BLOCK_SIZE,), VOCAB_SIZE, tl.int32)
        if is_greedy:
            for t in range(n_tiles):
                idx = start_v + t * BLOCK_SIZE + offs
                x = tl.load(
                    row_ptr + idx,
                    mask=idx < end_v,
                    other=-float("inf"),
                    cache_modifier=CACHE_MOD,
                ).to(tl.float32)
                better = x > v_best_sc
                v_best_sc, v_best_id = tl.where(better, x, v_best_sc), tl.where(
                    better, idx, v_best_id
                )
        else:
            q_row_ptr = Q_PTR + row_idx * STRIDE_QB if USE_Q_BUF else LOGITS_PTR
            base_seed = (
                tl.load(PHILOX_SEED_PTR).to(tl.uint64)
                if HAS_SEED_PTR
                else PHILOX_SEED.to(tl.uint64)
            )
            if USE_Q_BUF and (Q_MASK > 0):
                s0, s1 = tl.load(q_row_ptr).to(tl.uint32, bitcast=True).to(
                    tl.uint64
                ), tl.load(q_row_ptr + 1).to(tl.uint32, bitcast=True).to(tl.uint64)
                base_seed = base_seed ^ (s0 | (s1 << 32))
            row_seed = base_seed + row_idx.to(tl.uint64) * 0x9E3779B97F4A7C15
            for t in range(n_tiles):
                idx = start_v + t * BLOCK_SIZE + offs
                y = (
                    tl.load(
                        row_ptr + idx,
                        mask=idx < end_v,
                        other=-float("inf"),
                        cache_modifier=CACHE_MOD,
                    ).to(tl.float32)
                    * inv_t_log2e
                )
                sc = _gumbel_score_vec(
                    y, y > -float("inf"), idx, q_row_ptr, row_seed, USE_Q_BUF, Q_MASK
                )
                better = sc > v_best_sc
                v_best_sc, v_best_id = tl.where(better, sc, v_best_sc), tl.where(
                    better, idx, v_best_id
                )
        max_sc = tl.max(v_best_sc, axis=0)
        win = tl.min(tl.where(v_best_sc == max_sc, v_best_id, VOCAB_SIZE), axis=0)
        if MODE == 1:
            tl.store(PART_SC_PTR + row_idx * SPLIT_V + sv, max_sc)
            tl.store(PART_ID_PTR + row_idx * SPLIT_V + sv, win)
        else:
            tl.store(
                OUT_TOKENS_PTR + row_idx,
                tl.where(max_sc == -float("inf"), 0, win).to(
                    OUT_TOKENS_PTR.dtype.element_ty
                ),
            )


@triton.jit
def _tle_splitv_topp_part_kernel(
    LOGITS_PTR,
    STRIDE_B,
    Q_PTR,
    STRIDE_QB,
    P_PTR,
    TEMP_PTR,
    PART_MAX_PTR,
    PART_SUM_PTR,
    PART_AMAX_PTR,
    G_CAND_Y_PTR,
    G_CAND_IDX_PTR,
    G_SV_CNT_PTR,
    G_SV_MASS_PTR,
    PHILOX_SEED,
    PHILOX_SEED_PTR,
    VOCAB_SIZE: tl.constexpr,
    SPLIT_V: tl.constexpr,
    SV_CAND_CAP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    STAGE: tl.constexpr,
    HAS_P: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    USE_Q_BUF: tl.constexpr,
    Q_MASK: tl.constexpr,
    HAS_SEED_PTR: tl.constexpr,
):
    """Split-V Top-P partition kernel (`STAGE=1`: partial max/sum/argmax, `STAGE=2`: candidate extraction)."""
    LOG2E: tl.constexpr = 1.4426950408889634
    row_idx, sv, chunk_v = (
        tl.program_id(0),
        tl.program_id(1),
        tl.cdiv(VOCAB_SIZE, SPLIT_V),
    )
    start_v, end_v = sv * chunk_v, tl.minimum((sv + 1) * chunk_v, VOCAB_SIZE)
    offs, n_tiles, row_ptr = (
        tl.arange(0, BLOCK_SIZE),
        tl.cdiv(chunk_v, BLOCK_SIZE),
        LOGITS_PTR + row_idx * STRIDE_B,
    )
    if HAS_TEMP:
        t_val = tl.load(TEMP_PTR + row_idx).to(tl.float32)
        is_greedy = t_val < 1e-5
        inv_t_log2e = tl.where(is_greedy, 1.0, LOG2E / t_val)
    else:
        is_greedy, inv_t_log2e = False, LOG2E

    if STAGE == 1:
        v_max, v_sum, v_idx = (
            tl.full((BLOCK_SIZE,), -float("inf"), tl.float32),
            tl.zeros((BLOCK_SIZE,), tl.float32),
            tl.full((BLOCK_SIZE,), VOCAB_SIZE, tl.int32),
        )
        for t in range(n_tiles):
            idx = start_v + t * BLOCK_SIZE + offs
            y = (
                tl.load(row_ptr + idx, mask=idx < end_v, other=-float("inf")).to(
                    tl.float32
                )
                * inv_t_log2e
            )
            better = y > v_max
            v_idx, new_max = tl.where(better, idx, v_idx), tl.where(better, y, v_max)
            safe_new = tl.where(new_max == -float("inf"), 0.0, new_max)
            v_sum = v_sum * tl.exp2(v_max - safe_new) + tl.where(
                (y > -float("inf")) & (not is_greedy), tl.exp2(y - safe_new), 0.0
            )
            v_max = new_max
        pmax = tl.max(v_max, axis=0)
        psum = tl.where(
            (pmax == -float("inf")) | is_greedy,
            0.0,
            tl.sum(
                tl.where(v_max > -float("inf"), v_sum * tl.exp2(v_max - pmax), 0.0),
                axis=0,
            ),
        )
        slot = row_idx * SPLIT_V + sv
        tl.store(PART_MAX_PTR + slot, pmax)
        tl.store(PART_SUM_PTR + slot, psum)
        tl.store(
            PART_AMAX_PTR + slot,
            tl.min(tl.where(v_max == pmax, v_idx, VOCAB_SIZE), axis=0),
        )
    else:
        sv_offs = tl.arange(0, SPLIT_V)
        pmax_v, psum_v = tl.load(PART_MAX_PTR + row_idx * SPLIT_V + sv_offs), tl.load(
            PART_SUM_PTR + row_idx * SPLIT_V + sv_offs
        )
        row_max_y = tl.max(pmax_v, axis=0)
        if (row_max_y == -float("inf")) | is_greedy:
            tl.store(G_SV_CNT_PTR + row_idx * SPLIT_V + sv, 0)
            tl.store(G_SV_MASS_PTR + row_idx * SPLIT_V + sv, 0.0)
            return
        p_val = tl.load(P_PTR + row_idx).to(tl.float32) if HAS_P else 1.0
        sum_all = tl.sum(
            tl.where(pmax_v > -float("inf"), psum_v * tl.exp2(pmax_v - row_max_y), 0.0),
            axis=0,
        )
        if p_val * sum_all <= 0.99995:
            tl.store(G_SV_CNT_PTR + row_idx * SPLIT_V + sv, 0)
            tl.store(G_SV_MASS_PTR + row_idx * SPLIT_V + sv, 0.0)
            return

        s_cnt = tle.gpu.alloc(
            [1],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        cnt_ptr = tle.gpu.local_ptr(s_cnt, (0,))
        tl.store(cnt_ptr + offs, 0, mask=offs < 1)
        tl.debug_barrier()
        w_thr = tl.minimum(
            tl.maximum(sum_all - 1.0, 1e-6) * (1.0 / 4096.0),
            tl.maximum((1.0 - p_val) * sum_all, 1e-6) * (1.0 / 2048.0),
        )
        theta_try, cand_base = (
            row_max_y + tl.log2(tl.maximum(w_thr, 1e-30)),
            (row_idx * SPLIT_V + sv) * SV_CAND_CAP,
        )
        v_sv_mass, cnt_ptrs, ones_i32 = (
            tl.zeros((BLOCK_SIZE,), tl.float32),
            cnt_ptr + tl.zeros((BLOCK_SIZE,), tl.int32),
            tl.full((BLOCK_SIZE,), 1, tl.int32),
        )
        for t in range(n_tiles):
            idx = start_v + t * BLOCK_SIZE + offs
            mask = idx < end_v
            y = (
                tl.load(row_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
                * inv_t_log2e
            )
            take_fast = (y > theta_try) & mask
            pos_sv = tl.atomic_add(
                cnt_ptrs, ones_i32, mask=take_fast, sem="relaxed", scope="cta"
            )
            sv_store = take_fast & (pos_sv < SV_CAND_CAP)
            tl.store(G_CAND_Y_PTR + cand_base + pos_sv, y, mask=sv_store)
            tl.store(G_CAND_IDX_PTR + cand_base + pos_sv, idx, mask=sv_store)
            v_sv_mass += tl.where(sv_store, tl.exp2(y - row_max_y), 0.0)
        tl.debug_barrier()
        raw_sv_cnt = tl.load(cnt_ptr)
        tl.store(
            G_SV_CNT_PTR + row_idx * SPLIT_V + sv,
            tl.where(raw_sv_cnt > SV_CAND_CAP, -1, raw_sv_cnt),
        )
        tl.store(G_SV_MASS_PTR + row_idx * SPLIT_V + sv, tl.sum(v_sv_mass, axis=0))


@triton.jit
def _tle_topp_gumbel_kernel(
    LOGITS_PTR,
    STRIDE_B,
    Q_PTR,
    STRIDE_QB,
    P_PTR,
    TEMP_PTR,
    PART_MAX_PTR,
    PART_SUM_PTR,
    PART_AMAX_PTR,
    G_CAND_Y_PTR,
    G_CAND_IDX_PTR,
    G_SV_CNT_PTR,
    G_SV_MASS_PTR,
    OUT_TOKENS_PTR,
    PHILOX_SEED,
    PHILOX_SEED_PTR,
    VOCAB_SIZE: tl.constexpr,
    SPLIT_V: tl.constexpr,
    SV_CAND_CAP: tl.constexpr,
    SCAN_BS: tl.constexpr,
    EP_BS: tl.constexpr,
    SMEM_CAND_CAP: tl.constexpr,
    IS_SPLITV_STAGE3: tl.constexpr,
    HAS_P: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    USE_Q_BUF: tl.constexpr,
    Q_MASK: tl.constexpr,
    HAS_SEED_PTR: tl.constexpr,
    CACHE_MOD: tl.constexpr,
):
    """Main TLE Top-P + Gumbel-Max sampler (single-pass Markov filter,
    512-bin histogram fallback, register bisection).
    """
    LOG2E: tl.constexpr = 1.4426950408889634
    NUM_BINS: tl.constexpr = 512
    row_idx = tl.program_id(0)
    row_ptr, p_val = LOGITS_PTR + row_idx * STRIDE_B, (
        tl.load(P_PTR + row_idx).to(tl.float32) if HAS_P else 1.0
    )
    if HAS_TEMP:
        t_val = tl.load(TEMP_PTR + row_idx).to(tl.float32)
        is_greedy = t_val < 1e-5
        inv_t_log2e = tl.where(is_greedy, 1.0, LOG2E / t_val)
    else:
        is_greedy, inv_t_log2e = False, LOG2E

    offs, n_blocks = tl.arange(0, SCAN_BS), tl.cdiv(VOCAB_SIZE, SCAN_BS)
    if IS_SPLITV_STAGE3:
        sv_offs = tl.arange(0, SPLIT_V)
        pmax_v, psum_v, pamax_v = (
            tl.load(PART_MAX_PTR + row_idx * SPLIT_V + sv_offs),
            tl.load(PART_SUM_PTR + row_idx * SPLIT_V + sv_offs),
            tl.load(PART_AMAX_PTR + row_idx * SPLIT_V + sv_offs),
        )
        row_max_y = tl.max(pmax_v, axis=0)
        if row_max_y == -float("inf"):
            tl.store(
                OUT_TOKENS_PTR + row_idx,
                tl.zeros((), dtype=OUT_TOKENS_PTR.dtype.element_ty),
            )
            return
        top1_idx = tl.min(tl.where(pmax_v == row_max_y, pamax_v, VOCAB_SIZE), axis=0)
        if is_greedy:
            tl.store(
                OUT_TOKENS_PTR + row_idx, top1_idx.to(OUT_TOKENS_PTR.dtype.element_ty)
            )
            return
        sum_all = tl.sum(
            tl.where(pmax_v > -float("inf"), psum_v * tl.exp2(pmax_v - row_max_y), 0.0),
            axis=0,
        )
    else:
        v_max, v_sum, v_amax_idx = (
            tl.full((SCAN_BS,), -float("inf"), tl.float32),
            tl.zeros((SCAN_BS,), tl.float32),
            tl.full((SCAN_BS,), VOCAB_SIZE, tl.int32),
        )
        for b in range(n_blocks):
            idx = b * SCAN_BS + offs
            y = (
                tl.load(
                    row_ptr + idx,
                    mask=idx < VOCAB_SIZE,
                    other=-float("inf"),
                    cache_modifier=CACHE_MOD,
                ).to(tl.float32)
                * inv_t_log2e
            )
            better = y > v_max
            v_amax_idx, new_max = tl.where(better, idx, v_amax_idx), tl.where(
                better, y, v_max
            )
            safe_new = tl.where(new_max == -float("inf"), 0.0, new_max)
            v_sum = v_sum * tl.exp2(v_max - safe_new) + tl.where(
                (y > -float("inf")) & (not is_greedy), tl.exp2(y - safe_new), 0.0
            )
            v_max = new_max
        row_max_y = tl.max(v_max, axis=0)
        if row_max_y == -float("inf"):
            tl.store(
                OUT_TOKENS_PTR + row_idx,
                tl.zeros((), dtype=OUT_TOKENS_PTR.dtype.element_ty),
            )
            return
        top1_idx = tl.min(tl.where(v_max == row_max_y, v_amax_idx, VOCAB_SIZE), axis=0)
        if is_greedy:
            tl.store(
                OUT_TOKENS_PTR + row_idx, top1_idx.to(OUT_TOKENS_PTR.dtype.element_ty)
            )
            return
        sum_all = tl.sum(
            tl.where(v_max > -float("inf"), v_sum * tl.exp2(v_max - row_max_y), 0.0),
            axis=0,
        )

    target_mass = p_val * sum_all
    if target_mass <= 0.99995:
        tl.store(OUT_TOKENS_PTR + row_idx, top1_idx.to(OUT_TOKENS_PTR.dtype.element_ty))
        return

    q_row_ptr = Q_PTR + row_idx * STRIDE_QB if USE_Q_BUF else LOGITS_PTR
    base_seed = (
        tl.load(PHILOX_SEED_PTR).to(tl.uint64)
        if HAS_SEED_PTR
        else PHILOX_SEED.to(tl.uint64)
    )
    if USE_Q_BUF and (Q_MASK > 0):
        s0, s1 = tl.load(q_row_ptr).to(tl.uint32, bitcast=True).to(tl.uint64), tl.load(
            q_row_ptr + 1
        ).to(tl.uint32, bitcast=True).to(tl.uint64)
        base_seed = base_seed ^ (s0 | (s1 << 32))
    row_seed = base_seed + row_idx.to(tl.uint64) * 0x9E3779B97F4A7C15
    ep_offs, n_ep_blocks = tl.arange(0, EP_BS), tl.cdiv(VOCAB_SIZE, EP_BS)

    if p_val >= 1.0:
        v_best_sc, v_best_id = tl.full((EP_BS,), -float("inf"), tl.float32), tl.full(
            (EP_BS,), VOCAB_SIZE, tl.int32
        )
        for b in range(n_ep_blocks):
            idx = b * EP_BS + ep_offs
            y = (
                tl.load(
                    row_ptr + idx,
                    mask=idx < VOCAB_SIZE,
                    other=-float("inf"),
                    cache_modifier=CACHE_MOD,
                ).to(tl.float32)
                * inv_t_log2e
            )
            sc = _gumbel_score_vec(
                y - row_max_y,
                y > -float("inf"),
                idx,
                q_row_ptr,
                row_seed,
                USE_Q_BUF,
                Q_MASK,
            )
            better = sc > v_best_sc
            v_best_sc, v_best_id = tl.where(better, sc, v_best_sc), tl.where(
                better, idx, v_best_id
            )
        max_sc = tl.max(v_best_sc, axis=0)
        tl.store(
            OUT_TOKENS_PTR + row_idx,
            tl.min(tl.where(v_best_sc == max_sc, v_best_id, VOCAB_SIZE), axis=0).to(
                OUT_TOKENS_PTR.dtype.element_ty
            ),
        )
        return

    s_hist = tle.gpu.alloc(
        [NUM_BINS],
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_cand_y = tle.gpu.alloc(
        [SMEM_CAND_CAP],
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_cand_idx = tle.gpu.alloc(
        [SMEM_CAND_CAP],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    s_cnt = tle.gpu.alloc(
        [1], dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False
    )
    hist_base_ptr, cand_y_base_ptr, cand_idx_base_ptr, cnt_ptr = (
        tle.gpu.local_ptr(s_hist, (0,)),
        tle.gpu.local_ptr(s_cand_y, (0,)),
        tle.gpu.local_ptr(s_cand_idx, (0,)),
        tle.gpu.local_ptr(s_cnt, (0,)),
    )

    above_max_sc, above_win_id, rem_target = -float("inf"), VOCAB_SIZE, target_mass
    theta_try, smem_mass, no_overflow = row_max_y, 0.0, False
    if IS_SPLITV_STAGE3:
        sv_offs = tl.arange(0, SPLIT_V)
        sv_cnt_v, sv_mass_v = tl.load(
            G_SV_CNT_PTR + row_idx * SPLIT_V + sv_offs
        ), tl.load(G_SV_MASS_PTR + row_idx * SPLIT_V + sv_offs)
        tot_fast_mass, tot_fast_cnt = tl.sum(sv_mass_v, axis=0), tl.sum(
            tl.maximum(sv_cnt_v, 0), axis=0
        )
        fast_done, n_cand_ep = (tl.min(sv_cnt_v, axis=0) >= 0) & (
            tot_fast_mass >= target_mass
        ) & (tot_fast_cnt > 0) & (tot_fast_cnt <= SMEM_CAND_CAP), 0
        if fast_done:
            cur = 0
            for s_i in range(SPLIT_V):
                c_i, c_base = (
                    tl.maximum(tl.load(G_SV_CNT_PTR + row_idx * SPLIT_V + s_i), 0),
                    (row_idx * SPLIT_V + s_i) * SV_CAND_CAP,
                )
                for cb in range(tl.cdiv(c_i, EP_BS)):
                    p = cb * EP_BS + ep_offs
                    m = p < c_i
                    tl.store(
                        cand_y_base_ptr + cur + p,
                        tl.load(G_CAND_Y_PTR + c_base + p, mask=m, other=0.0),
                        mask=m,
                    )
                    tl.store(
                        cand_idx_base_ptr + cur + p,
                        tl.load(G_CAND_IDX_PTR + c_base + p, mask=m, other=0),
                        mask=m,
                    )
                cur += c_i
            n_cand_ep = cur
            tl.debug_barrier()
    else:
        # Markov inequality bound: since `sum(exp2(y - row_max_y)) == sum_all`, at most
        # `SMEM_CAND_CAP - 5` tokens can satisfy `exp2(y - row_max_y) > sum_all / (SMEM_CAND_CAP - 4)`.
        # This guarantees `raw_smem_cnt < SMEM_CAND_CAP` without atomic buffer overflow, completing
        # Top-P candidate extraction in a single L2-resident pass whenever `smem_mass >= target_mass`.
        w_thr = sum_all * (1.0 / (SMEM_CAND_CAP - 4))
        theta_try = row_max_y + tl.log2(tl.maximum(w_thr, 1e-30))
        tl.store(cnt_ptr + ep_offs, 0, mask=ep_offs < 1)
        tl.debug_barrier()
        v_smem_mass, cnt_ptrs_wide, ones_wide = (
            tl.zeros((SCAN_BS,), tl.float32),
            cnt_ptr + tl.zeros((SCAN_BS,), tl.int32),
            tl.full((SCAN_BS,), 1, tl.int32),
        )
        for b in range(n_blocks):
            idx = b * SCAN_BS + offs
            mask = idx < VOCAB_SIZE
            y = (
                tl.load(
                    row_ptr + idx,
                    mask=mask,
                    other=-float("inf"),
                    cache_modifier=CACHE_MOD,
                ).to(tl.float32)
                * inv_t_log2e
            )
            take_fast = (y > theta_try) & mask
            pos_fast = tl.atomic_add(
                cnt_ptrs_wide, ones_wide, mask=take_fast, sem="relaxed", scope="cta"
            )
            st = take_fast & (pos_fast < SMEM_CAND_CAP)
            tl.store(cand_y_base_ptr + pos_fast, y, mask=st)
            tl.store(cand_idx_base_ptr + pos_fast, idx, mask=st)
            v_smem_mass += tl.where(
                st, tl.exp2(tl.where(st, y - row_max_y, -80.0)), 0.0
            )
        smem_mass = tl.sum(v_smem_mass, axis=0)
        tl.debug_barrier()
        raw_smem_cnt = tl.load(cnt_ptr)
        no_overflow = raw_smem_cnt <= SMEM_CAND_CAP
        fast_done = no_overflow & (smem_mass >= target_mass) & (raw_smem_cnt > 0)
        n_cand_ep = tl.minimum(raw_smem_cnt, SMEM_CAND_CAP)

    if not fast_done:
        bins_full = tl.arange(0, NUM_BINS)
        hist_vec_ptr = tle.gpu.local_ptr(s_hist, (bins_full,))
        low_y = (
            row_max_y
            + tl.log2(tl.maximum((1.0 - p_val) * sum_all, 1e-30) / VOCAB_SIZE)
            - 1e-3
        )
        high_y = tl.where(no_overflow & (not IS_SPLITV_STAGE3), theta_try, row_max_y)
        m_high_acc = tl.where(no_overflow & (not IS_SPLITV_STAGE3), smem_mass, 0.0)
        nb_f, nb_m1, refine_done = float(NUM_BINS), NUM_BINS - 1, False
        for _ref in range(2):
            if not refine_done:
                span_y = tl.maximum(high_y - low_y, 1e-5)
                inv_step = nb_f / span_y
                tl.store(hist_vec_ptr, 0.0)
                tl.debug_barrier()
                for b in range(n_blocks):
                    idx = b * SCAN_BS + offs
                    mask = idx < VOCAB_SIZE
                    y = (
                        tl.load(
                            row_ptr + idx,
                            mask=mask,
                            other=-float("inf"),
                            cache_modifier=CACHE_MOD,
                        ).to(tl.float32)
                        * inv_t_log2e
                    )
                    ib = (y > low_y) & (y <= high_y) & mask
                    bid = tl.minimum(
                        tl.maximum(((high_y - y) * inv_step).to(tl.int32), 0), nb_m1
                    )
                    tl.atomic_add(
                        hist_base_ptr + bid,
                        tl.where(ib, tl.exp2(y - row_max_y), 0.0),
                        mask=ib,
                        sem="relaxed",
                        scope="cta",
                    )
                tl.debug_barrier()
                h_vec = tl.load(hist_vec_ptr)
                excl_m, _ = tle.cumsum(h_vec, axis=0, reverse=False)
                incl_m, need_now = excl_m + h_vec, tl.maximum(
                    target_mass - m_high_acc, 1e-30
                )
                b_star = tl.min(
                    tl.where(incl_m >= need_now, bins_full, NUM_BINS), axis=0
                )
                b_star = tl.where(
                    b_star >= NUM_BINS,
                    tl.max(tl.where(h_vec > 0.0, bins_full, 0), axis=0),
                    b_star,
                )
                m_gt, m_bin = tl.sum(
                    tl.where(bins_full == b_star, excl_m, 0.0), axis=0
                ), tl.sum(tl.where(bins_full == b_star, h_vec, 0.0), axis=0)
                new_high = high_y - b_star.to(tl.float32) * (span_y / nb_f)
                new_low = tl.where(
                    b_star == nb_m1,
                    low_y,
                    high_y - (b_star + 1).to(tl.float32) * (span_y / nb_f),
                )
                m_high_acc, high_y, low_y = m_high_acc + m_gt, new_high, new_low
                if (
                    m_bin * tl.exp2(row_max_y - tl.maximum(low_y, row_max_y - 80.0))
                    <= SMEM_CAND_CAP * 0.85
                ) | ((high_y - low_y) <= 1e-4):
                    refine_done = True

        rem_target = tl.maximum(target_mass - m_high_acc, 1e-30)
        tl.store(cnt_ptr + ep_offs, 0, mask=ep_offs < 1)
        tl.debug_barrier()
        v_ab_sc, v_ab_id = tl.full((EP_BS,), -float("inf"), tl.float32), tl.full(
            (EP_BS,), VOCAB_SIZE, tl.int32
        )
        cnt_ptrs_ep, ones_ep = cnt_ptr + tl.zeros((EP_BS,), tl.int32), tl.full(
            (EP_BS,), 1, tl.int32
        )
        run_tie_mass, ep_rem_target, tie_mode = (
            0.0,
            rem_target,
            (high_y - low_y) <= 1e-4,
        )
        for b in range(n_ep_blocks):
            idx = b * EP_BS + ep_offs
            mask = idx < VOCAB_SIZE
            y = (
                tl.load(
                    row_ptr + idx,
                    mask=mask,
                    other=-float("inf"),
                    cache_modifier=CACHE_MOD,
                ).to(tl.float32)
                * inv_t_log2e
            )
            is_above, in_bstar = (y > high_y) & mask, (y > low_y) & (y <= high_y) & mask
            keep_tie, store_bs = tl.zeros((EP_BS,), tl.int1), in_bstar & (not tie_mode)
            if tie_mode & (run_tie_mass < rem_target):
                blk_m = tl.sum(tl.where(in_bstar, tl.exp2(y - row_max_y), 0.0), axis=0)
                if run_tie_mass + blk_m <= rem_target:
                    keep_tie = in_bstar
                else:
                    store_bs, ep_rem_target = in_bstar, tl.maximum(
                        rem_target - run_tie_mass, 1e-30
                    )
                run_tie_mass += blk_m
            sc = _gumbel_score_vec(
                y - row_max_y,
                is_above | keep_tie,
                idx,
                q_row_ptr,
                row_seed,
                USE_Q_BUF,
                Q_MASK,
            )
            bet = sc > v_ab_sc
            v_ab_sc, v_ab_id = tl.where(bet, sc, v_ab_sc), tl.where(bet, idx, v_ab_id)
            pos_bs = tl.atomic_add(
                cnt_ptrs_ep, ones_ep, mask=store_bs, sem="relaxed", scope="cta"
            )
            bst = store_bs & (pos_bs < SMEM_CAND_CAP)
            tl.store(cand_y_base_ptr + pos_bs, y, mask=bst)
            tl.store(cand_idx_base_ptr + pos_bs, idx, mask=bst)
        rem_target, above_max_sc = ep_rem_target, tl.max(v_ab_sc, axis=0)
        above_win_id = tl.min(
            tl.where(v_ab_sc == above_max_sc, v_ab_id, VOCAB_SIZE), axis=0
        )
        tl.debug_barrier()
        n_cand_ep = tl.minimum(tl.load(cnt_ptr), SMEM_CAND_CAP)

    # Pure-register binary search over the `n_cand_ep <= SMEM_CAND_CAP` candidates:
    # Locates exact Top-P cutoff `y_tie` in <= 24 bisection steps, resolves duplicate-logit
    # ties via integer index binary search (`ik_max_tie`), and applies Gumbel-Max scoring.
    if n_cand_ep > 0:
        m0 = ep_offs < n_cand_ep
        y0, i0 = tl.load(
            cand_y_base_ptr + ep_offs, mask=m0, other=-float("inf")
        ), tl.load(cand_idx_base_ptr + ep_offs, mask=m0, other=VOCAB_SIZE)
        w0 = tl.where(m0, tl.exp2(y0 - row_max_y), 0.0)
        lo, hi = tl.min(tl.where(m0, y0, float("inf")), axis=0), tl.max(
            tl.where(m0, y0, -float("inf")), axis=0
        )
        need, in_bs, it = rem_target, m0, 0
        while (lo < hi) & (it < 24):
            mid = 0.5 * (lo + hi)
            if (mid <= lo) | (mid >= hi):
                it = 24
            else:
                gt_m = in_bs & (y0 > mid)
                m_gt = tl.sum(tl.where(gt_m, w0, 0.0), axis=0)
                if m_gt >= need:
                    lo, in_bs = tl.min(tl.where(gt_m, y0, hi), axis=0), gt_m
                else:
                    le_m = in_bs & (y0 <= mid)
                    need, hi, in_bs = (
                        tl.maximum(need - m_gt, 1e-30),
                        tl.max(tl.where(le_m, y0, lo), axis=0),
                        le_m,
                    )
                it += 1

        y_tie = lo
        tie0 = m0 & (y0 == y_tie)
        need_tie = tl.maximum(
            rem_target - tl.sum(tl.where(m0 & (y0 > y_tie), w0, 0.0), axis=0), 1e-30
        )
        mass_tie, ik_max_tie = tl.sum(tl.where(tie0, w0, 0.0), axis=0), VOCAB_SIZE
        if mass_tie > need_tie * 1.0001:
            qf = (need_tie / tl.maximum(mass_tie, 1e-30)) * tl.sum(
                tie0.to(tl.int32), axis=0
            ).to(tl.float32)
            qi = qf.to(tl.int32)
            k_need = tl.maximum(tl.where(qi.to(tl.float32) < qf - 1e-4, qi + 1, qi), 1)
            lo_i, hi_i = tl.min(tl.where(tie0, i0, VOCAB_SIZE), axis=0), tl.max(
                tl.where(tie0, i0, 0), axis=0
            )
            while lo_i < hi_i:
                mid_i = (lo_i + hi_i) >> 1
                if tl.sum((tie0 & (i0 <= mid_i)).to(tl.int32), axis=0) >= k_need:
                    hi_i = mid_i
                else:
                    lo_i = mid_i + 1
            ik_max_tie = lo_i

        k0 = m0 & ((y0 > y_tie) | ((y0 == y_tie) & (i0 <= ik_max_tie)))
        sc0 = _gumbel_score_vec(
            y0 - row_max_y, k0, i0, q_row_ptr, row_seed, USE_Q_BUF, Q_MASK
        )
        cand_max_sc = tl.max(sc0, axis=0)
        cand_win_id = tl.min(tl.where(sc0 == cand_max_sc, i0, VOCAB_SIZE), axis=0)
        take_cand = (cand_max_sc > above_max_sc) | (
            (cand_max_sc == above_max_sc)
            & (cand_max_sc > -float("inf"))
            & (cand_win_id < above_win_id)
        )
        tl.store(
            OUT_TOKENS_PTR + row_idx,
            tl.where(take_cand, cand_win_id, above_win_id).to(
                OUT_TOKENS_PTR.dtype.element_ty
            ),
        )
        return

    tl.store(OUT_TOKENS_PTR + row_idx, above_win_id.to(OUT_TOKENS_PTR.dtype.element_ty))


_FAST1_LAUNCHER = FastKernelLauncher(_fl_greedy_or_gumbel_kernel)
_SV_PART_LAUNCHER = FastKernelLauncher(_tle_splitv_topp_part_kernel)
_TOPP_MAIN_LAUNCHER = FastKernelLauncher(_tle_topp_gumbel_kernel)


def fl_fast_topp_gumbel_sample(
    logits: torch.Tensor,
    p: torch.Tensor | None = None,
    temp: torch.Tensor | None = None,
    generators: dict[int, torch.Generator] | None = None,
    q: torch.Tensor | None = None,
    q_mask: int = 0,
    philox_seed: int | None = None,
    philox_seed_ptr: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    all_greedy: bool = False,
    use_splitv: bool = True,
) -> torch.Tensor:
    """Fused greedy, random Gumbel-Max, and Top-P nucleus sampler with CUDA-Graph seed safety."""
    global _HOST_STEP_COUNTER
    batch_size, vocab_size = logits.shape
    dev = logits.device
    if out is None:
        out = torch.empty((batch_size,), dtype=torch.int32, device=dev)
    if batch_size == 0:
        return out
    if logits.stride(1) != 1:
        logits = logits.contiguous()

    dev_idx, has_p, has_t = (
        (dev.index or 0),
        ((p is not None) and (not all_greedy)),
        ((temp is not None) and (not all_greedy)),
    )
    p_f32 = (
        (p if p.dtype == torch.float32 else p.to(torch.float32)) if has_p else logits
    )
    t_f32 = (
        (temp if temp.dtype == torch.float32 else temp.to(torch.float32))
        if has_t
        else logits
    )
    if q is not None:
        use_q, q_ptr, q_s0, q_mask_val = True, q, int(q.stride(0)), int(q_mask)
    elif generators and not all_greedy:
        q_ptr, q_mask_val = _get_q_noise_buf(dev, batch_size, generators)
        use_q, q_s0 = True, int(q_ptr.stride(0))
    else:
        use_q, q_ptr, q_s0, q_mask_val = False, logits, 0, 0

    if philox_seed_ptr is not None:
        has_seed_ptr, s_ptr, seed_val = True, philox_seed_ptr, 2
    elif (
        (not all_greedy)
        and (not (use_q and q_mask_val == 0))
        and torch.cuda.is_current_stream_capturing()
    ):
        s_ptr = _get_graph_seed_buf(dev)
        s_ptr.add_(1)
        has_seed_ptr, seed_val = True, 2
    else:
        _get_graph_seed_buf(dev)
        has_seed_ptr, s_ptr = False, logits
        if philox_seed is None:
            _HOST_STEP_COUNTER += 1
            seed_val = (_HOST_STEP_COUNTER * 2685821657736338717) & 0x7FFFFFFFFFFFFFFF
            seed_val = 3 if seed_val == 1 else seed_val
        else:
            seed_val = int(philox_seed)

    s_b, ws = logits.stride(0), _get_splitv_ws(dev)
    ptr_mask = (
        logits.data_ptr()
        | q_ptr.data_ptr()
        | p_f32.data_ptr()
        | t_f32.data_ptr()
        | out.data_ptr()
        | s_ptr.data_ptr()
        | ws["pmax"].data_ptr()
    )
    fast_ok = (seed_val != 1) and ((ptr_mask & 0xF) == 0) and fast_launch_available()

    seed_spec = int_align_spec(seed_val)
    if all_greedy or (not has_p):
        if use_splitv and batch_size <= 16 and vocab_size >= 16384:
            sv = (
                16
                if batch_size <= 1
                else (8 if batch_size <= 2 else (4 if batch_size <= 4 else 2))
            )
            k_pair = (
                dev_idx,
                logits.dtype,
                out.dtype,
                vocab_size,
                sv,
                has_t,
                all_greedy,
                use_q,
                q_mask_val,
                has_seed_ptr,
                int_align_spec(s_b),
                int_align_spec(q_s0),
                seed_spec,
            )
            if fast_ok and (pair := _FP1_PAIR_CACHE.get(k_pair)) is not None:
                pair[0](
                    batch_size,
                    sv,
                    1,
                    dev_idx,
                    logits,
                    s_b,
                    q_ptr,
                    q_s0,
                    t_f32,
                    ws["pmax"],
                    ws["pamax"],
                    out,
                    seed_val,
                    s_ptr,
                )
                pair[1](
                    batch_size,
                    1,
                    1,
                    dev_idx,
                    logits,
                    s_b,
                    q_ptr,
                    q_s0,
                    t_f32,
                    ws["pmax"],
                    ws["pamax"],
                    out,
                    seed_val,
                    s_ptr,
                )
                return out
            with torch_device_fn.device(dev):
                ck_p = _fl_greedy_or_gumbel_kernel[(batch_size, sv)](
                    logits,
                    s_b,
                    q_ptr,
                    q_s0,
                    t_f32,
                    ws["pmax"],
                    ws["pamax"],
                    out,
                    seed_val,
                    s_ptr,
                    VOCAB_SIZE=vocab_size,
                    SPLIT_V=sv,
                    BLOCK_SIZE=1024,
                    MODE=1,
                    HAS_TEMP=has_t,
                    PURE_GREEDY=all_greedy,
                    USE_Q_BUF=use_q,
                    Q_MASK=q_mask_val,
                    HAS_SEED_PTR=has_seed_ptr,
                    CACHE_MOD="",
                    num_warps=4,
                    num_stages=1,
                )
                ck_r = _fl_greedy_or_gumbel_kernel[(batch_size,)](
                    logits,
                    s_b,
                    q_ptr,
                    q_s0,
                    t_f32,
                    ws["pmax"],
                    ws["pamax"],
                    out,
                    seed_val,
                    s_ptr,
                    VOCAB_SIZE=vocab_size,
                    SPLIT_V=sv,
                    BLOCK_SIZE=64,
                    MODE=2,
                    HAS_TEMP=False,
                    PURE_GREEDY=True,
                    USE_Q_BUF=False,
                    Q_MASK=0,
                    HAS_SEED_PTR=False,
                    CACHE_MOD="",
                    num_warps=1,
                    num_stages=1,
                )
            if fast_ok:
                ep, er = _FAST1_LAUNCHER.record(
                    ("fp1_p", *k_pair), ck_p
                ), _FAST1_LAUNCHER.record(
                    (
                        "fp1_r",
                        dev_idx,
                        logits.dtype,
                        out.dtype,
                        vocab_size,
                        sv,
                        seed_spec,
                    ),
                    ck_r,
                )
                if ep is not None and er is not None:
                    _FP1_PAIR_CACHE[k_pair] = (ep, er)
            return out

        cm = (
            ".cv"
            if (batch_size * vocab_size * logits.element_size()) > (4 * 1024 * 1024)
            else ""
        )
        k_1d = (
            "fp1_1d",
            dev_idx,
            logits.dtype,
            out.dtype,
            vocab_size,
            has_t,
            all_greedy,
            use_q,
            q_mask_val,
            has_seed_ptr,
            cm,
            int_align_spec(s_b),
            int_align_spec(q_s0),
            seed_spec,
        )
        if fast_ok and (e1d := _FAST1_LAUNCHER.get(k_1d)) is not None:
            e1d(
                batch_size,
                1,
                1,
                dev_idx,
                logits,
                s_b,
                q_ptr,
                q_s0,
                t_f32,
                ws["pmax"],
                ws["pamax"],
                out,
                seed_val,
                s_ptr,
            )
            return out
        with torch_device_fn.device(dev):
            ck_1d = _fl_greedy_or_gumbel_kernel[(batch_size,)](
                logits,
                s_b,
                q_ptr,
                q_s0,
                t_f32,
                ws["pmax"],
                ws["pamax"],
                out,
                seed_val,
                s_ptr,
                VOCAB_SIZE=vocab_size,
                SPLIT_V=1,
                BLOCK_SIZE=2048,
                MODE=0,
                HAS_TEMP=has_t,
                PURE_GREEDY=all_greedy,
                USE_Q_BUF=use_q,
                Q_MASK=q_mask_val,
                HAS_SEED_PTR=has_seed_ptr,
                CACHE_MOD=cm,
                num_warps=8,
                num_stages=1,
            )
        if fast_ok:
            _FAST1_LAUNCHER.record(k_1d, ck_1d)
        return out

    if use_splitv and batch_size <= 8 and vocab_size >= 16384:
        sv = (
            16
            if batch_size <= 1
            else (8 if batch_size <= 2 else (4 if batch_size <= 4 else 2))
        )
        base_k = (
            dev_idx,
            logits.dtype,
            out.dtype,
            vocab_size,
            sv,
            has_p,
            has_t,
            use_q,
            q_mask_val,
            has_seed_ptr,
            int_align_spec(s_b),
            int_align_spec(q_s0),
            seed_spec,
        )
        if fast_ok and (triple := _SV_TRIPLE_CACHE.get(base_k)) is not None:
            triple[0](
                batch_size,
                sv,
                1,
                dev_idx,
                logits,
                s_b,
                q_ptr,
                q_s0,
                p_f32,
                t_f32,
                ws["pmax"],
                ws["psum"],
                ws["pamax"],
                ws["cy"],
                ws["ci"],
                ws["cnt"],
                ws["mass"],
                seed_val,
                s_ptr,
            )
            triple[1](
                batch_size,
                sv,
                1,
                dev_idx,
                logits,
                s_b,
                q_ptr,
                q_s0,
                p_f32,
                t_f32,
                ws["pmax"],
                ws["psum"],
                ws["pamax"],
                ws["cy"],
                ws["ci"],
                ws["cnt"],
                ws["mass"],
                seed_val,
                s_ptr,
            )
            triple[2](
                batch_size,
                1,
                1,
                dev_idx,
                logits,
                s_b,
                q_ptr,
                q_s0,
                p_f32,
                t_f32,
                ws["pmax"],
                ws["psum"],
                ws["pamax"],
                ws["cy"],
                ws["ci"],
                ws["cnt"],
                ws["mass"],
                out,
                seed_val,
                s_ptr,
            )
            return out
        with torch_device_fn.device(dev):
            ck1 = _tle_splitv_topp_part_kernel[(batch_size, sv)](
                logits,
                s_b,
                q_ptr,
                q_s0,
                p_f32,
                t_f32,
                ws["pmax"],
                ws["psum"],
                ws["pamax"],
                ws["cy"],
                ws["ci"],
                ws["cnt"],
                ws["mass"],
                seed_val,
                s_ptr,
                VOCAB_SIZE=vocab_size,
                SPLIT_V=sv,
                SV_CAND_CAP=512,
                BLOCK_SIZE=1024,
                STAGE=1,
                HAS_P=has_p,
                HAS_TEMP=has_t,
                USE_Q_BUF=use_q,
                Q_MASK=q_mask_val,
                HAS_SEED_PTR=has_seed_ptr,
                num_warps=8,
                num_stages=1,
            )
            ck2 = _tle_splitv_topp_part_kernel[(batch_size, sv)](
                logits,
                s_b,
                q_ptr,
                q_s0,
                p_f32,
                t_f32,
                ws["pmax"],
                ws["psum"],
                ws["pamax"],
                ws["cy"],
                ws["ci"],
                ws["cnt"],
                ws["mass"],
                seed_val,
                s_ptr,
                VOCAB_SIZE=vocab_size,
                SPLIT_V=sv,
                SV_CAND_CAP=512,
                BLOCK_SIZE=1024,
                STAGE=2,
                HAS_P=has_p,
                HAS_TEMP=has_t,
                USE_Q_BUF=use_q,
                Q_MASK=q_mask_val,
                HAS_SEED_PTR=has_seed_ptr,
                num_warps=8,
                num_stages=1,
            )
            ck3 = _tle_topp_gumbel_kernel[(batch_size,)](
                logits,
                s_b,
                q_ptr,
                q_s0,
                p_f32,
                t_f32,
                ws["pmax"],
                ws["psum"],
                ws["pamax"],
                ws["cy"],
                ws["ci"],
                ws["cnt"],
                ws["mass"],
                out,
                seed_val,
                s_ptr,
                VOCAB_SIZE=vocab_size,
                SPLIT_V=sv,
                SV_CAND_CAP=512,
                SCAN_BS=1024,
                EP_BS=1024,
                SMEM_CAND_CAP=1024,
                IS_SPLITV_STAGE3=True,
                HAS_P=has_p,
                HAS_TEMP=has_t,
                USE_Q_BUF=use_q,
                Q_MASK=q_mask_val,
                HAS_SEED_PTR=has_seed_ptr,
                CACHE_MOD="",
                num_warps=8,
                num_stages=1,
            )
        if fast_ok:
            e1, e2, e3 = (
                _SV_PART_LAUNCHER.record(("sv1", *base_k), ck1),
                _SV_PART_LAUNCHER.record(("sv2", *base_k), ck2),
                _TOPP_MAIN_LAUNCHER.record(("sv3", *base_k), ck3),
            )
            if e1 is not None and e2 is not None and e3 is not None:
                _SV_TRIPLE_CACHE[base_k] = (e1, e2, e3)
        return out

    bs_main = 4096 if vocab_size >= 65536 else (2048 if vocab_size >= 16384 else 1024)
    cand_cap = 2048 if vocab_size >= 16384 else 1024
    ep_bs = cand_cap if bs_main >= 1024 else 512
    # Keep `CACHE_MOD=""` for standard vocabularies (`vocab_size <= 262144`): e.g. `64 x 73448`
    # or `32 x 136K` BF16 logits occupy ~8.35-8.97 MiB < BI-V150's 16 MiB L2 cache, so L2
    # temporal reuse across Pass 1 (max/sum) and Pass 2 (Markov filter) beats `.cv` bypass.
    cm = ".cv" if vocab_size > 262144 else ""
    km = (
        "main_1d",
        dev_idx,
        logits.dtype,
        out.dtype,
        vocab_size,
        bs_main,
        cand_cap,
        has_p,
        has_t,
        use_q,
        q_mask_val,
        has_seed_ptr,
        cm,
        int_align_spec(s_b),
        int_align_spec(q_s0),
        seed_spec,
    )
    if fast_ok and (em := _TOPP_MAIN_LAUNCHER.get(km)) is not None:
        em(
            batch_size,
            1,
            1,
            dev_idx,
            logits,
            s_b,
            q_ptr,
            q_s0,
            p_f32,
            t_f32,
            ws["pmax"],
            ws["psum"],
            ws["pamax"],
            ws["cy"],
            ws["ci"],
            ws["cnt"],
            ws["mass"],
            out,
            seed_val,
            s_ptr,
        )
        return out
    with torch_device_fn.device(dev):
        ck_m = _tle_topp_gumbel_kernel[(batch_size,)](
            logits,
            s_b,
            q_ptr,
            q_s0,
            p_f32,
            t_f32,
            ws["pmax"],
            ws["psum"],
            ws["pamax"],
            ws["cy"],
            ws["ci"],
            ws["cnt"],
            ws["mass"],
            out,
            seed_val,
            s_ptr,
            VOCAB_SIZE=vocab_size,
            SPLIT_V=1,
            SV_CAND_CAP=512,
            SCAN_BS=bs_main,
            EP_BS=ep_bs,
            SMEM_CAND_CAP=cand_cap,
            IS_SPLITV_STAGE3=False,
            HAS_P=has_p,
            HAS_TEMP=has_t,
            USE_Q_BUF=use_q,
            Q_MASK=q_mask_val,
            HAS_SEED_PTR=has_seed_ptr,
            CACHE_MOD=cm,
            num_warps=8,
            num_stages=1,
        )
    if fast_ok:
        _TOPP_MAIN_LAUNCHER.record(km, ck_m)
    return out


def prewarm_topp_sampler(
    device: torch.device, dtype: torch.dtype, vocab_size: int
) -> None:
    """Pre-compile and bind fast-launch handles for Split-V/1D Top-P, Gumbel, and Greedy modes."""
    s_buf = _get_graph_seed_buf(device)
    lg1, lg64 = torch.zeros((1, vocab_size), dtype=dtype, device=device), torch.zeros(
        (64, vocab_size), dtype=dtype, device=device
    )
    p64, t64, out64 = (
        torch.full((64,), 0.95, dtype=torch.float32, device=device),
        torch.full((64,), 0.8, dtype=torch.float32, device=device),
        torch.empty((64,), dtype=torch.int32, device=device),
    )
    for sp in (None, s_buf):
        fl_fast_topp_gumbel_sample(
            lg1,
            p=p64[:1],
            temp=t64[:1],
            philox_seed_ptr=sp,
            out=out64[:1],
            use_splitv=True,
        )
        fl_fast_topp_gumbel_sample(
            lg64, p=p64, temp=t64, philox_seed_ptr=sp, out=out64, use_splitv=False
        )
        fl_fast_topp_gumbel_sample(
            lg1,
            p=None,
            temp=t64[:1],
            philox_seed_ptr=sp,
            out=out64[:1],
            use_splitv=True,
        )
        fl_fast_topp_gumbel_sample(
            lg64, p=None, temp=t64, philox_seed_ptr=sp, out=out64, use_splitv=False
        )
    fl_fast_topp_gumbel_sample(lg1, all_greedy=True, out=out64[:1], use_splitv=True)
    fl_fast_topp_gumbel_sample(lg64, all_greedy=True, out=out64, use_splitv=False)


__all__ = ["fl_apply_temperature", "fl_fast_topp_gumbel_sample", "prewarm_topp_sampler"]
