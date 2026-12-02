# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytical MetaX C500 (`xcore1000`, Wave64) GEMM tile-packing, Split-K, and interval heuristics.

Hardware First-Principles on MetaX C500 (`xcore1000`):
- **Topology**: `104` Active CUs (`multi_processor_count == 104`), `warp_size = 64` (Wave64),
  max `8` warps (`512` threads) per CTA, `32` hardware waves/CU, `64 KiB` LDS per CU, `8 MiB` L2.
- **Wave64 `pipeline="basic"` 1x-Buffer LDS Law & 2-CTA/CU Co-Residency**:
  Under MACA Triton `pipeline="basic"`, shared memory allocates `1x` tile buffer (`(BM + BN) * BK * elem_bytes`),
  NOT `num_stages * buffer`. Keeping per-CTA LDS `<= 32 KiB` (e.g., `256x256x64` INT8 = `32 KiB`,
  `256x192x32` BF16 = `28 KiB`, `256x160x32` BF16 = `26 KiB`) allows **2 CTAs/CU co-residency**,
  overlapping one CTA's `global_load_lds_dwordx4` DMA with the peer CTA's Matrix Core `tl.dot`.
- **MACA Compiler Hint Guardrails (`scenario="storeCoalesce"`)**:
  `scenario="storeCoalesce"` stages the epilogue through shared memory for coalesced 128B HBM writes,
  but MUST strictly require `EVEN_M=True` (`M % BM == 0`) and exact column coverage (`EVEN_N=True`);
  when `EVEN_M=False`, shared-memory epilogue writes corrupt out-of-bounds masked boundary rows (`P4` trap),
  and rescaling `int32` MFMA accumulators inside K-loops (`n_scale_groups > 1`) triggers `mxcc` NaNs.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import triton

from flag_gems.utils.fast_launcher import DisableAdjustBlockSize
from flag_gems.utils.fast_launcher import (
    launch_compiled_kernel as _fast_launch_compiled_kernel,
)
from flag_gems.utils.quant_precondition import (
    ACT_FUSED_ADD_RMS_NORM,
    ACT_NONE,
    ACT_RMS_NORM,
    ACT_SILU_AND_MUL,
    _select_act_quant_schedule,
    register_act_quant_schedule,
)
from flag_gems.utils.tile_solver import (
    DeviceTopology,
    get_device_topology,
    grid_efficiency,
    merge_m_intervals,
    solve_occupancy_adaptive_split_n,
    split_subtile,
    verify_lds_co_residency,
)

# Backward-compatible aliases exposing generic FlagGems topology helpers under MetaX names.
MetaXDeviceCapabilities = DeviceTopology
get_metax_capabilities = get_device_topology
wave_efficiency = grid_efficiency


@register_act_quant_schedule("metax")
def _metax_select_act_quant_schedule(
    m: int, k: int, act_mode: int, do_hadamard: bool, eff_nsg: int
) -> tuple[bool, int, int]:
    """Select Wave64 activation-quantization `(use_vec4, BLOCK_K, num_warps)` schedule on MetaX C500.

    Derives `vec_chunk = warp_size * 32` (`64 * 32 = 2048` on Wave64) so each of `4` Wave64 waves
    (`256` threads) issues coalesced `dwordx4` (`16 B` = `8 x BF16`) vector loads per chunk while
    preserving `2 CTAs/CU` co-residency, including single-pass masked-tail spans (`k_grp >= 1536`).
    """
    vec_chunk = get_device_topology().warp_size * 32
    half_chunk = vec_chunk // 2
    min_tail_grp = 3 * (vec_chunk // 4)
    k_grp = k // eff_nsg
    is_norm = act_mode in (ACT_RMS_NORM, ACT_FUSED_ADD_RMS_NORM)
    k_span = k if (eff_nsg == 1 or is_norm) else k_grp
    eff_groups = eff_nsg if (eff_nsg > 1 and is_norm) else 1
    if (
        (k_grp % vec_chunk == 0)
        and (k_span % vec_chunk == 0)
        and (k_span <= 8 * vec_chunk)
    ):
        if (
            act_mode == ACT_NONE
            and (not do_hadamard)
            and k_span == vec_chunk
            and m >= 512
        ):
            return True, vec_chunk, 2
        if act_mode == ACT_SILU_AND_MUL and m >= 1024:
            return True, vec_chunk, 2
        return True, vec_chunk, 4
    if (
        (k_grp % half_chunk == 0)
        and (k_span % half_chunk == 0)
        and (k_span <= 8 * half_chunk)
    ):
        return True, half_chunk, 4
    if (
        eff_groups == 1
        and (k_grp % 64 == 0)
        and (k_span % 64 == 0)
        and k_grp >= min_tail_grp
        and k_span <= 8 * vec_chunk
    ):
        return True, vec_chunk, 4
    return _select_act_quant_schedule(k, act_mode, do_hadamard, eff_nsg, m)


def launch_compiled_kernel(
    spec_key: tuple,
    grid_0: int,
    dev_idx: int,
    aligned_16: bool,
    jit_fn: Any,
    rt_args: tuple,
    full_args: tuple,
    meta_kwargs: dict,
    disable_aabs: bool = False,
    *,
    disallow_when_profiling: bool = False,
) -> None:
    """Launch a pre-cached C-level fast kernel handle, falling back to Triton JIT on first miss.

    `disable_aabs=True` suppresses MACA Triton's `auto_adjust_block_size` pass at `M < 16` so
    explicit `num_warps` / `BLOCK_M=16` choices are not rewritten by compiler heuristics.
    """
    if _fast_launch_compiled_kernel(
        spec_key,
        grid_0,
        dev_idx,
        aligned_16,
        jit_fn,
        rt_args,
        full_args,
        meta_kwargs,
        disable_aabs,
        disallow_when_profiling=disallow_when_profiling,
    ):
        return
    if disable_aabs:
        with DisableAdjustBlockSize(True):
            jit_fn[(grid_0,)](*full_args, **meta_kwargs)
    else:
        jit_fn[(grid_0,)](*full_args, **meta_kwargs)


@dataclass(frozen=True)
class ComputeSpec:
    """Data-type traits (`elem_bytes`, accumulator precision, minimum `BK`) for tile solving."""

    elem_bytes: int = 1
    accum_dtype: str = "int32"
    min_bk: int = 64
    allow_split_k: bool = True


@dataclass(frozen=True)
class LayerSpec:
    """Static `(N, K)` geometry and per-token scale-group policy of a quantized linear layer.

    When `carrier_packed=True` and `K >= 2 * N` (deep-K projections like `down_proj`), small-M
    decode (`M <= 128`) can partition `K` into `vec_chunk = warp_size * 32 = 2048` sub-groups so
    2-stage Split-K slices align cleanly with independent activation scale groups.
    """

    N: int
    K: int
    carrier_packed: bool = False
    small_m_scale_groups: int = 1
    large_m_scale_groups: int = 1
    small_m_group_max_m: int = 128

    @staticmethod
    def from_problem(
        N: int, K: int, carrier: bool = False, scale_group_size: int = 0
    ) -> LayerSpec:
        """Construct a `LayerSpec` from `(N, K)`, deriving `small_m_scale_groups`
        from `scale_group_size` or `vec_chunk`.
        """
        vec_chunk = get_device_topology().warp_size * 4 * 8
        if scale_group_size > 0:
            nsg = max(1, K // scale_group_size)
        elif carrier and K >= 2 * N and (K % vec_chunk) == 0:
            nsg = K // vec_chunk
        else:
            nsg = 1
        return LayerSpec(N=N, K=K, carrier_packed=carrier, small_m_scale_groups=nsg)


@dataclass(frozen=True)
class TuningSpec:
    """Resolved execution plan for an `M` bucket (`nt`, `1k_splitk`, or `2s_splitk`).

    - `r0` tiles of width `bn0` + `r1` tiles of width `bn1` form a 1D or 2-region N-partition.
    - `even_sc` / `odd_sc` separate MACA `scenario` hints so `storeCoalesce` is ONLY enabled
      when `M % bm == 0` (`even_sc`), preventing boundary-row LDS corruption on unaligned `M`.
    """

    kind: str
    bm: int
    bn0: int
    r0: int
    bn1: int = 0
    r1: int = 0
    bk: int = 64
    gm: int = 1
    split_k: int = 1
    n_scale_groups: int = 1
    num_warps: int = 8
    num_stages: int = 2
    pln: int = -1
    even_sc: str = ""
    odd_sc: str = ""


def _solve_2region_diophantine(
    N: int, bm: int, m_rep: int, bk: int, elem_bytes: int, topo: DeviceTopology
):
    """Solve `r0 * hi + r1 * lo >= N` with `r0 + r1 = r_min * (num_sms // gcd(g_m, num_sms))`.

    On MetaX C500 (`num_sms = 104`), `m_rep = 2048, bm = 256` gives `g_m = 8` and wave unit
    `u = 104 // gcd(8, 104) = 13` column tiles per wave (`8 * 13 = 104` CTAs). Partitioning `N`
    across adjacent 2-CTA/CU co-resident widths `(256, 192)`, `(192, 160)`, or `(160, 128)` eliminates
    tail-wave quantization (e.g., `N=12288 -> 36*256 + 16*192 = 52 = 4*13` column tiles = `4.00` waves)
    while penalizing dual-subtile (`192 = 128+64`, `160 = 128+32`) overhead (`dual_pen`).
    """
    g_m = triton.cdiv(m_rep, bm)
    u = max(1, topo.num_sms // math.gcd(g_m, topo.num_sms))
    r_min = max(1, math.ceil(N / (256 * u)))
    t_tiles = r_min * u
    gm_swz = 1 if r_min == 1 else (8 if r_min >= 8 else (4 if elem_bytes == 1 else 8))
    best = None
    for hi, lo in ((256, 192), (192, 160), (160, 128)):
        # Enforce 2-CTA/CU LDS co-residency (<= 32 KiB per CTA under MACA `pipeline="basic"`).
        if not verify_lds_co_residency(
            bm, hi, bk, 2, elem_bytes=elem_bytes, target_ctas_per_cu=2
        ):
            continue
        r0 = max(0, min(t_tiles, math.ceil((N - lo * t_tiles) / (hi - lo))))
        r1 = t_tiles - r0
        waste = (r0 * hi + r1 * lo) - N
        if waste < 0 or waste >= 64:
            continue
        dual_pen = (1 if split_subtile(hi)[1] > 0 and r0 > 0 else 0) + (
            1 if split_subtile(lo)[1] > 0 and r1 > 0 else 0
        )
        cand = (
            (waste, dual_pen, -(r0 * hi + r1 * lo) / t_tiles),
            r0,
            hi,
            r1,
            lo,
            gm_swz,
        )
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None:
        return None
    _, r0, hi, r1, lo, gm_swz = best
    if r0 == 0:
        return (r1, lo, 0, 0, gm_swz)
    return (r0, hi, 0, 0, gm_swz) if r1 == 0 else (r0, hi, r1, lo, gm_swz)


def _pick_2stage_splitk(N: int, K: int, bk: int, nsg: int, num_sms: int) -> int:
    """Choose `SPLIT_K` divisible by `nsg` and `K // bk` so `(N // 128) * sk` saturates `[0.85*C, 2*C]`."""
    k_iters, g_ref = K // bk, max(1, N // 128)
    best_sk, best_dist = (nsg if (nsg > 1 and k_iters % nsg == 0) else 1), 10**9
    for sk in range(max(2, nsg), min(12, k_iters // 4) + 1):
        if (sk % nsg) != 0 or (k_iters % sk) != 0:
            continue
        ctas = g_ref * sk
        dist = abs(ctas - num_sms) + (
            0 if int(0.85 * num_sms) <= ctas <= 2 * num_sms else num_sms
        )
        if dist < best_dist:
            best_dist, best_sk = dist, sk
    return best_sk


@functools.lru_cache(maxsize=512)
def solve_w8a8_tuning_for_bucket(
    spec: LayerSpec, m_rep: int, topo: DeviceTopology | None = None
) -> TuningSpec:
    """Derive a wave-quantization-aware W8A8 `TuningSpec` for `(spec, m_rep)` on MetaX C500.

    Balances 104-CU wave efficiency, `8 MiB` L2 weight residency (`w_bytes` vs `l2`), and Split-K
    reduction cost across representative `log2(M)` buckets (`m_rep in {8, 16, 32, 64, 128, 256, 512, 1024, 2048}`).
    """
    if topo is None:
        topo = get_device_topology()
    N, K, C, l2 = spec.N, spec.K, topo.num_sms, topo.l2_cache_bytes
    nsg = (
        spec.small_m_scale_groups
        if m_rep <= spec.small_m_group_max_m
        else spec.large_m_scale_groups
    )
    w_bytes, bk_hi = N * K, (128 if (K % (max(1, nsg) * 128)) == 0 else 64)

    # Ultra-wide N (e.g. untied lm_head N=130560, w_bytes >> 24*L2): N-parallelism alone saturates
    # >= 2 waves on 104 CUs without Split-K; stream weights once with `pln=1` at small M to cap L2 thrash.
    if nsg == 1 and (triton.cdiv(N, 256) >= 2 * C or w_bytes > 24 * l2):
        if m_rep >= 256:
            return TuningSpec(
                "nt", 256, 256, triton.cdiv(N, 256), bk=64, gm=4, num_warps=8
            )
        if m_rep == 128:
            return TuningSpec(
                "nt", 128, 128, triton.cdiv(N, 128), bk=bk_hi, gm=1, num_warps=8
            )
        if m_rep == 64:
            return TuningSpec(
                "nt", 64, 128, triton.cdiv(N, 128), bk=bk_hi, gm=1, num_warps=8, pln=1
            )
        if m_rep == 32:
            return TuningSpec(
                "nt", 32, 64, triton.cdiv(N, 64), bk=bk_hi, gm=1, num_warps=4, pln=1
            )
        return TuningSpec("nt", 16, 64, triton.cdiv(N, 64), bk=bk_hi, gm=1, num_warps=4)

    # Large-M Prefill / Mixed steps (M >= 512): use 2-region Diophantine wave packing at BM=256/128
    # so grid size hits exact multiples of 104 CUs; enable `storeCoalesce` ONLY on exact N & nsg==1.
    if m_rep >= 512:
        if m_rep == 2048 or (m_rep == 1024 and 4 * triton.cdiv(N, 256) >= int(1.5 * C)):
            if (K % 64) == 0 and N >= 1024:
                dio = _solve_2region_diophantine(N, 256, m_rep, 64, 1, topo)
                if dio is not None:
                    r0, bn0, r1, bn1, gm_swz = dio
                    if (r0 * bn0 + r1 * bn1) == N and nsg == 1:
                        sc = (
                            "storeCoalesce;dot_operands_out_loop"
                            if (bn0 == 192 and K <= 2048)
                            else "smemIndexOpt"
                        )
                    else:
                        sc = ""
                    return TuningSpec(
                        "nt",
                        256,
                        bn0,
                        r0,
                        bn1,
                        r1,
                        bk=64,
                        gm=gm_swz,
                        num_warps=8,
                        even_sc=sc,
                    )
            bn = 256 if N >= 2048 else 128
            return TuningSpec(
                "nt", 256, bn, triton.cdiv(N, bn), bk=64, gm=4, num_warps=8
            )
        if m_rep == 1024:
            u8 = max(1, C // math.gcd(8, C))
            if (K % 64) == 0 and N <= 160 * u8:
                dio = _solve_2region_diophantine(N, 128, 1024, 64, 1, topo)
                if dio is not None:
                    r0, bn0, r1, bn1, _ = dio
                    return TuningSpec(
                        "nt", 128, bn0, r0, bn1, r1, bk=64, gm=4, num_warps=8
                    )
            bn = 256 if N >= 2048 else 128
            return TuningSpec(
                "nt", 128, bn, triton.cdiv(N, bn), bk=64, gm=4, num_warps=8
            )
        if 2 * triton.cdiv(N, 256) >= int(0.75 * C):
            return TuningSpec(
                "nt", 256, 256, triton.cdiv(N, 256), bk=64, gm=4, num_warps=8
            )
        return TuningSpec(
            "nt", 128, 128, triton.cdiv(N, 128), bk=bk_hi, gm=4, num_warps=8
        )

    if m_rep == 256:
        if 2 * triton.cdiv(N, 256) >= int(0.75 * C):
            return TuningSpec(
                "nt", 128, 256, triton.cdiv(N, 256), bk=64, gm=4, num_warps=8
            )
        bn = 128 if (K >= 2 * N or 4 * triton.cdiv(N, 128) >= int(0.9 * C)) else 64
        return TuningSpec("nt", 64, bn, triton.cdiv(N, bn), bk=bk_hi, gm=4, num_warps=8)

    # Medium/Decode transition (M <= 128): engage 2-stage or 1-kernel Split-K when N-tiles leave
    # 104 CUs under-occupied (`< 0.75 * C`) on deep-K shapes or multi-group activation scales (`nsg > 1`).
    if m_rep == 128:
        if (nsg > 1 and (N % 64 == 0)) or (
            (N % 128 == 0)
            and K >= 2 * N
            and 2 * (N // 128) < int(0.75 * C)
            and K >= 2048
        ):
            bn_2s = 128 if (N % 128 == 0) else 64
            w_2s = 8 if bn_2s == 128 else 4
            sk = _pick_2stage_splitk(N, K, bk_hi, nsg, C)
            if sk > 1:
                return TuningSpec(
                    "2s_splitk",
                    64,
                    bn_2s,
                    N // bn_2s,
                    bk=bk_hi,
                    split_k=sk,
                    n_scale_groups=nsg,
                    num_warps=w_2s,
                    pln=1,
                    even_sc="dot_operands_out_loop",
                )
        if triton.cdiv(N, 128) >= int(0.85 * C):
            return TuningSpec(
                "nt", 128, 128, triton.cdiv(N, 128), bk=bk_hi, gm=4, num_warps=8
            )
        bn = 128 if 2 * triton.cdiv(N, 128) >= int(0.85 * C) else 64
        return TuningSpec("nt", 64, bn, triton.cdiv(N, bn), bk=bk_hi, gm=4, num_warps=8)

    if (nsg > 1 and (N % 64 == 0)) or (
        (N % 128 == 0) and K >= 2 * N and (N // 128) < int(0.75 * C) and K >= 2048
    ):
        sk = _pick_2stage_splitk(N, K, bk_hi, nsg, C)
        if sk > 1:
            under_occ = (N % 128 != 0) or ((N // 128) * sk < int(0.85 * C))
            bn_2s, w_2s = (64, 4) if under_occ else (128, 8)
            if m_rep == 64:
                # Prefer single-kernel L2-resident atomic Split-K (`1k_splitk`) when partial i32 buffer
                # fits inside half of 8 MiB L2, avoiding a second kernel launch in Decode CUDAGraphs.
                if (
                    nsg == 1
                    and (N % 128 == 0)
                    and C < (N // 128) * sk < int(1.20 * C)
                    and (2 * 64 * N * 4) <= l2 // 2
                ):
                    return TuningSpec(
                        "1k_splitk", 32, 64, N // 64, bk=bk_hi, split_k=2, num_warps=4
                    )
                return TuningSpec(
                    "2s_splitk",
                    64,
                    bn_2s,
                    N // bn_2s,
                    bk=bk_hi,
                    split_k=sk,
                    n_scale_groups=nsg,
                    num_warps=w_2s,
                    pln=-1,
                    even_sc="dot_operands_out_loop;smemOffsetCache;smemIndexOpt",
                )
            if m_rep == 32:
                return TuningSpec(
                    "2s_splitk",
                    32,
                    bn_2s,
                    N // bn_2s,
                    bk=bk_hi,
                    split_k=sk,
                    n_scale_groups=nsg,
                    num_warps=w_2s,
                    pln=-1,
                    even_sc="smemIndexOpt",
                )
            return TuningSpec(
                "2s_splitk",
                16,
                bn_2s,
                N // bn_2s,
                bk=bk_hi,
                split_k=sk,
                n_scale_groups=nsg,
                num_warps=w_2s,
                pln=-1,
                even_sc="smemIndexOpt",
            )

    if triton.cdiv(N, 128) >= int(0.85 * C) and w_bytes <= 4 * l2:
        if m_rep == 64:
            return TuningSpec(
                "nt", 64, 128, triton.cdiv(N, 128), bk=bk_hi, gm=1, num_warps=8
            )
        if m_rep == 32:
            return TuningSpec(
                "nt", 32, 64, triton.cdiv(N, 64), bk=bk_hi, gm=1, num_warps=4
            )
        if m_rep == 16:
            return TuningSpec(
                "nt", 16, 128, triton.cdiv(N, 128), bk=bk_hi, gm=1, num_warps=8
            )
        return TuningSpec("nt", 16, 64, triton.cdiv(N, 64), bk=bk_hi, gm=1, num_warps=4)

    if w_bytes > l2:
        if m_rep == 64:
            bn = (
                128
                if (w_bytes > 15 * l2 and N % 128 == 0)
                else (64 if (N % 64 == 0) else 32)
            )
            sc = (
                "storeCoalesce;dot_operands_out_loop"
                if (N % bn == 0 and nsg == 1)
                else ""
            )
            return TuningSpec(
                "nt",
                64,
                bn,
                triton.cdiv(N, bn),
                bk=bk_hi,
                gm=1,
                num_warps=8 if bn >= 64 else 4,
                even_sc=sc,
            )
        bm = 32 if m_rep == 32 else 16
        if (
            (N % 64 == 0)
            and (K % (bk_hi * 2) == 0)
            and (N // 64) <= C
            and (2 * bm * N * 4) <= l2 // 2
        ):
            return TuningSpec(
                "1k_splitk", bm, 64, N // 64, bk=bk_hi, split_k=2, num_warps=4
            )
        bn = 64 if N >= 64 else 32
        return TuningSpec("nt", bm, bn, triton.cdiv(N, bn), bk=bk_hi, gm=1, num_warps=4)

    if m_rep == 64:
        bn = 64 if (2 * triton.cdiv(N, 64) >= C and N >= 64) else 32
        sc = (
            "cvt_shm_no_pad;dot_operands_out_loop"
            if (
                N % bn == 0
                and (K % bk_hi) == 0
                and 2 * triton.cdiv(N, bn) <= int(1.3 * C)
            )
            else ""
        )
        return TuningSpec(
            "nt", 32, bn, triton.cdiv(N, bn), bk=bk_hi, gm=1, num_warps=4, even_sc=sc
        )

    bm = 32 if m_rep == 32 else 16
    if m_rep <= 8 and (N % 64 == 0) and (K % (bk_hi * 2) == 0):
        gn64 = N // 64
        sk = (
            4
            if (gn64 * 4 <= 2 * C and (K % (bk_hi * 4) == 0))
            else (2 if gn64 < int(0.85 * C) else 1)
        )
        if sk > 1 and (sk * bm * N * 4) <= l2 // 2:
            return TuningSpec(
                "1k_splitk", bm, 64, gn64, bk=bk_hi, split_k=sk, num_warps=4
            )
    if (N % 32 == 0) and (K % (bk_hi * 2) == 0):
        bn = 64 if (N // 64) >= int(0.65 * C) else 32
        gn = N // bn
        if gn < int(0.85 * C) and (2 * bm * N * 4) <= l2 // 2:
            return TuningSpec("1k_splitk", bm, bn, gn, bk=bk_hi, split_k=2, num_warps=4)
    bn = 64 if N >= 64 and (N // 64) >= int(0.65 * C) else 32
    sc = (
        "cvt_shm_no_pad;dot_operands_out_loop"
        if (N % bn == 0 and (K % bk_hi) == 0)
        else ""
    )
    return TuningSpec(
        "nt", bm, bn, triton.cdiv(N, bn), bk=bk_hi, gm=1, num_warps=4, even_sc=sc
    )


@functools.lru_cache(maxsize=256)
def solve_w8a8_m_intervals(
    spec: LayerSpec, topo: DeviceTopology | None = None
) -> tuple[tuple[int, int, TuningSpec], ...]:
    """Compress power-of-two `M` buckets into merged `(m_min, m_max, TuningSpec)` intervals.

    Adjacent `log2(M)` buckets that map to identical `TuningSpec` values are coalesced so callers
    inspecting interval tables see the minimal piecewise-constant schedule across `[1, 2^30]`.
    """
    bounds = (
        (1, 8, 8),
        (9, 16, 16),
        (17, 32, 32),
        (33, 64, 64),
        (65, 128, 128),
        (129, 256, 256),
        (257, 512, 512),
        (513, 1024, 1024),
        (1025, 1 << 30, 2048),
    )
    merged: list[tuple[int, int, TuningSpec]] = []
    for lo, hi, m_rep in bounds:
        ts = solve_w8a8_tuning_for_bucket(spec, m_rep, topo)
        if merged and merged[-1][2] == ts:
            merged[-1] = (merged[-1][0], hi, ts)
        else:
            merged.append((lo, hi, ts))
    return tuple(merged)


@functools.lru_cache(maxsize=512)
def _solve_diophantine_tile_pack_cached(M: int, N: int, K: int, num_sms: int):
    """Solve 104-CU wave-aligned BF16 `BM=256, BK=32` 2-region composite N-packing for large `M`.

    For `ref_gm = 8` (`m_full = 2048`) on `num_sms = 104`, `t_unit = 104 // gcd(8, 104) = 13` column
    tiles form an exact `1.00`-wave (`104`-CTA) unit:
    - `N = 2048` (`o_proj` / `down_proj`): `12 * 160 + 1 * 128 = 2048` -> `8 * 13 = 104` CTAs (`1.00` wave).
    - `N = 2560` (`qkv_proj`): `13 * 192 = 2496` (`104` CTAs = `1.00` wave) + fused `32x64` residual tail strip.
    - `N = 12288` (`gate_up_proj`): `36 * 256 + 16 * 192 = 12288` -> `8 * 52 = 416` CTAs (`4.00` waves).
    `scenario="storeCoalesce"` is strictly gated on `even_m` and zero column waste (`P4` guardrail).
    """
    if M <= 256 or K < 64 or (K % 32) != 0 or (N % 32) != 0:
        return None
    topo, ref_gm, m_full = get_device_topology(), 8, 8 * 256
    t_unit = max(1, num_sms // math.gcd(ref_gm, num_sms))
    g_m, even_m = triton.cdiv(M, 256), (M % 256) == 0

    # 1-wave primary grid + fused 64-col tail strip in one kernel launch (e.g. N - bn_ts * t_unit == 64).
    if K <= 2 * N and (g_m == ref_gm or (M > m_full and (M % m_full) == 0)):
        for bn_ts in (192, 160, 128):
            if N - bn_ts * t_unit == 64:
                return (
                    "2region_tail_strip",
                    (g_m * t_unit + triton.cdiv(M, 32),),
                    32,
                    1,
                    even_m,
                    t_unit,
                    bn_ts,
                    32,
                    64,
                    {"scenario": "storeCoalesce"} if even_m else {},
                )

    # Analytical 1-wave and multi-wave 2-region Diophantine partition.
    if N >= 128 * t_unit and K <= 4 * N:
        dio = _solve_2region_diophantine(N, 256, m_full, 32, 2, topo)
        if dio is not None:
            r0, bn0, r1, bn1, gm_swz = dio
            exact_n = (r0 * bn0 + r1 * bn1) == N
            in_m = (
                ((m_full - 384) <= M <= m_full)
                if (r0 + r1 == t_unit and K <= 2 * N)
                else ((m_full - 512) < M <= m_full)
            ) or (M > m_full and (M % m_full) == 0)
            if (
                in_m
                and (exact_n or K <= 2 * m_full)
                and (
                    g_m == ref_gm
                    or (M > m_full and (M % m_full) == 0)
                    or (r0 + r1) >= 2 * t_unit
                    or exact_n
                )
            ):
                gm = 8 if (r0 + r1) >= 4 * t_unit else gm_swz
                extra = {"scenario": "storeCoalesce"} if (even_m and exact_n) else {}
                return (
                    "2region",
                    (g_m * (r0 + r1),),
                    32,
                    gm,
                    even_m,
                    r0,
                    bn0,
                    r1,
                    bn1,
                    extra,
                )

    # Sub-full-wave M buckets (`g_m in {6, 7}`) fitting within a single 104-CU wave at BN=192/160.
    if K <= 2 * N:
        if g_m == ref_gm - 1 and N <= 192 * (t_unit + 1):
            gn192 = triton.cdiv(N, 192)
            if g_m * gn192 <= num_sms:
                return (
                    "2region",
                    (g_m * gn192,),
                    32,
                    1,
                    even_m,
                    gn192,
                    192,
                    0,
                    0,
                    {"scenario": "dot_operands_out_loop"} if even_m else {},
                )
        if g_m == ref_gm - 2 and (N % 160) == 0 and g_m * (N // 160) <= num_sms:
            gn160 = N // 160
            return (
                "2region",
                (g_m * gn160,),
                32,
                1,
                even_m,
                gn160,
                160,
                0,
                0,
                {"scenario": "dot_operands_out_loop"} if even_m else {},
            )
    return None


def solve_diophantine_tile_pack(M: int, N: int, K: int, num_cus: int | None = None):
    """Return 2-region BF16 wave-packing plan for `(M, N, K)` on `num_cus` CUs, or `None`."""
    return _solve_diophantine_tile_pack_cached(
        M, N, K, get_device_topology().num_sms if num_cus is None else num_cus
    )


solve_diophantine_wave_pack = solve_diophantine_tile_pack


@functools.lru_cache(maxsize=512)
def _solve_splitk_plan_cached(M: int, N: int, K: int, num_sms: int):
    """Solve wave-aligned BF16 Split-K (`SPLIT_K in {2, 3, 4}`) for deep-K shapes (`K >= 3 * N`).

    Instead of chopping `BM/BN` when `cdiv(M, BM) * (N // BN) < 104` CUs, keeps high-reuse tiles
    intact (`256x256`, `128x128`, or Decode `64x64` / `32x64` / `16x64`) and splits `K` across CUs.
    """
    t_unit = max(1, num_sms // math.gcd(8, num_sms))
    n_1round, m_full = (t_unit - 1) * 160 + 128, 8 * 256
    if N > n_1round or (N % 256) != 0 or K < 3 * N or (K % 64) != 0:
        return None
    if (m_full < M <= m_full + 512) or (896 < M <= 1664):
        bm, bn, bk, gm, warps, stages = 256, 256, 32, 8, 8, 2
        sk_cands = (2, 3, 4) if (1024 < M <= 1664) else (3, 4, 2)
        scen = "storeCoalesce" if (M % bm == 0) else ""
    elif 192 <= M <= 896:
        bm, bn, bk, gm, warps, stages = 128, 128, 64, 8, 8, 2
        sk_cands = (2, 3, 4) if M > 512 else (3, 4, 2)
        scen = "fullstage" if (M % bm == 0) else ""
    elif 32 < M <= 64:
        bk_d = 128 if (K % 384 == 0 or K % 512 == 0) else 64
        bm, bn, bk, gm, warps, stages, scen, sk_cands = (
            64,
            64,
            bk_d,
            1,
            8,
            2,
            "",
            (3, 4, 2),
        )
    elif 16 < M <= 32 or M <= 4:
        bk_d = 128 if (K % 384 == 0 or K % 512 == 0) else 64
        bm, bn, bk, gm, warps, stages, scen, sk_cands = (
            32,
            64,
            bk_d,
            1,
            8,
            2,
            "",
            (3, 4, 2),
        )
    elif 4 < M <= 16:
        bm, bn, bk, gm, warps, stages, scen, sk_cands = (
            16,
            64,
            64,
            1,
            4,
            4,
            "",
            (3, 4, 2),
        )
    else:
        return None
    sk = next((s for s in sk_cands if K % (s * bk) == 0), 0)
    if sk <= 1:
        return None
    even_m = (M % bm) == 0
    return (
        sk,
        bm,
        bn,
        bk,
        gm,
        warps,
        stages,
        even_m,
        (triton.cdiv(M, bm) * (N // bn) * sk,),
        {"scenario": scen} if scen else {},
    )


def solve_splitk_plan(M: int, N: int, K: int, num_cus: int | None = None):
    """Return wave-aligned BF16 Split-K plan for `(M, N, K)` on `num_cus` CUs, or `None`."""
    return _solve_splitk_plan_cached(
        M, N, K, get_device_topology().num_sms if num_cus is None else num_cus
    )


solve_wave_splitk_plan = solve_splitk_plan
solve_tile_splitk_plan = solve_splitk_plan


@functools.lru_cache(maxsize=512)
def solve_bf16_nt_config(M: int, N: int, K: int, topo: DeviceTopology | None = None):
    """Derive fallback single-region BF16 NT `(BM, BN, BK, GM, warps, stages, pipe, scen, pln)`.

    Used when neither 2-region Diophantine wave packing nor deep-K Split-K applies (e.g. small-M
    Decode or intermediate `M`). Keeps `pipeline="basic"` so `1x`-buffer LDS stays `<= 32 KiB`
    (`256x256x32` = `32 KiB` -> `2 CTAs/CU`; `BK=64` on `256x256` would hit `64 KiB` and drop to
    `1 CTA/CU`), and strictly gates `storeCoalesce` / `fullstage` on `M % BM == 0`.
    """
    if topo is None:
        topo = get_device_topology()
    C = topo.num_sms
    t_unit = max(1, C // math.gcd(8, C))
    n_1round = (t_unit - 1) * 160 + 128
    wide_n, huge_n, mid_1r = (
        triton.cdiv(N, 128) >= int(0.9 * C),
        triton.cdiv(N, 256) >= 2 * C,
        triton.cdiv(N, 192) <= (t_unit + 1),
    )

    # Small-M Decode regimes (M <= 64): narrow BM in {16, 32, 64} with `pipeline_load_num` (`pln`) hints.
    if M <= 16:
        if huge_n:
            bn_h = 64 if N % 64 == 0 else 32
            return (16, bn_h, 64, 1, 4, 4, "basic", "", 1 if bn_h == 64 else -1)
        if wide_n:
            return (
                16,
                64,
                64,
                1,
                4,
                4,
                "basic",
                (
                    "storeCoalesce;dot_operands_out_loop"
                    if (M % 16 == 0 and N % 64 == 0)
                    else ""
                ),
                -1,
            )
        if N <= n_1round:
            return (
                16,
                32,
                64,
                1,
                4,
                4,
                "basic",
                "storeCoalesce" if (K >= 3 * N and M % 16 == 0 and N % 32 == 0) else "",
                2,
            )
        return (16, 32 if N <= 2 * n_1round else 64, 64, 1, 4, 4, "basic", "", -1)
    if M <= 32:
        if huge_n:
            return (
                32,
                128 if N % 128 == 0 else 64,
                64,
                1,
                8 if N % 128 == 0 else 4,
                2,
                "basic",
                "",
                1,
            )
        if wide_n:
            return (32, 64, 64, 1, 4, 2, "basic", "", 2)
        if mid_1r:
            return (
                32,
                32,
                64,
                1,
                4,
                4,
                "basic",
                "fullstage" if (M % 32 == 0) else "",
                1 if (N <= n_1round and K >= 3 * N) else 2,
            )
        return (
            (16, 64, 64, 1, 4, 4, "basic", "", 2)
            if N <= 2 * n_1round
            else (32, 64, 64, 1, 4, 4, "basic", "", -1)
        )
    if M <= 64:
        if huge_n:
            bn_h = 128 if N % 128 == 0 else 64
            return (64, bn_h, 64, 1, 8 if bn_h == 128 else 4, 2, "basic", "", 1)
        if wide_n:
            return (
                64,
                128,
                64,
                1,
                8,
                4,
                "basic",
                "storeCoalesce" if (M == 64 and N % 128 == 0) else "",
                -1,
            )
        if N <= n_1round and K >= 3 * N:
            return (
                32,
                32,
                64,
                1,
                4,
                4,
                "basic",
                "fullstage" if (M % 32 == 0) else "",
                1,
            )
        if mid_1r and K >= 128 and (M > 48 or N > n_1round):
            return (32, 64, 128, 1, 8, 2, "basic", "dot_operands_out_loop", -1)
        if N <= n_1round:
            return (
                (16, 64, 64, 1, 4, 4, "basic", "", 2)
                if (M <= 48 and N == n_1round)
                else (32, 32, 64, 1, 4, 4, "basic", "", -1)
            )
        return (32, 64, 64, 2, 4, 4, "basic", "", -1)
    if M <= 256:
        if wide_n:
            if M > 128:
                bn_w = 128 if (huge_n and N % 256 != 0 and N % 128 == 0) else 256
                return (
                    128,
                    bn_w,
                    64 if bn_w == 128 else 32,
                    4,
                    8,
                    2,
                    "basic",
                    "",
                    1 if (huge_n and bn_w == 128) else -1,
                )
            return (128, 128, 64, 4, 8, 2, "basic", "", -1)
        if N % 128 == 0 and (M > 128 or N > 2 * n_1round):
            return (64, 128, 64, 4, 8, 2, "basic", "", -1)
        return (64, 64, 64, 4, 4, 4, "basic", "", -1)
    # Large-M fallback (`M > 256`): keep 256x256 / 256x128 at BK=32 (`<= 32 KiB` LDS -> 2 CTAs/CU).
    if N % 128 == 0 or wide_n:
        if wide_n and K <= 2 * n_1round and (N % 128 == 0):
            bn_w = 256 if (N % 256 == 0) else 128
            gm_w = 4 if (huge_n and bn_w == 128) else 8
            return (
                256,
                bn_w,
                32,
                gm_w,
                8,
                2,
                "basic",
                "storeCoalesce" if (M % 256 == 0) else "",
                -1,
            )
        if N > n_1round and mid_1r and K <= n_1round and M >= 768:
            bm_sel = 256 if M >= 1536 else 128
            return (
                bm_sel,
                256,
                32,
                8 if M >= 1024 else 1,
                8,
                2,
                "basic",
                "storeCoalesce" if (M % bm_sel == 0) else "",
                -1 if M >= 1024 else 2,
            )
        if N == n_1round:
            sc_f = "fullstage" if (M % 128 == 0) else ""
            if M >= 1664:
                return (128, 128, 64, 1, 8, 2, "basic", sc_f, 1)
            if M > 1024:
                return (128, 256, 32, 4, 8, 2, "basic", sc_f, 2)
            if M > 768:
                return (
                    128,
                    256,
                    32,
                    8,
                    8,
                    2,
                    "basic",
                    "storeCoalesce" if (M % 128 == 0) else "",
                    -1,
                )
            return (128, 128, 64, 8, 8, 2, "basic", sc_f, 1 if sc_f else -1)
        sc_def = "fullstage" if (M % 128 == 0 and N % 128 == 0) else ""
        return (128, 128, 64, 8, 8, 2, "basic", sc_def, 1 if sc_def else -1)
    return (64, 64, 64, 8, 4, 3, "cpasync", "", -1)


class FastIntervalLauncher:
    """Pre-bound 12-entry `O(1)` `(M - 1).bit_length()` lookup table for a MetaX `LayerSpec`.

    Pre-resolves subtile splits (`160 -> 128+32`, `192 -> 128+64`), alignment flags (`even_n`, `even_k`),
    and deduplicated `EVEN_M` / `ODD_M` MACA compiler metadata dicts at layer build time so hot-path
    per-step dispatch performs zero dict allocations and zero heuristic math.
    """

    __slots__ = ("spec", "table")

    def __init__(self, spec: LayerSpec, topo: DeviceTopology | None = None):
        """Pre-solve and cache the 12-entry `log2(M)` tuning and metadata lookup table."""
        self.spec = spec
        meta_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

        def _meta(ts: TuningSpec, sc: str) -> dict[str, Any]:
            """Intern MACA compiler launch metadata dicts so `id(meta)` is stable in fast-launch keys."""
            key = (ts.num_warps, ts.num_stages, ts.pln, sc)
            m = meta_cache.get(key)
            if m is None:
                m = {
                    "pipeline": "basic",
                    "num_warps": ts.num_warps,
                    "num_stages": ts.num_stages,
                    "pipeline_load_num": ts.pln,
                }
                if sc:
                    m["scenario"] = sc
                meta_cache[key] = m
            return m

        # Index `idx = min((M - 1).bit_length(), 11)` maps M in [1..8]->0..3, [9..16]->4, ..., [1025..inf)->11.
        bucket_reps = (8, 8, 8, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
        rows = []
        for m_rep in bucket_reps:
            ts = solve_w8a8_tuning_for_bucket(spec, m_rep, topo)
            s0a, s1a = split_subtile(ts.bn0)
            s0b, s1b = split_subtile(ts.bn1)
            even_n = (ts.r0 * ts.bn0 + ts.r1 * ts.bn1) == spec.N
            even_k = (spec.K % ts.bk) == 0
            rows.append(
                (
                    ts,
                    s0a,
                    s1a,
                    s0b,
                    s1b,
                    even_n,
                    even_k,
                    _meta(ts, ts.even_sc),
                    _meta(ts, ts.odd_sc),
                )
            )
        self.table = tuple(rows)

    def lookup(self, M: int):
        """Return pre-bound `(TuningSpec, subtiles, alignment, meta_even, meta_odd)` in O(1)."""
        idx = (M - 1).bit_length()
        return self.table[11 if idx > 11 else idx]


__all__ = [
    "ComputeSpec",
    "DeviceTopology",
    "DisableAdjustBlockSize",
    "FastIntervalLauncher",
    "LayerSpec",
    "MetaXDeviceCapabilities",
    "TuningSpec",
    "get_device_topology",
    "get_metax_capabilities",
    "grid_efficiency",
    "launch_compiled_kernel",
    "merge_m_intervals",
    "solve_bf16_nt_config",
    "solve_diophantine_tile_pack",
    "solve_diophantine_wave_pack",
    "solve_occupancy_adaptive_split_n",
    "solve_splitk_plan",
    "solve_tile_splitk_plan",
    "solve_w8a8_m_intervals",
    "solve_w8a8_tuning_for_bucket",
    "solve_wave_splitk_plan",
    "split_subtile",
    "verify_lds_co_residency",
    "wave_efficiency",
]
