# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytical hardware properties, M-interval GEMM tuning tables, and
Split-KV / Two-Stage attention selectors for Iluvatar BI-V150 (`ivcore11`).

Hardware Cost Model (`16 CUs`, `64 SIMDs`, `16 MiB L2`, `64 KiB LDS/CU`):
  - Models Dual-SME compute throughput (`240 INT8 TOPS`), DMA/HBM bandwidth
    (`409.6 GB/s`), L2 re-read bandwidth (`1310.7 GB/s`), and 2-CTA/CU LDS
    co-residency (`<= 32 KiB` & `<= 4 warps`) to select tile shapes analytically
    without runtime autotuning stalls.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, Hashable

import torch

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.fast_launcher import can_fast_launch, extract_fast_handle
from flag_gems.utils.fast_launcher import int_spec as int_align_spec
from flag_gems.utils.fast_launcher import invoke_fast_handle
from flag_gems.utils.quant_config import GemmTuningConfig, QuantLayerConfig
from flag_gems.utils.quant_precondition import (
    ACT_FUSED_ADD_RMS_NORM,
    ACT_NONE,
    ACT_RMS_NORM,
    _select_act_quant_schedule,
    register_act_quant_alloc_rows,
    register_act_quant_schedule,
)
from flag_gems.utils.tile_solver import (
    DeviceTopology,
    grid_efficiency,
    merge_m_intervals,
)

register_act_quant_alloc_rows("iluvatar", 2)


@register_act_quant_schedule("iluvatar")
def _iluvatar_act_quant_schedule(
    m: int, k: int, act_mode: int, do_hadamard: bool, num_scale_groups: int
) -> tuple[bool, int, int]:
    """Select Wave64 (`ivcore11`) single-pass register-resident activation-quantization schedule."""
    k_grp = k // num_scale_groups
    is_norm = act_mode in (ACT_RMS_NORM, ACT_FUSED_ADD_RMS_NORM)
    k_span = k if (num_scale_groups == 1 or is_norm) else k_grp
    # Small-to-medium hidden sizes (`<= 2048`) at `m > 512` favor `BLOCK_K=512, num_warps=4` for higher CTA concurrency.
    if (
        act_mode == ACT_RMS_NORM
        and do_hadamard
        and k_span <= 2048
        and num_scale_groups == 1
        and m > 512
    ):
        return True, 512, 4
    if act_mode == ACT_NONE and not do_hadamard and num_scale_groups == 1:
        # Pure INT8 identity quant (`M >= 512, K <= 2048`): `BLOCK_K=256, num_warps=1` avoids cross-warp barriers.
        if k_span <= 2048 and (k_span % 256 == 0) and m >= 512:
            return True, 256, 1
        # Small-M wide-K identity quant (`M <= 64, 4096 <= K <= 8192`): single-step `BLOCK_K=2048, num_warps=8`.
        if (
            (k_grp % 2048 == 0)
            and (k_span % 2048 == 0)
            and 4096 <= k_span <= 8192
            and m <= 64
        ):
            return True, 2048, 8
    if (k_grp % 1024 == 0) and (k_span % 1024 == 0) and (k_span <= 8192):
        return True, 1024, 8
    return _select_act_quant_schedule(k, act_mode, do_hadamard, num_scale_groups, m)


_POLICY_REGISTERED = False
_INTERVAL_CACHE: dict[
    tuple[int, int, str, str, int], tuple[tuple[int, int, GemmTuningConfig], ...]
] = {}
_cuda_get_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_cuda_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def all_ptrs_aligned_16(*tensors: torch.Tensor | None) -> bool:
    """Return True if all non-None tensor base pointers are 16-byte aligned."""
    mask = 0
    for t in tensors:
        if t is not None:
            mask |= t.data_ptr()
    return (mask & 15) == 0


def fast_launch_available() -> bool:
    """Return True when the C-level fast kernel launcher is active and profiling is off."""
    return can_fast_launch(0, disallow_when_profiling=True)


def unwrap_jit_function(kernel_obj: Any) -> Any:
    """Unwrap `@libentry`/`@libtuner`/`@triton.heuristics` decorators to the underlying JITFunction."""
    cur, visited = kernel_obj, 0
    while hasattr(cur, "fn") and not hasattr(cur, "params") and visited < 8:
        cur, visited = cur.fn, visited + 1
    return cur


class LibFastEntry:
    """Thin callable handle delegating directly to `flag_gems.utils.fast_launcher`."""

    __slots__ = ("compiled_kernel", "handle")

    def __init__(self, ck: Any, handle: tuple[Any, ...]) -> None:
        """Bind a compiled Triton kernel and its extracted C-level launch handle."""
        self.compiled_kernel, self.handle = ck, handle

    def launch(
        self, gx: int, gy: int, gz: int, dev_idx: int, *runtime_args: Any
    ) -> None:
        """Invoke the compiled kernel on `(gx, gy, gz)` for `dev_idx`'s current stream."""
        if _cuda_get_device() == dev_idx:
            invoke_fast_handle(
                self.handle, gx, gy, gz, _cuda_raw_stream(dev_idx), runtime_args
            )
        else:
            with torch_device_fn.device(dev_idx):
                invoke_fast_handle(
                    self.handle, gx, gy, gz, _cuda_raw_stream(dev_idx), runtime_args
                )

    __call__ = launch


class FastKernelLauncher:
    """Bounded `O(1)` specialization cache backed by `flag_gems.utils.fast_launcher`."""

    __slots__ = ("jit_fn", "n_runtime_args", "max_entries", "_entries")

    def __init__(
        self,
        jit_fn: Any = None,
        n_runtime_args: int | None = None,
        max_entries: int = 512,
    ) -> None:
        """Initialize an empty specialization cache with FIFO eviction at `max_entries`."""
        self.jit_fn, self.n_runtime_args, self.max_entries, self._entries = (
            jit_fn,
            n_runtime_args,
            max_entries,
            {},
        )

    @staticmethod
    def can_fast_launch(ptr_mask: int = 0) -> bool:
        """Return True if fast C-level launch is permitted for `ptr_mask`."""
        return can_fast_launch(ptr_mask, disallow_when_profiling=True)

    @staticmethod
    def launch(
        entry: LibFastEntry, gx: int, gy: int, gz: int, dev_idx: int, *runtime_args: Any
    ) -> None:
        """Forward a launch call directly to `entry.launch`."""
        entry.launch(gx, gy, gz, dev_idx, *runtime_args)

    def get(self, key: Hashable) -> LibFastEntry | None:
        """Look up a cached `LibFastEntry` for `key`, or return None when unavailable."""
        return (
            self._entries.get(key)
            if can_fast_launch(0, disallow_when_profiling=True)
            else None
        )

    def bind(self, key: Hashable, ck: Any, jit_fn: Any = None) -> LibFastEntry | None:
        """Extract and cache a `LibFastEntry` for compiled kernel `ck` under `key`."""
        handle = extract_fast_handle(ck, jit_fn if jit_fn is not None else self.jit_fn)
        if handle is None:
            return None
        if len(self._entries) >= self.max_entries:
            self._entries.pop(next(iter(self._entries)))
        entry = LibFastEntry(ck, handle)
        self._entries[key] = entry
        return entry

    record = bind


@dataclass(frozen=True)
class IluvatarDeviceProps:
    """Hardware constants of Iluvatar CoreX BI-V150 (`ivcore11`, 16 CUs, warp_size=64)."""

    arch_name: str = "ivcore11"
    num_cus: int = 16
    warp_size: int = 64
    simds_per_cu: int = 4
    total_simds: int = 64
    lds_bytes_per_cu: int = 65536
    two_cta_lds_budget: int = 32768
    l2_bytes: int = 16 * 1024 * 1024
    hbm_bw_gbps: float = 409.6
    l2_bw_gbps: float = 1310.7
    int8_tops: float = 240.0
    bf16_tflops: float = 120.0
    launch_overhead_us: float = 2.8


DEFAULT_DEVICE_PROPS = IluvatarDeviceProps()
DEFAULT_DEVICE_TOPOLOGY = DeviceTopology(
    num_sms=DEFAULT_DEVICE_PROPS.num_cus,
    l2_cache_bytes=DEFAULT_DEVICE_PROPS.l2_bytes,
    smem_capacity_bytes=DEFAULT_DEVICE_PROPS.lds_bytes_per_cu,
    warp_size=DEFAULT_DEVICE_PROPS.warp_size,
    max_warps_per_cta=16,
    co_resident_smem_bytes=DEFAULT_DEVICE_PROPS.two_cta_lds_budget,
)


def _select_group_m(
    m: int, n: int, k: int, bm: int, bn: int, elem_bytes: int, hw: IluvatarDeviceProps
) -> int:
    """Bound L2 swizzle `group_m` so concurrent `B` wave tiles + `group_m` `A` tiles fit within 85% of 16 MiB L2."""
    if (m + bm - 1) // bm <= 1:
        return 4
    if m > 512 and k >= 2 * n and n <= 2048:
        # Tall-K skinny-N (`M > 512, K >= 2 * N, N <= 2048`): `group_m=1` sweeps
        # all N-tiles across 2 M-tiles (<16 MiB L2).
        return 1
    b_wave_bytes = max(1, hw.num_cus // 8) * bn * k * elem_bytes
    max_gm = max(
        1, (int(hw.l2_bytes * 0.85) - b_wave_bytes) // max(1, bm * k * elem_bytes)
    )
    return 8 if ((n > k or k >= 2 * n) and max_gm >= 8) else (4 if max_gm >= 4 else 1)


def _estimate_w8a8_latency_us(
    m: int,
    n: int,
    k: int,
    bm: int,
    bn: int,
    bk: int,
    sk: int,
    gm: int,
    warps: int,
    stages: int,
    hw: IluvatarDeviceProps = DEFAULT_DEVICE_PROPS,
) -> float:
    """Analytical `ivcore11` W8A8 latency estimator modeling `< 32 KiB` 2-CTA/CU occupancy, warps, and Split-K."""
    lds_bytes = stages * bk * (bm + bn)
    if (
        lds_bytes > hw.lds_bytes_per_cu
        or warps > 16
        or (sk > 1 and (k % (bk * sk) != 0))
    ):
        return float("inf")
    m_eff = max(m, 2)
    # `32 KiB` SMEM runs 1 CTA/CU on `ivcore11`; strict `< 32 KiB` (`24 KiB` at `BM=32`) enables 2 CTAs/CU.
    two_cta = (lds_bytes < hw.two_cta_lds_budget) and (warps <= 4)
    slots = hw.num_cus * (2 if two_cta else 1)
    warp_occ = 0.78 if (not two_cta and warps < 8) else 1.0
    grid_m, grid_n = (m_eff + bm - 1) // bm, (n + bn - 1) // bn
    total_ctas = grid_m * grid_n * sk
    rounds, cu_rounds = math.ceil(total_ctas / slots), math.ceil(
        total_ctas / max(hw.num_cus, 1)
    )
    tile_eff = (
        0.98
        if (bm >= 256 and bn >= 256)
        else (0.90 if (bm >= 128 and bn >= 128) else (0.80 if bn >= 128 else 0.76))
    )
    t_comp = (
        2.0
        * (grid_m * bm)
        * (grid_n * bn)
        * k
        / (hw.int8_tops * tile_eff * warp_occ * 1.0e6)
    ) / max(grid_efficiency(total_ctas, slots), 0.05)
    bn_dma = (
        (0.85 if cu_rounds >= 2 else 0.72)
        if bn >= 128
        else (0.82 if cu_rounds >= 2 else 0.56)
    )
    bk_dma = (1.12 if bk >= 128 else 0.92) * (1.0 if (stages >= 2 or sk >= 4) else 0.86)
    co_res = 1.14 if two_cta else 1.0
    tail_ctas = total_ctas - (rounds - 1) * slots
    tail_eff = (
        1.0
        if tail_ctas >= hw.num_cus
        else (0.65 + 0.35 * (tail_ctas / max(hw.num_cus, 1)))
    )
    sme_bw = (
        hw.hbm_bw_gbps
        * min(0.95, bn_dma * bk_dma)
        * co_res
        * warp_occ
        * min(1.0, total_ctas / float(slots))
        * (((rounds - 1) + tail_eff) / max(rounds, 1))
    )
    hbm_bytes = float(m_eff * k + n * k + (m_eff * n * 2 if sk == 1 else 0))
    l2_reread = float(
        max(0, math.ceil(grid_n / max(slots, 1)) - 1) * m_eff * k
        + max(0, grid_m - 1) * n * k
    )
    k_iters = math.ceil(k / max(1, bk * sk))
    t_s1 = (
        max(
            t_comp,
            (hbm_bytes / max(sme_bw * 1.0e3, 1.0))
            + (l2_reread / (hw.l2_bw_gbps * 1.0e3)),
        )
        + 0.9 * rounds
        + 0.22 * k_iters
    )
    if sk == 1:
        return t_s1
    part_bytes = float(sk * (grid_m * bm) * n * 4)
    red_bw = (
        hw.l2_bw_gbps if part_bytes <= (hw.l2_bytes * 0.75) else (hw.hbm_bw_gbps * 0.70)
    )
    return t_s1 + 1.8 + ((2.0 * part_bytes + m_eff * n * 2.0) / (red_bw * 1.0e3))


def select_gemm_tuning(
    m: int,
    cfg: QuantLayerConfig,
    epilogue_mode: int = 0,
    hw: IluvatarDeviceProps = DEFAULT_DEVICE_PROPS,
) -> GemmTuningConfig:
    """Select analytical SME tile/warps/stages/split_k for `(m, cfg, epilogue_mode)`."""
    n, k, bk, stages = cfg.shape_n, cfg.shape_k, 64, 2
    if cfg.quant_mode == "w8a16" and m < 32:
        return (
            GemmTuningConfig(16, 128 if n % 128 == 0 else 64, 64, 4, 1, 1, 1)
            if m <= 16
            else GemmTuningConfig(32, 64, 64, 2, 1, 1, 1)
        )
    if epilogue_mode == 2:
        bn_sub = cfg.interleave_block_cols
        if m <= 32 and bn_sub == 128:
            return GemmTuningConfig(32, 128, 64, 4, 1, 1, 8)
        if m <= 64:
            use_bk128 = (bn_sub == 128) and (k % 128 == 0)
            return GemmTuningConfig(
                64,
                bn_sub,
                128 if use_bk128 else bk,
                4,
                1 if use_bk128 else stages,
                1,
                8,
            )
        bm = 128 if m <= 256 else 256
        warps = (16 if bm >= 256 else 8) if bn_sub == 128 else 8
        return GemmTuningConfig(bm, bn_sub, bk, warps, stages, 1, 8)
    if epilogue_mode == 1:
        bn_blk = cfg.interleave_block_cols
        return GemmTuningConfig(
            64 if m <= 64 else (128 if m <= 256 else 256),
            bn_blk,
            bk,
            4 if m <= 64 else (8 if bn_blk == 128 else 4),
            stages,
            1,
            8,
        )
    # Wide-N projections (`N >= 32768`):
    # At `M <= 64`, `BM=64, BN=256, BK=64, stages=1` uses `(64 + 256) * 64 = 20 KiB` LDS
    # (`<= 32 KiB` `two_cta_lds_budget`) with `warps=4`, unlocking 2 co-resident CTAs/CU
    # (`32 active CTAs` across 16 CUs) to hide HBM weight-streaming latency.
    if n >= 32768:
        if m <= 64:
            if n % 256 == 0:
                return GemmTuningConfig(64, 256, bk, 4, 1, 1, 8)
            return GemmTuningConfig(
                64, 128 if n % 128 == 0 else 64, bk, 4, stages, 1, 8
            )
        bn = 256 if n % 256 == 0 else (128 if n % 128 == 0 else 64)
        bm = 128 if (m <= 256 or bn == 64) else 256
        warps = 4 if bn == 64 else (8 if (m <= 256 or bn == 128) else 16)
        return GemmTuningConfig(bm, bn, bk, warps, stages, 1, 8)

    # Small-M (`M <= 64`) general projections across arbitrary `(N, K)` aspect ratios:
    # - For `M <= 32`, `BM=32, BN=64, BK=128, S=2` (`24 KiB < 32 KiB`) unlocks 2 CTAs/CU,
    #   and `SK=4, S=1` (`12 KiB`) maximizes HBM concurrency on tall `K >= 4096`.
    # - For `33 <= M <= 64`, `BM=64, BN=64, BK=128, S=2` hits `32 KiB` (1 CTA/CU), where
    #   promoting `warps=8` fills all 4 SIMDs at 2 waves/SIMD and halves Split-K traffic (`SK=2`).
    m_eff = max(m, 2)
    if m <= 64:
        cands: list[GemmTuningConfig] = []
        for bm in ((32, 64) if m <= 32 else (64,)):
            gm64 = _select_group_m(m_eff, n, k, bm, 64, 1, hw)
            m_tiles = (m_eff + bm - 1) // bm
            w_bk128 = 4 if (stages * 128 * (bm + 64) < hw.two_cta_lds_budget) else 8
            cands.append(GemmTuningConfig(bm, 64, bk, 4, stages, 1, gm64))
            if k % 128 == 0 and (stages * 128 * (bm + 64) <= hw.lds_bytes_per_cu):
                cands.append(GemmTuningConfig(bm, 64, 128, w_bk128, stages, 1, gm64))
            if n % 128 == 0:
                gm128 = _select_group_m(m_eff, n, k, bm, 128, 1, hw)
                if (n // 128) * m_tiles >= (hw.num_cus * 4):
                    cands.append(GemmTuningConfig(bm, 128, bk, 4, stages, 1, gm128))
                need_sk = (k >= 4096 and (n // 128) * m_tiles <= (hw.num_cus * 2)) or (
                    (n // 64) * m_tiles < (hw.num_cus * 2) and k >= 2048
                )
                if need_sk and (k % (bk * 4) == 0):
                    cands.append(GemmTuningConfig(bm, 128, bk, 4, stages, 4, gm128))
                    if bm == 32 and (k % (128 * 4) == 0):
                        cands.append(GemmTuningConfig(32, 64, 128, 4, 1, 4, gm64))
                emit_bn64_sk2 = need_sk and (k % (bk * 2) == 0)
                if emit_bn64_sk2:
                    cands.append(GemmTuningConfig(bm, 128, bk, 4, stages, 2, gm128))
            else:
                emit_bn64_sk2 = (
                    (k % (bk * 2) == 0)
                    and k >= 2048
                    and ((n // 64) * m_tiles <= (hw.num_cus * 2))
                )
            if emit_bn64_sk2:
                cands.append(GemmTuningConfig(bm, 64, bk, 4, stages, 2, gm64))
                if k % 256 == 0:
                    cands.append(
                        GemmTuningConfig(bm, 64, 128, w_bk128, stages, 2, gm64)
                    )
        return min(
            cands,
            key=lambda t: _estimate_w8a8_latency_us(
                m_eff,
                n,
                k,
                t.block_m,
                t.block_n,
                t.block_k,
                t.split_k,
                t.group_m,
                t.num_warps,
                t.num_stages,
                hw,
            ),
        )
    if m <= 256:
        bn = 256 if (n % 256 == 0 and m > 128) else (128 if n % 128 == 0 else 64)
        return GemmTuningConfig(
            128,
            bn,
            bk,
            8 if bn >= 128 else 4,
            stages,
            1,
            _select_group_m(m, n, k, 128, bn, 1, hw),
        )
    bn = 256 if n % 256 == 0 else (128 if n % 128 == 0 else 64)
    bm, warps = (256 if bn >= 128 else 128), (
        16 if bn == 256 else (8 if bn == 128 else 4)
    )
    return GemmTuningConfig(
        bm, bn, bk, warps, stages, 1, _select_group_m(m, n, k, bm, bn, 1, hw)
    )


def get_interval_table(
    cfg: QuantLayerConfig, epilogue_mode: int = 0
) -> tuple[tuple[int, int, GemmTuningConfig], ...]:
    """Return cached merged `(m_lo, m_hi, GemmTuningConfig)` intervals for `(cfg, epilogue_mode)`."""
    key = (cfg.shape_n, cfg.shape_k, cfg.quant_mode, cfg.col_layout, epilogue_mode)
    if (cached := _INTERVAL_CACHE.get(key)) is not None:
        return cached
    res = merge_m_intervals(
        lambda m_val: select_gemm_tuning(m_val, cfg, epilogue_mode),
        sample_points=(
            8,
            9,
            16,
            17,
            31,
            32,
            33,
            64,
            65,
            128,
            129,
            256,
            257,
            512,
            513,
            16384,
        ),
    )
    _INTERVAL_CACHE[key] = res
    return res


@functools.lru_cache(maxsize=256)
def _cached_layer_cfg(
    n: int, k: int, quant_mode: str, col_layout: str
) -> QuantLayerConfig:
    """Memoize lightweight `QuantLayerConfig` keys used by `lookup_gemm_tuning`."""
    return QuantLayerConfig(
        shape_n=n,
        shape_k=k,
        quant_mode=quant_mode,
        hadamard_bs=0,
        col_layout=col_layout,
    )


def get_gemm_tuning(
    m: int, cfg: QuantLayerConfig, epilogue_mode: int = 0
) -> GemmTuningConfig:
    """Look up the analytical `GemmTuningConfig` for batch size `m` via the M-interval table."""
    for m_lo, m_hi, tuning in get_interval_table(cfg, epilogue_mode):
        if m_lo <= m <= m_hi:
            return tuning
    return select_gemm_tuning(m, cfg, epilogue_mode)


def lookup_gemm_tuning(
    m: int, n: int, k: int, quant_mode: str = "w8a8", epilogue_mode: int = 0
) -> GemmTuningConfig:
    """Look up analytical GEMM tuning directly from `(m, n, k, quant_mode, epilogue_mode)`."""
    return get_gemm_tuning(
        m,
        _cached_layer_cfg(
            n,
            k,
            quant_mode,
            "interleaved_64" if epilogue_mode in (1, 2) else "contiguous",
        ),
        epilogue_mode,
    )


def prepare_gemm_kernels(
    cfg: QuantLayerConfig,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Pre-compile and bind fast-launch handles for all M-intervals of quantized layer `cfg`."""
    from .quant_gemm import prewarm_quant_layer

    prewarm_quant_layer(cfg, torch.device(device), dtype)


def select_bf16_mm_config(configs: list[Any], args: dict[str, Any]) -> Any:
    """Analytically pick the lowest-latency BF16 `mm` config on BI-V150's 16 CUs without benchmarking."""
    m, n, k = int(args.get("M", 64)), int(args.get("N", 2048)), int(args.get("K", 2048))
    best_cfg, best_us = configs[0], float("inf")
    for cfg in configs:
        kw = cfg.kwargs
        bm, bn, sk = (
            int(kw.get("BLOCK_M", 64)),
            int(kw.get("BLOCK_N", 64)),
            int(kw.get("SPLIT_K", 1)),
        )
        # Model 16-CU wave quantization, 120 TFLOPS BF16 SME compute, and 409.6 GB/s HBM traffic.
        rounds = math.ceil(
            (((max(m, 1) + bm - 1) // bm) * ((n + bn - 1) // bn) * sk) / 16
        )
        comp = (rounds * 16 * 2.0 * bm * bn * math.ceil(k / sk)) / (120.0 * 1e6 * 0.72)
        mem = (2.0 * (m * k + k * n + m * n * sk)) / (409.6 * 1e3 * 0.75)
        est = max(comp, mem) + 2.8 + (5.0 if sk > 1 else 0.0)
        if est < best_us:
            best_us, best_cfg = est, cfg
    return best_cfg


def register_iluvatar_gemm_policy() -> str:
    """Register the zero-benchmark `ivcore11` analytical cost-model policy with `LibTuner`."""
    global _POLICY_REGISTERED
    policy_name = "iluvatar_ivcore11_cost_model"
    if not _POLICY_REGISTERED:
        from flag_gems.utils.libentry import LibTuner

        @LibTuner.register_policy(policy_name)
        def _iluvatar_policy(tuner_self, bench_fn, configs, args, kwargs):
            """Select the best BF16 `mm` config analytically without running GPU autotune trials."""
            best = select_bf16_mm_config(
                list(configs), getattr(tuner_self, "nargs", {})
            )
            return best, {best: [0.01, 0.01, 0.01]}

        _POLICY_REGISTERED = True
    return policy_name


def mixed_compact_enabled(
    num_seqs: int, max_query_len: int, total_q: int | None = None
) -> bool:
    """Return True when a mixed prefill+decode batch should use compacted prefill+decode dispatch."""
    if max_query_len <= 1:
        return False
    has_decode = (
        total_q is not None
        and num_seqs >= 8
        and (total_q - max_query_len) < 2 * (num_seqs - 1)
    )
    return num_seqs > 1 and (max_query_len >= 128 or has_decode)


def select_decode_splits(
    num_seqs: int, int8_kv: bool = True, v_int4: bool = True, num_kv_heads: int = 2
) -> tuple[int, int]:
    """Capture-invariant Split-KV selector `(splits, block_n)` across 16 CUs (64 SIMDs).

    With 1-warp Decode CTAs, BI-V150 provides `16 CUs * 4 SIMDs = 64` wave slots per wave.
    For `base_ctas = num_seqs * num_kv_heads >= 96` (e.g., `64 * 2 = 128`), `splits = 4`
    yields `512 CTAs = 8` exact full waves across 64 SIMDs while minimizing LSE merge cost.
    """
    if not int8_kv:
        return (64, 32) if num_seqs < 8 else (32, 16)
    if not v_int4:
        return (64 if num_seqs < 8 else (32 if num_seqs < 16 else 16)), 32
    base_ctas = num_seqs * max(1, num_kv_heads)
    return (
        4
        if base_ctas >= 96
        else (8 if base_ctas >= 64 else (16 if base_ctas >= 16 else 32))
    ), 32


def select_mixed_decode_splits(
    num_seqs: int,
    int8_kv: bool = True,
    v_int4: bool = True,
    num_kv_heads: int = 2,
    num_decode_seqs: int | None = None,
    max_decode_seq_len: int | None = None,
    mean_decode_seq_len: int | None = None,
) -> tuple[int, int]:
    """Zero-sync POD horizon Split-KV selector for Mixed Chunked-Prefill + Decode steps.

    Uses host-side scalar POD metadata (`num_decode_seqs`, `max_decode_seq_len`,
    `mean_decode_seq_len`) to balance Split-KV CTA waves and cap `splits` on short
    contexts without incurring any device-to-host synchronization.
    """
    eff_seqs = num_seqs if num_decode_seqs is None else max(1, int(num_decode_seqs))
    if (
        not (int8_kv and v_int4)
        or max_decode_seq_len is None
        or max_decode_seq_len <= 0
    ):
        return select_decode_splits(eff_seqs, int8_kv, v_int4, num_kv_heads)
    if (
        max_decode_seq_len >= 8192
        and num_kv_heads <= 4
        and (
            (32 <= eff_seqs <= 54)
            or (
                eff_seqs >= 48
                and mean_decode_seq_len is not None
                and mean_decode_seq_len > 0
                and mean_decode_seq_len < int(0.82 * max_decode_seq_len)
            )
        )
    ):
        return 16, 32
    base_ctas = eff_seqs * max(1, num_kv_heads)
    if base_ctas >= 96:
        s = 2 if max_decode_seq_len <= 1024 else 4
    elif base_ctas >= 64:
        s = 4 if max_decode_seq_len <= 1024 else 8
    elif base_ctas >= 32:
        s = 8 if max_decode_seq_len <= 2048 else 16
    elif base_ctas >= 16:
        s = (
            8
            if max_decode_seq_len <= 1024
            else (16 if max_decode_seq_len <= 6144 else 32)
        )
    else:
        s = (
            8
            if max_decode_seq_len <= 512
            else (16 if max_decode_seq_len <= 2048 else 32)
        )
    return s, 32


def select_decode_split_kv_config(
    num_seqs: int, int8_kv: bool = True, v_int4: bool = True, num_kv_heads: int = 2
) -> dict[str, int]:
    """Return full decode Split-KV kernel launch parameters (`block_m`, `block_n`, `warps`, `splits`)."""
    splits, block_n = select_decode_splits(num_seqs, int8_kv, v_int4, num_kv_heads)
    return {
        "block_m": 16,
        "block_n": block_n,
        "warps": 2 if (not int8_kv and num_seqs < 8) else 1,
        "splits": splits,
    }


__all__ = [
    "DEFAULT_DEVICE_PROPS",
    "DEFAULT_DEVICE_TOPOLOGY",
    "FastKernelLauncher",
    "IluvatarDeviceProps",
    "LibFastEntry",
    "all_ptrs_aligned_16",
    "fast_launch_available",
    "get_gemm_tuning",
    "get_interval_table",
    "int_align_spec",
    "lookup_gemm_tuning",
    "mixed_compact_enabled",
    "prepare_gemm_kernels",
    "register_iluvatar_gemm_policy",
    "select_bf16_mm_config",
    "select_decode_split_kv_config",
    "select_decode_splits",
    "select_gemm_tuning",
    "select_mixed_decode_splits",
    "unwrap_jit_function",
]
