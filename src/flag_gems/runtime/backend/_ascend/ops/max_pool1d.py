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

"""Ascend Triton/TLE implementation of ``max_pool1d`` (``aten::max_pool1d``).

Architecture
------------
Four unified dynamic-shape kernels (zero static shape ``tl.constexpr``; all
runtime dimensions, strides, padding, and dilation are passed with
``do_not_specialize``; only power-of-2 UB capacities and small pooling pattern
tags are compile-time constants):

1. ``_max_pool1d_split_kernel`` (even-aligned strided fast path for
   ``dilation == 1``, ``in_l == stride * out_l`` with ``(k, s, p)`` in
   ``{(2, 2, 0), (3, 2, 1), (5, 2, 2), (7, 2, 3), (4, 4, 0)}``):
   Uses contiguous ``tl.load`` (compiler auto-multi-buffered) + ``tl.reshape``
   + ``tl.split`` to deinterleave even/odd lanes without UB ``tl.gather``, and
   reuses pairwise maxima to cut ``tl.gather`` count to 0 (k=2,4), 1 (k=3),
   2 (k=5), or 3 (k=7). Tile capacity is selected dynamically via an analytical
   wave-balance cost model over all vector cores.
2. ``_max_pool1d_row_pack_kernel`` (general short/medium ``L_in <= 4096``,
   ``L_out <= 2048``):
   Packs multiple contiguous rows into a 1D UB buffer via ``tle.dsa.alloc`` +
   ``tle.dsa.pipeline(num_stages=2)`` + ``tle.dsa.copy`` with wave-balanced
   row counts, exact float32 reciprocal div/mod, UB ``tl.gather``, and IEEE-754
   NaN-propagating comparison.
3. ``_max_pool1d_long_seq_s2_kernel`` & ``_max_pool1d_long_seq_kernel`` (long
   sequences ``L_in > 4096`` or ``L_out > 2048`` with window span ``<= 4096``):
   Tiles along ``L_out`` across all vector cores, using the ``tl.split`` fast
   path (``OUT_TILE=2048``) for even ``(k=2,s=2,p=0)`` and ``(k=3,s=2,p=1)``
   and TLE-staged UB loads for arbitrary ``(k, s, p, d)``.
4. ``_max_pool1d_general_kernel`` (extreme window span ``> 4096`` or ``fp64``):
   Persistent grid-stride fallback with ``int64`` global indexing and bit-exact
   IEEE-754 ``f64 <-> int64`` order-preserving bijection for ``float64``.
"""

import logging
from contextlib import nullcontext

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_MAX_UB_IN = 4096
_MAX_UB_OUT = 2048
_SPLIT_MAX_OUT = 4096
_SPLIT_MAX_OUT_S4 = 2048
_LONG_S2_OUT_TILE = 2048
_WAVE_OVERHEAD_LANES = 600
_VECTORCORE_CACHE: dict[int, int] = {}

_SPLIT_PATTERNS: dict[tuple[int, int, int], tuple[int, int]] = {
    # (kernel_size, stride, padding) -> (k_mode, stride_c)
    (3, 1, 1): (1, 1),
    (2, 2, 0): (2, 2),
    (3, 2, 1): (3, 2),
    (5, 2, 2): (5, 2),
    (7, 2, 3): (7, 2),
    (4, 4, 0): (4, 4),
}


def _num_vectorcore(device_index: int) -> int:
    cached = _VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    props = driver.active.utils.get_device_properties(device_index)
    nvec = int(
        props["num_vectorcore"]
        if isinstance(props, dict)
        else getattr(props, "num_vectorcore")
    )
    if nvec <= 0:
        raise RuntimeError(f"Invalid num_vectorcore={nvec} for device {device_index}")
    _VECTORCORE_CACHE[device_index] = nvec
    return nvec


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


def _parse_1d_param(param, name: str, default=None) -> int:
    if param is None or (isinstance(param, (list, tuple)) and len(param) == 0):
        return default
    if isinstance(param, int):
        return param
    if isinstance(param, (list, tuple)) and len(param) == 1:
        return int(param[0])
    raise ValueError(f"Invalid {name}: {param}")


def _max_pool1d_output_size(
    in_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
    ceil_mode: bool = False,
) -> int:
    effective_kernel_size = (kernel_size - 1) * dilation + 1
    numerator = in_size + 2 * padding - effective_kernel_size
    if ceil_mode:
        output_size = (numerator + stride - 1) // stride + 1
        if (output_size - 1) * stride >= in_size + padding:
            output_size -= 1
    else:
        output_size = numerator // stride + 1
    return output_size


def _select_split_tiling(
    nc: int,
    out_l: int,
    nvec: int,
    max_out_cap: int,
) -> tuple[int, int]:
    """Select power-of-2 OUT_CAP and rows_per_tile minimizing max-core cost."""
    min_cap = max(64, _next_pow2(out_l))
    best_cost = None
    best_out_cap = min_cap
    best_rows = 1

    cap = min_cap
    while cap <= max_out_cap:
        max_rows = cap // out_l
        if max_rows >= 1:
            n_waves = max(1, (nc + nvec * max_rows - 1) // (nvec * max_rows))
            cost = n_waves * (cap + _WAVE_OVERHEAD_LANES)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_out_cap = cap
                # Prefer full-capacity unmasked stores when wave count is unchanged.
                n_tiles_full = (nc + max_rows - 1) // max_rows
                waves_full = (n_tiles_full + nvec - 1) // nvec
                if max_rows * out_l == cap and waves_full == n_waves and n_waves >= 2:
                    best_rows = max_rows
                else:
                    best_rows = min(
                        max_rows, max(1, (nc + nvec * n_waves - 1) // (nvec * n_waves))
                    )
        cap <<= 1

    return best_out_cap, best_rows


@libentry()
@triton.jit(
    do_not_specialize=[
        "nc",
        "in_l",
        "out_l",
        "inv_out_l",
        "rows_per_tile",
        "n_tiles",
        "full_tiles",
    ]
)
def _max_pool1d_split_kernel(
    in_ptr,
    out_ptr,
    nc,
    in_l,
    out_l,
    inv_out_l,
    rows_per_tile,
    n_tiles,
    full_tiles,
    OUT_CAP: tl.constexpr,
    STRIDE_C: tl.constexpr,
    K_MODE: tl.constexpr,
    IS_BF16: tl.constexpr,
    FULL_OUT: tl.constexpr,
    OUT_L_POW2: tl.constexpr,
):
    IN_CAP: tl.constexpr = STRIDE_C * OUT_CAP
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    out_offs = tl.arange(0, OUT_CAP)
    in_offs = tl.arange(0, IN_CAP)
    tile_out_elems = rows_per_tile * out_l
    out_valid = out_offs < tile_out_elems

    if K_MODE == 1 or K_MODE == 3 or K_MODE == 5 or K_MODE == 7:
        prev_idx = tl.maximum(out_offs - 1, 0)
        if OUT_L_POW2:
            ol = out_offs & (out_l - 1)
        else:
            r_est = (out_offs.to(tl.float32) * inv_out_l).to(tl.int32)
            rem_est = out_offs - r_est * out_l
            r = r_est + tl.where(rem_est >= out_l, 1, 0) - tl.where(rem_est < 0, 1, 0)
            ol = out_offs - r * out_l
        is_row_start = ol == 0
        if K_MODE == 1 or K_MODE == 5 or K_MODE == 7:
            next_idx = tl.minimum(out_offs + 1, OUT_CAP - 1)
            is_row_end = ol == (out_l - 1)
        if K_MODE == 7:
            prev2_idx = tl.maximum(out_offs - 2, 0)
            is_row_lt2 = ol < 2

    # 1. Full tiles: unmasked contiguous load (auto-multi-buffered by compiler).
    for tile_id in range(pid, full_tiles, nprog):
        row0 = tile_id * rows_per_tile
        gm_in_base = row0.to(tl.int64) * in_l
        x_raw = tl.load(in_ptr + gm_in_base + in_offs)

        if K_MODE == 1:
            x_f = x_raw.to(tl.float32) if IS_BF16 else x_raw
            x_g = x_raw.to(tl.float16, bitcast=True) if IS_BF16 else x_raw
            prev_g = tl.gather(x_g, prev_idx, 0)
            next_g = tl.gather(x_g, next_idx, 0)
            if IS_BF16:
                prev_v = prev_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
                next_v = next_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
            else:
                prev_v = prev_g
                next_v = next_g
            prev_v = tl.where(is_row_start, float("-inf"), prev_v)
            next_v = tl.where(is_row_end, float("-inf"), next_v)
            acc = tl.where((prev_v > x_f) | (prev_v != prev_v), prev_v, x_f)
            acc = tl.where((next_v > acc) | (next_v != next_v), next_v, acc)
        elif K_MODE == 4:
            e0_raw, o0_raw = tl.split(tl.reshape(x_raw, (2 * OUT_CAP, 2)))
            if IS_BF16:
                e0 = e0_raw.to(tl.float32)
                o0 = o0_raw.to(tl.float32)
            else:
                e0 = e0_raw
                o0 = o0_raw
            m0 = tl.where((o0 > e0) | (o0 != o0), o0, e0)
            e1, o1 = tl.split(tl.reshape(m0, (OUT_CAP, 2)))
            acc = tl.where((o1 > e1) | (o1 != o1), o1, e1)
        else:
            even_raw, odd_raw = tl.split(tl.reshape(x_raw, (OUT_CAP, 2)))
            if IS_BF16:
                even = even_raw.to(tl.float32)
                odd = odd_raw.to(tl.float32)
            else:
                even = even_raw
                odd = odd_raw
            m_pair = tl.where((odd > even) | (odd != odd), odd, even)

            if K_MODE == 2:
                acc = m_pair
            elif K_MODE == 3:
                odd_g = odd_raw.to(tl.float16, bitcast=True) if IS_BF16 else odd_raw
                prev_g = tl.gather(odd_g, prev_idx, 0)
                prev_v = (
                    prev_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
                    if IS_BF16
                    else prev_g
                )
                prev_v = tl.where(is_row_start, float("-inf"), prev_v)
                acc = tl.where((prev_v > m_pair) | (prev_v != prev_v), prev_v, m_pair)
            elif K_MODE == 5:
                prev_pair = tl.gather(m_pair, prev_idx, 0)
                prev_pair = tl.where(is_row_start, float("-inf"), prev_pair)
                acc = tl.where(
                    (prev_pair > m_pair) | (prev_pair != prev_pair), prev_pair, m_pair
                )
                even_g = even_raw.to(tl.float16, bitcast=True) if IS_BF16 else even_raw
                next_g = tl.gather(even_g, next_idx, 0)
                next_even = (
                    next_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
                    if IS_BF16
                    else next_g
                )
                next_even = tl.where(is_row_end, float("-inf"), next_even)
                acc = tl.where(
                    (next_even > acc) | (next_even != next_even), next_even, acc
                )
            else:  # K_MODE == 7
                prev_pair = tl.gather(m_pair, prev_idx, 0)
                prev_pair = tl.where(is_row_start, float("-inf"), prev_pair)
                acc = tl.where(
                    (prev_pair > m_pair) | (prev_pair != prev_pair), prev_pair, m_pair
                )
                next_pair = tl.gather(m_pair, next_idx, 0)
                next_pair = tl.where(is_row_end, float("-inf"), next_pair)
                acc = tl.where(
                    (next_pair > acc) | (next_pair != next_pair), next_pair, acc
                )
                odd_g = odd_raw.to(tl.float16, bitcast=True) if IS_BF16 else odd_raw
                prev2_g = tl.gather(odd_g, prev2_idx, 0)
                prev2_odd = (
                    prev2_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
                    if IS_BF16
                    else prev2_g
                )
                prev2_odd = tl.where(is_row_lt2, float("-inf"), prev2_odd)
                acc = tl.where(
                    (prev2_odd > acc) | (prev2_odd != prev2_odd), prev2_odd, acc
                )

        out_val = acc.to(out_ptr.dtype.element_ty)
        gm_out_base = row0.to(tl.int64) * out_l
        if FULL_OUT:
            tl.store(out_ptr + gm_out_base + out_offs, out_val)
        else:
            tl.store(out_ptr + gm_out_base + out_offs, out_val, mask=out_valid)

    # 2. Tail tiles: assigned to least-loaded cores first with masked load/store.
    pid_rem = full_tiles % nprog
    tail_slot = (pid - pid_rem + nprog) % nprog
    for tile_id in range(full_tiles + tail_slot, n_tiles, nprog):
        row0 = tile_id * rows_per_tile
        rem_rows = tl.minimum(rows_per_tile, nc - row0)
        rem_in = rem_rows * in_l
        rem_out = rem_rows * out_l
        gm_in_base = row0.to(tl.int64) * in_l
        x_raw = tl.load(in_ptr + gm_in_base + in_offs, mask=in_offs < rem_in, other=0)

        if K_MODE == 1:
            x_f = x_raw.to(tl.float32) if IS_BF16 else x_raw
            x_g = x_raw.to(tl.float16, bitcast=True) if IS_BF16 else x_raw
            prev_g = tl.gather(x_g, prev_idx, 0)
            next_g = tl.gather(x_g, next_idx, 0)
            if IS_BF16:
                prev_v = prev_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
                next_v = next_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
            else:
                prev_v = prev_g
                next_v = next_g
            prev_v = tl.where(is_row_start, float("-inf"), prev_v)
            next_v = tl.where(is_row_end, float("-inf"), next_v)
            acc = tl.where((prev_v > x_f) | (prev_v != prev_v), prev_v, x_f)
            acc = tl.where((next_v > acc) | (next_v != next_v), next_v, acc)
        elif K_MODE == 4:
            e0_raw, o0_raw = tl.split(tl.reshape(x_raw, (2 * OUT_CAP, 2)))
            if IS_BF16:
                e0 = e0_raw.to(tl.float32)
                o0 = o0_raw.to(tl.float32)
            else:
                e0 = e0_raw
                o0 = o0_raw
            m0 = tl.where((o0 > e0) | (o0 != o0), o0, e0)
            e1, o1 = tl.split(tl.reshape(m0, (OUT_CAP, 2)))
            acc = tl.where((o1 > e1) | (o1 != o1), o1, e1)
        else:
            even_raw, odd_raw = tl.split(tl.reshape(x_raw, (OUT_CAP, 2)))
            if IS_BF16:
                even = even_raw.to(tl.float32)
                odd = odd_raw.to(tl.float32)
            else:
                even = even_raw
                odd = odd_raw
            m_pair = tl.where((odd > even) | (odd != odd), odd, even)

            if K_MODE == 2:
                acc = m_pair
            elif K_MODE == 3:
                odd_g = odd_raw.to(tl.float16, bitcast=True) if IS_BF16 else odd_raw
                prev_g = tl.gather(odd_g, prev_idx, 0)
                prev_v = (
                    prev_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
                    if IS_BF16
                    else prev_g
                )
                prev_v = tl.where(is_row_start, float("-inf"), prev_v)
                acc = tl.where((prev_v > m_pair) | (prev_v != prev_v), prev_v, m_pair)
            elif K_MODE == 5:
                prev_pair = tl.gather(m_pair, prev_idx, 0)
                prev_pair = tl.where(is_row_start, float("-inf"), prev_pair)
                acc = tl.where(
                    (prev_pair > m_pair) | (prev_pair != prev_pair), prev_pair, m_pair
                )
                even_g = even_raw.to(tl.float16, bitcast=True) if IS_BF16 else even_raw
                next_g = tl.gather(even_g, next_idx, 0)
                next_even = (
                    next_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
                    if IS_BF16
                    else next_g
                )
                next_even = tl.where(is_row_end, float("-inf"), next_even)
                acc = tl.where(
                    (next_even > acc) | (next_even != next_even), next_even, acc
                )
            else:  # K_MODE == 7
                prev_pair = tl.gather(m_pair, prev_idx, 0)
                prev_pair = tl.where(is_row_start, float("-inf"), prev_pair)
                acc = tl.where(
                    (prev_pair > m_pair) | (prev_pair != prev_pair), prev_pair, m_pair
                )
                next_pair = tl.gather(m_pair, next_idx, 0)
                next_pair = tl.where(is_row_end, float("-inf"), next_pair)
                acc = tl.where(
                    (next_pair > acc) | (next_pair != next_pair), next_pair, acc
                )
                odd_g = odd_raw.to(tl.float16, bitcast=True) if IS_BF16 else odd_raw
                prev2_g = tl.gather(odd_g, prev2_idx, 0)
                prev2_odd = (
                    prev2_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
                    if IS_BF16
                    else prev2_g
                )
                prev2_odd = tl.where(is_row_lt2, float("-inf"), prev2_odd)
                acc = tl.where(
                    (prev2_odd > acc) | (prev2_odd != prev2_odd), prev2_odd, acc
                )

        out_val = acc.to(out_ptr.dtype.element_ty)
        gm_out_base = row0.to(tl.int64) * out_l
        tl.store(out_ptr + gm_out_base + out_offs, out_val, mask=out_offs < rem_out)


@libentry()
@triton.jit(
    do_not_specialize=[
        "nc",
        "in_l",
        "out_l",
        "inv_out_l",
        "rows_per_tile",
        "n_tiles",
        "full_tiles",
        "k_size",
        "stride",
        "padding",
        "dilation",
    ]
)
def _max_pool1d_row_pack_kernel(
    in_ptr,
    out_ptr,
    nc,
    in_l,
    out_l,
    inv_out_l,
    rows_per_tile,
    n_tiles,
    full_tiles,
    k_size,
    stride,
    padding,
    dilation,
    IN_CAP: tl.constexpr,
    OUT_CAP: tl.constexpr,
    K_STATIC: tl.constexpr,
    IS_BF16: tl.constexpr,
    FULL_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    out_offs = tl.arange(0, OUT_CAP)
    tile_out_elems = rows_per_tile * out_l
    out_valid = out_offs < tile_out_elems

    # Division-free exact vector integer div/mod for out_offs < 2^20, out_l >= 1.
    r_est = (out_offs.to(tl.float32) * inv_out_l).to(tl.int32)
    rem_est = out_offs - r_est * out_l
    r = r_est + tl.where(rem_est >= out_l, 1, 0) - tl.where(rem_est < 0, 1, 0)
    ol = out_offs - r * out_l

    in_base_ub = r * in_l
    start = ol * stride - padding

    if K_STATIC == 3:
        p0 = start
        p1 = start + dilation
        p2 = start + 2 * dilation
        v0 = (p0 >= 0) & (p0 < in_l)
        v1 = (p1 >= 0) & (p1 < in_l)
        v2 = (p2 >= 0) & (p2 < in_l)
        if FULL_OUT:
            i0 = tl.where(v0, in_base_ub + p0, 0)
            i1 = tl.where(v1, in_base_ub + p1, 0)
            i2 = tl.where(v2, in_base_ub + p2, 0)
        else:
            i0 = tl.where(v0 & out_valid, in_base_ub + p0, 0)
            i1 = tl.where(v1 & out_valid, in_base_ub + p1, 0)
            i2 = tl.where(v2 & out_valid, in_base_ub + p2, 0)
    elif K_STATIC == 2:
        p0 = start
        p1 = start + dilation
        v0 = (p0 >= 0) & (p0 < in_l)
        v1 = (p1 >= 0) & (p1 < in_l)
        if FULL_OUT:
            i0 = tl.where(v0, in_base_ub + p0, 0)
            i1 = tl.where(v1, in_base_ub + p1, 0)
        else:
            i0 = tl.where(v0 & out_valid, in_base_ub + p0, 0)
            i1 = tl.where(v1 & out_valid, in_base_ub + p1, 0)

    in_offs_cap = tl.arange(0, IN_CAP)
    acc_ty = tl.float32 if IS_BF16 else in_ptr.dtype.element_ty
    in_ub = tle.dsa.alloc(
        [IN_CAP], dtype=in_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    if FULL_OUT:
        out_ub = tle.dsa.alloc(
            [OUT_CAP], dtype=out_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
        )

    # 1. Full tiles: unmasked contiguous TLE DMA + double-buffered pipeline.
    n_full_it = (full_tiles - pid + nprog - 1) // nprog
    for it in tle.dsa.pipeline(0, n_full_it, 1, num_stages=2):
        tile_id = pid + it * nprog
        row0 = tile_id * rows_per_tile
        gm_in_base = row0.to(tl.int64) * in_l
        tle.dsa.copy(in_ptr + gm_in_base + in_offs_cap, in_ub, [IN_CAP])
        x_raw = tle.dsa.to_tensor(in_ub, writable=False)
        x_g = x_raw.to(tl.float16, bitcast=True) if IS_BF16 else x_raw

        if K_STATIC == 3:
            g0 = tl.gather(x_g, i0, 0)
            g1 = tl.gather(x_g, i1, 0)
            g2 = tl.gather(x_g, i2, 0)
            if IS_BF16:
                x0 = g0.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x1 = g1.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x2 = g2.to(tl.bfloat16, bitcast=True).to(tl.float32)
            else:
                x0, x1, x2 = g0, g1, g2
            x0 = tl.where(v0, x0, float("-inf"))
            x1 = tl.where(v1, x1, float("-inf"))
            x2 = tl.where(v2, x2, float("-inf"))
            acc = tl.where((x1 > x0) | (x1 != x1), x1, x0)
            acc = tl.where((x2 > acc) | (x2 != x2), x2, acc)
        elif K_STATIC == 2:
            g0 = tl.gather(x_g, i0, 0)
            g1 = tl.gather(x_g, i1, 0)
            if IS_BF16:
                x0 = g0.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x1 = g1.to(tl.bfloat16, bitcast=True).to(tl.float32)
            else:
                x0, x1 = g0, g1
            x0 = tl.where(v0, x0, float("-inf"))
            x1 = tl.where(v1, x1, float("-inf"))
            acc = tl.where((x1 > x0) | (x1 != x1), x1, x0)
        else:
            acc = tl.full((OUT_CAP,), float("-inf"), dtype=acc_ty)
            for k in range(0, k_size):
                pos = start + k * dilation
                valid = (pos >= 0) & (pos < in_l)
                safe_idx = tl.where(valid & out_valid, in_base_ub + pos, 0)
                v_g = tl.gather(x_g, safe_idx, 0)
                v = v_g.to(tl.bfloat16, bitcast=True).to(tl.float32) if IS_BF16 else v_g
                v_m = tl.where(valid, v, float("-inf"))
                acc = tl.where((v_m > acc) | (v_m != v_m), v_m, acc)

        out_val = acc.to(out_ptr.dtype.element_ty)
        gm_out_base = row0.to(tl.int64) * out_l
        if FULL_OUT:
            ob = tle.dsa.to_buffer(out_val, bind_buffer=out_ub)
            tle.dsa.copy(ob, out_ptr + gm_out_base + out_offs, [OUT_CAP])
        else:
            tl.store(out_ptr + gm_out_base + out_offs, out_val, mask=out_valid)

    # 2. Tail tiles: assigned to least-loaded cores first, separate from pipeline.
    pid_rem = full_tiles % nprog
    tail_slot = (pid - pid_rem + nprog) % nprog
    for tile_id in range(full_tiles + tail_slot, n_tiles, nprog):
        row0 = tile_id * rows_per_tile
        rem_rows = tl.minimum(rows_per_tile, nc - row0)
        rem_in = rem_rows * in_l
        rem_out = rem_rows * out_l
        gm_in_base = row0.to(tl.int64) * in_l
        x_raw = tl.load(
            in_ptr + gm_in_base + in_offs_cap, mask=in_offs_cap < rem_in, other=0
        )
        x_g = x_raw.to(tl.float16, bitcast=True) if IS_BF16 else x_raw

        t_out_valid = out_offs < rem_out
        if K_STATIC == 3:
            ti0 = tl.where(v0 & t_out_valid, in_base_ub + p0, 0)
            ti1 = tl.where(v1 & t_out_valid, in_base_ub + p1, 0)
            ti2 = tl.where(v2 & t_out_valid, in_base_ub + p2, 0)
            g0 = tl.gather(x_g, ti0, 0)
            g1 = tl.gather(x_g, ti1, 0)
            g2 = tl.gather(x_g, ti2, 0)
            if IS_BF16:
                x0 = g0.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x1 = g1.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x2 = g2.to(tl.bfloat16, bitcast=True).to(tl.float32)
            else:
                x0, x1, x2 = g0, g1, g2
            x0 = tl.where(v0, x0, float("-inf"))
            x1 = tl.where(v1, x1, float("-inf"))
            x2 = tl.where(v2, x2, float("-inf"))
            acc = tl.where((x1 > x0) | (x1 != x1), x1, x0)
            acc = tl.where((x2 > acc) | (x2 != x2), x2, acc)
        elif K_STATIC == 2:
            ti0 = tl.where(v0 & t_out_valid, in_base_ub + p0, 0)
            ti1 = tl.where(v1 & t_out_valid, in_base_ub + p1, 0)
            g0 = tl.gather(x_g, ti0, 0)
            g1 = tl.gather(x_g, ti1, 0)
            if IS_BF16:
                x0 = g0.to(tl.bfloat16, bitcast=True).to(tl.float32)
                x1 = g1.to(tl.bfloat16, bitcast=True).to(tl.float32)
            else:
                x0, x1 = g0, g1
            x0 = tl.where(v0, x0, float("-inf"))
            x1 = tl.where(v1, x1, float("-inf"))
            acc = tl.where((x1 > x0) | (x1 != x1), x1, x0)
        else:
            acc = tl.full((OUT_CAP,), float("-inf"), dtype=acc_ty)
            for k in range(0, k_size):
                pos = start + k * dilation
                valid = (pos >= 0) & (pos < in_l)
                safe_idx = tl.where(valid & t_out_valid, in_base_ub + pos, 0)
                v_g = tl.gather(x_g, safe_idx, 0)
                v = v_g.to(tl.bfloat16, bitcast=True).to(tl.float32) if IS_BF16 else v_g
                v_m = tl.where(valid, v, float("-inf"))
                acc = tl.where((v_m > acc) | (v_m != v_m), v_m, acc)

        out_val = acc.to(out_ptr.dtype.element_ty)
        gm_out_base = row0.to(tl.int64) * out_l
        tl.store(out_ptr + gm_out_base + out_offs, out_val, mask=t_out_valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "nc",
        "in_l",
        "out_l",
        "half_l",
        "n_tiles",
        "full_tiles",
    ]
)
def _max_pool1d_ceil_s2_2d_kernel(
    in_ptr,
    out_ptr,
    nc,
    in_l,
    out_l,
    half_l,
    n_tiles,
    full_tiles,
    R_TILE: tl.constexpr,
    HALF_CAP: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    OUT_CAP: tl.constexpr = R_TILE * HALF_CAP
    IN_CAP: tl.constexpr = 2 * OUT_CAP
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    in_offs = tl.arange(0, IN_CAP)
    out_offs = tl.arange(0, OUT_CAP)
    prev_idx = tl.maximum(out_offs - 1, 0)
    is_row_start = (out_offs & (HALF_CAP - 1)) == 0
    r_offs = tl.arange(0, R_TILE)
    c_offs = tl.arange(0, HALF_CAP)

    # 1. Full row-packed tiles: contiguous 1D load + 2D strided row store.
    for tid in range(pid, full_tiles, nprog):
        row0 = tid * R_TILE
        gm_in_base = row0.to(tl.int64) * in_l
        x_raw = tl.load(in_ptr + gm_in_base + in_offs)
        even_raw, odd_raw = tl.split(tl.reshape(x_raw, (OUT_CAP, 2)))
        if IS_BF16:
            even = even_raw.to(tl.float32)
            odd = odd_raw.to(tl.float32)
        else:
            even = even_raw
            odd = odd_raw
        m_pair = tl.where((odd > even) | (odd != odd), odd, even)
        odd_g = odd_raw.to(tl.float16, bitcast=True) if IS_BF16 else odd_raw
        prev_g = tl.gather(odd_g, prev_idx, 0)
        prev_v = (
            prev_g.to(tl.bfloat16, bitcast=True).to(tl.float32) if IS_BF16 else prev_g
        )
        prev_v = tl.where(is_row_start, float("-inf"), prev_v)
        acc = tl.where((prev_v > m_pair) | (prev_v != prev_v), prev_v, m_pair)
        out_2d = tl.reshape(acc.to(out_ptr.dtype.element_ty), (R_TILE, HALF_CAP))
        out_ptrs = (
            out_ptr + (row0.to(tl.int64) + r_offs[:, None]) * out_l + c_offs[None, :]
        )
        tl.store(out_ptrs, out_2d)

    # 2. Tail tile when nc % R_TILE != 0.
    pid_rem = full_tiles % nprog
    tail_slot = (pid - pid_rem + nprog) % nprog
    for tid in range(full_tiles + tail_slot, n_tiles, nprog):
        row0 = tid * R_TILE
        rem_rows = tl.minimum(R_TILE, nc - row0)
        rem_in = rem_rows * in_l
        gm_in_base = row0.to(tl.int64) * in_l
        x_raw = tl.load(in_ptr + gm_in_base + in_offs, mask=in_offs < rem_in, other=0)
        even_raw, odd_raw = tl.split(tl.reshape(x_raw, (OUT_CAP, 2)))
        if IS_BF16:
            even = even_raw.to(tl.float32)
            odd = odd_raw.to(tl.float32)
        else:
            even = even_raw
            odd = odd_raw
        m_pair = tl.where((odd > even) | (odd != odd), odd, even)
        odd_g = odd_raw.to(tl.float16, bitcast=True) if IS_BF16 else odd_raw
        prev_g = tl.gather(odd_g, prev_idx, 0)
        prev_v = (
            prev_g.to(tl.bfloat16, bitcast=True).to(tl.float32) if IS_BF16 else prev_g
        )
        prev_v = tl.where(is_row_start, float("-inf"), prev_v)
        acc = tl.where((prev_v > m_pair) | (prev_v != prev_v), prev_v, m_pair)
        out_2d = tl.reshape(acc.to(out_ptr.dtype.element_ty), (R_TILE, HALF_CAP))
        out_ptrs = (
            out_ptr + (row0.to(tl.int64) + r_offs[:, None]) * out_l + c_offs[None, :]
        )
        tl.store(out_ptrs, out_2d, mask=r_offs[:, None] < rem_rows)

    # 3. Vectorized ceil_mode extra tail element: out[r, half_l] = in[r, in_l - 1].
    e_offs = tl.arange(0, 256)
    n_eblk = (nc + 255) // 256
    for ebid in range(pid, n_eblk, nprog):
        r_ids = ebid.to(tl.int64) * 256 + e_offs
        r_mask = r_ids < nc
        last_v = tl.load(in_ptr + r_ids * in_l + (in_l - 1), mask=r_mask, other=0)
        tl.store(out_ptr + r_ids * out_l + half_l, last_v, mask=r_mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "nc",
        "in_l",
        "out_l",
        "half_l",
        "full_ol",
        "total_full_tiles",
        "has_tail",
    ]
)
def _max_pool1d_long_seq_s2_kernel(
    in_ptr,
    out_ptr,
    nc,
    in_l,
    out_l,
    half_l,
    full_ol,
    total_full_tiles,
    has_tail,
    OUT_TILE: tl.constexpr,
    K_MODE: tl.constexpr,  # 2: k=2,s=2,p=0; 3: k=3,s=2,p=1
    IS_BF16: tl.constexpr,
    CEIL_EXTRA: tl.constexpr,
):
    IN_CAP: tl.constexpr = 2 * OUT_TILE
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    in_offs = tl.arange(0, IN_CAP)
    out_offs = tl.arange(0, OUT_TILE)
    acc_ty = tl.float32 if IS_BF16 else in_ptr.dtype.element_ty
    if K_MODE == 3:
        prev_idx = tl.maximum(out_offs - 1, 0)
        is_lane0 = out_offs == 0

    safe_full_ol = tl.maximum(full_ol, 1)

    # 1. Full OUT_TILE interior tiles: unmasked load & store.
    for tid in range(pid, total_full_tiles, nprog):
        row = tid // safe_full_ol
        ol_idx = tid % safe_full_ol
        ol0 = ol_idx * OUT_TILE
        row_in_base = row.to(tl.int64) * in_l
        gm_in_base = row_in_base + 2 * ol0

        x_raw = tl.load(in_ptr + gm_in_base + in_offs)
        even_raw, odd_raw = tl.split(tl.reshape(x_raw, (OUT_TILE, 2)))
        if IS_BF16:
            even = even_raw.to(tl.float32)
            odd = odd_raw.to(tl.float32)
        else:
            even = even_raw
            odd = odd_raw
        acc = tl.where((odd > even) | (odd != odd), odd, even)

        if K_MODE == 3:
            odd_g = odd_raw.to(tl.float16, bitcast=True) if IS_BF16 else odd_raw
            prev_g = tl.gather(odd_g, prev_idx, 0)
            prev_v = (
                prev_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
                if IS_BF16
                else prev_g
            )
            left_pos = tl.maximum(2 * ol0 - 1, 0)
            left_raw = tl.load(in_ptr + row_in_base + left_pos)
            left_f = left_raw.to(acc_ty)
            left_val = tl.where(ol0 > 0, left_f, float("-inf"))
            prev_v = tl.where(is_lane0, left_val, prev_v)
            acc = tl.where((prev_v > acc) | (prev_v != prev_v), prev_v, acc)

        out_val = acc.to(out_ptr.dtype.element_ty)
        gm_out_base = row.to(tl.int64) * out_l + ol0
        tl.store(out_ptr + gm_out_base + out_offs, out_val)

    # 2. Partial tail tile per row when half_l % OUT_TILE != 0.
    if has_tail != 0:
        pid_rem = total_full_tiles % nprog
        tail_slot = (pid - pid_rem + nprog) % nprog
        ol0 = full_ol * OUT_TILE
        rem_out = half_l - ol0
        rem_in = 2 * rem_out
        for row in range(tail_slot, nc, nprog):
            row_in_base = row.to(tl.int64) * in_l
            gm_in_base = row_in_base + 2 * ol0
            x_raw = tl.load(
                in_ptr + gm_in_base + in_offs, mask=in_offs < rem_in, other=0
            )
            even_raw, odd_raw = tl.split(tl.reshape(x_raw, (OUT_TILE, 2)))
            if IS_BF16:
                even = even_raw.to(tl.float32)
                odd = odd_raw.to(tl.float32)
            else:
                even = even_raw
                odd = odd_raw
            acc = tl.where((odd > even) | (odd != odd), odd, even)

            if K_MODE == 3:
                odd_g = odd_raw.to(tl.float16, bitcast=True) if IS_BF16 else odd_raw
                prev_g = tl.gather(odd_g, prev_idx, 0)
                prev_v = (
                    prev_g.to(tl.bfloat16, bitcast=True).to(tl.float32)
                    if IS_BF16
                    else prev_g
                )
                left_pos = tl.maximum(2 * ol0 - 1, 0)
                left_raw = tl.load(in_ptr + row_in_base + left_pos)
                left_f = left_raw.to(acc_ty)
                left_val = tl.where(ol0 > 0, left_f, float("-inf"))
                prev_v = tl.where(is_lane0, left_val, prev_v)
                acc = tl.where((prev_v > acc) | (prev_v != prev_v), prev_v, acc)

            out_val = acc.to(out_ptr.dtype.element_ty)
            gm_out_base = row.to(tl.int64) * out_l + ol0
            tl.store(out_ptr + gm_out_base + out_offs, out_val, mask=out_offs < rem_out)

    # 3. Vectorized ceil_mode extra tail element: out[row, half_l] = in[row, in_l - 1].
    if CEIL_EXTRA:
        e_offs = tl.arange(0, 256)
        n_eblk = (nc + 255) // 256
        for ebid in range(pid, n_eblk, nprog):
            r_ids = ebid.to(tl.int64) * 256 + e_offs
            r_mask = r_ids < nc
            last_v = tl.load(in_ptr + r_ids * in_l + (in_l - 1), mask=r_mask, other=0)
            tl.store(out_ptr + r_ids * out_l + half_l, last_v, mask=r_mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "nc",
        "in_l",
        "out_l",
        "k_size",
        "stride",
        "padding",
        "dilation",
        "ol_tiles",
        "full_ol_start",
        "full_ol_count",
        "total_full_tiles",
        "total_edge_tiles",
    ]
)
def _max_pool1d_long_seq_kernel(
    in_ptr,
    out_ptr,
    nc,
    in_l,
    out_l,
    k_size,
    stride,
    padding,
    dilation,
    ol_tiles,
    full_ol_start,
    full_ol_count,
    total_full_tiles,
    total_edge_tiles,
    IN_CAP: tl.constexpr,
    OUT_TILE: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    in_offs = tl.arange(0, IN_CAP)
    out_offs = tl.arange(0, OUT_TILE)
    rel_base = out_offs * stride
    acc_ty = tl.float32 if IS_BF16 else in_ptr.dtype.element_ty

    in_ub = tle.dsa.alloc(
        [IN_CAP], dtype=in_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    out_ub = tle.dsa.alloc(
        [OUT_TILE], dtype=out_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )

    safe_full_ol = tl.maximum(full_ol_count, 1)

    # 1. Interior tiles: input slice [in_lo, in_lo + IN_CAP) strictly in [0, in_l)
    #    and output slice [ol0, ol0 + OUT_TILE) strictly in [0, out_l).
    n_full_it = (total_full_tiles - pid + nprog - 1) // nprog
    for it in tle.dsa.pipeline(0, n_full_it, 1, num_stages=2):
        tid = pid + it * nprog
        row = tid // safe_full_ol
        ol_idx = full_ol_start + (tid % safe_full_ol)
        ol0 = ol_idx * OUT_TILE
        in_lo = ol0 * stride - padding

        gm_in_base = row.to(tl.int64) * in_l + in_lo
        tle.dsa.copy(in_ptr + gm_in_base + in_offs, in_ub, [IN_CAP])
        x_raw = tle.dsa.to_tensor(in_ub, writable=False)
        x_g = x_raw.to(tl.float16, bitcast=True) if IS_BF16 else x_raw

        acc = tl.full((OUT_TILE,), float("-inf"), dtype=acc_ty)
        for k in range(0, k_size):
            rel = rel_base + k * dilation
            v_g = tl.gather(x_g, rel, 0)
            v = v_g.to(tl.bfloat16, bitcast=True).to(tl.float32) if IS_BF16 else v_g
            acc = tl.where((v > acc) | (v != v), v, acc)

        out_val = acc.to(out_ptr.dtype.element_ty)
        gm_out_base = row.to(tl.int64) * out_l + ol0
        ob = tle.dsa.to_buffer(out_val, bind_buffer=out_ub)
        tle.dsa.copy(ob, out_ptr + gm_out_base + out_offs, [OUT_TILE])

    # 2. Edge tiles (left/right padding or partial tail): separate masked load path.
    edge_per_row = tl.maximum(ol_tiles - full_ol_count, 1)
    pid_rem = total_full_tiles % nprog
    edge_slot = (pid - pid_rem + nprog) % nprog
    for tid in range(edge_slot, total_edge_tiles, nprog):
        row = tid // edge_per_row
        e_idx = tid % edge_per_row
        ol_idx = tl.where(e_idx < full_ol_start, e_idx, e_idx + full_ol_count)
        ol0 = ol_idx * OUT_TILE
        in_lo_raw = ol0 * stride - padding
        in_lo = tl.maximum(in_lo_raw, 0)
        in_rem = tl.maximum(in_l - in_lo, 0)

        gm_in_base = row.to(tl.int64) * in_l + in_lo
        x_raw = tl.load(in_ptr + gm_in_base + in_offs, mask=in_offs < in_rem, other=0)
        x_g = x_raw.to(tl.float16, bitcast=True) if IS_BF16 else x_raw

        ol = ol0 + out_offs
        out_valid = ol < out_l
        start = ol * stride - padding
        acc = tl.full((OUT_TILE,), float("-inf"), dtype=acc_ty)
        for k in range(0, k_size):
            pos = start + k * dilation
            valid = (pos >= 0) & (pos < in_l)
            rel = tl.where(valid & out_valid, pos - in_lo, 0)
            v_g = tl.gather(x_g, rel, 0)
            v = v_g.to(tl.bfloat16, bitcast=True).to(tl.float32) if IS_BF16 else v_g
            v_m = tl.where(valid, v, float("-inf"))
            acc = tl.where((v_m > acc) | (v_m != v_m), v_m, acc)

        out_val = acc.to(out_ptr.dtype.element_ty)
        gm_out_base = row.to(tl.int64) * out_l + ol0
        tl.store(out_ptr + gm_out_base + out_offs, out_val, mask=out_valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "in_l",
        "out_l",
        "total",
        "k_size",
        "stride",
        "padding",
        "dilation",
    ]
)
def _max_pool1d_general_kernel(
    in_ptr,
    out_ptr,
    in_l,
    out_l,
    total,
    k_size,
    stride,
    padding,
    dilation,
    BLOCK: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_blocks = (total + BLOCK - 1) // BLOCK
    offs = tl.arange(0, BLOCK)
    acc_ty = (
        tl.int64 if IS_FP64 else (tl.float32 if IS_BF16 else in_ptr.dtype.element_ty)
    )

    for bid in range(pid, n_blocks, nprog):
        out_idx = bid.to(tl.int64) * BLOCK + offs
        out_mask = out_idx < total
        nc_idx = out_idx // out_l
        ol_idx = out_idx % out_l
        in_base = nc_idx * in_l
        start = ol_idx * stride - padding

        if IS_FP64:
            # Order-preserving IEEE-754 f64 <-> signed int64 bijection:
            # avoids f64 vector ops unsupported by Ascend hivm.hir.vbrc.
            neg_inf_bits = -4503599627370496  # 0xFFF0000000000000 (-inf)
            neg_inf_key = -9218868437227405313  # key(-inf) = 0x800FFFFFFFFFFFFF
            exp_inf_mask = 9218868437227405312  # 0x7FF0000000000000
            abs_mask = 9223372036854775807  # 0x7FFFFFFFFFFFFFFF
            acc_bits = tl.full((BLOCK,), neg_inf_bits, dtype=tl.int64)
            acc_key = tl.full((BLOCK,), neg_inf_key, dtype=tl.int64)
            acc_nan = tl.full((BLOCK,), False, dtype=tl.int1)
            for k in range(0, k_size):
                pos = start + k * dilation
                valid = out_mask & (pos >= 0) & (pos < in_l)
                safe_pos = tl.minimum(tl.maximum(pos, 0), in_l - 1)
                b = tl.load(
                    in_ptr + in_base + safe_pos, mask=out_mask, other=neg_inf_bits
                )
                b = tl.where(valid, b, neg_inf_bits)
                is_nan = (b & abs_mask) > exp_inf_mask
                key = b ^ ((b >> 63) & abs_mask)
                take = is_nan | ((~acc_nan) & (key > acc_key))
                acc_bits = tl.where(take, b, acc_bits)
                acc_key = tl.where(take, key, acc_key)
                acc_nan = acc_nan | is_nan
            tl.store(out_ptr + out_idx, acc_bits, mask=out_mask)
        else:
            acc = tl.full((BLOCK,), float("-inf"), dtype=acc_ty)
            for k in range(0, k_size):
                pos = start + k * dilation
                valid = out_mask & (pos >= 0) & (pos < in_l)
                safe_pos = tl.minimum(tl.maximum(pos, 0), in_l - 1)
                val = tl.load(in_ptr + in_base + safe_pos, mask=out_mask, other=0)
                val = val.to(acc_ty)
                val_m = tl.where(valid, val, float("-inf"))
                acc = tl.where((val_m > acc) | (val_m != val_m), val_m, acc)

            tl.store(out_ptr + out_idx, acc.to(out_ptr.dtype.element_ty), mask=out_mask)


@triton.jit
def _f64_add_bits(a_in, b_in):
    """Bit-exact IEEE-754 binary64 addition in int64 arithmetic."""
    ABS_MASK: tl.constexpr = 0x7FFFFFFFFFFFFFFF
    EXP_MASK: tl.constexpr = 0x7FF
    FRAC_MASK: tl.constexpr = 0x000FFFFFFFFFFFFF
    IMP_BIT: tl.constexpr = 0x0010000000000000
    QNAN: tl.constexpr = 0x7FF8000000000000

    abs_a = a_in & ABS_MASK
    abs_b = b_in & ABS_MASK
    swap = abs_a < abs_b
    a = tl.where(swap, b_in, a_in)
    b = tl.where(swap, a_in, b_in)
    abs_a = a & ABS_MASK
    abs_b = b & ABS_MASK

    sign_a = a < 0
    sign_b = b < 0
    exp_a = (abs_a >> 52) & EXP_MASK
    exp_b = (abs_b >> 52) & EXP_MASK
    frac_a = abs_a & FRAC_MASK
    frac_b = abs_b & FRAC_MASK

    is_nan = ((exp_a == EXP_MASK) & (frac_a != 0)) | (
        (exp_b == EXP_MASK) & (frac_b != 0)
    )
    a_inf = (exp_a == EXP_MASK) & (frac_a == 0)
    b_inf = (exp_b == EXP_MASK) & (frac_b == 0)
    inf_nan = a_inf & b_inf & (sign_a != sign_b)

    sig_a = tl.where(exp_a == 0, frac_a, frac_a | IMP_BIT) << 3
    sig_b = tl.where(exp_b == 0, frac_b, frac_b | IMP_BIT) << 3
    ea = tl.where(exp_a == 0, 1, exp_a)
    eb = tl.where(exp_b == 0, 1, exp_b)
    diff = ea - eb
    shift = tl.minimum(diff, 60)
    shifted_b = sig_b >> shift
    dropped_mask = (tl.full(sig_b.shape, 1, tl.int64) << shift) - 1
    sticky = tl.where(
        diff >= 60,
        (sig_b != 0).to(tl.int64),
        ((sig_b & dropped_mask) != 0).to(tl.int64),
    )
    sig_b_al = shifted_b | sticky

    same_sign = sign_a == sign_b
    sum_sig = tl.where(same_sign, sig_a + sig_b_al, sig_a - sig_b_al)

    carry = (sum_sig & (tl.full(sum_sig.shape, 1, tl.int64) << 56)) != 0
    ea_c = tl.where(carry, ea + 1, ea)
    sum_c = tl.where(carry, (sum_sig >> 1) | (sum_sig & 1), sum_sig)

    top_bit: tl.constexpr = 1 << 55
    s = sum_c
    e = ea_c
    for step in tl.static_range(0, 6):
        k: tl.constexpr = 1 << (5 - step)
        need = (s != 0) & (e > k) & ((s >> (56 - k)) == 0)
        s = tl.where(need, s << k, s)
        e = tl.where(need, e - k, e)
    need1 = (s != 0) & (e > 1) & ((s & top_bit) == 0)
    s = tl.where(need1, s << 1, s)
    e = tl.where(need1, e - 1, e)

    grs = s & 7
    mant = s >> 3
    round_up = (grs > 4) | ((grs == 4) & ((mant & 1) != 0))
    mant = mant + round_up.to(tl.int64)
    ovf = (mant & (tl.full(mant.shape, 1, tl.int64) << 53)) != 0
    mant = tl.where(ovf, mant >> 1, mant)
    e = tl.where(ovf, e + 1, e)

    is_sub = (mant & IMP_BIT) == 0
    out_exp = tl.where(is_sub, 0, e)
    out_frac = mant & FRAC_MASK
    inf_bits = EXP_MASK << 52
    fin_mag = tl.where(out_exp >= EXP_MASK, inf_bits, (out_exp << 52) | out_frac)
    sign_bit = tl.where(sign_a, tl.full(a.shape, -9223372036854775808, tl.int64), 0)
    zero_sign = tl.where(
        sign_a & sign_b, tl.full(a.shape, -9223372036854775808, tl.int64), 0
    )
    finite_res = tl.where(sum_sig == 0, zero_sign, sign_bit | fin_mag)

    res = tl.where(abs_b == 0, tl.where(abs_a == 0, zero_sign, a), finite_res)
    res = tl.where(a_inf, a, res)
    res = tl.where(is_nan | inf_nan, QNAN, res)
    return res


@libentry()
@triton.jit(
    do_not_specialize=[
        "in_l",
        "out_l",
        "total_out",
        "kernel_w",
        "stride_w",
        "padding_w",
        "dilation_w",
    ]
)
def _max_pool1d_with_indices_kernel(
    in_ptr,
    out_ptr,
    idx_ptr,
    in_l,
    out_l,
    total_out,
    kernel_w,
    stride_w,
    padding_w,
    dilation_w,
    BLOCK: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    """Dynamic 1-D max pooling kernel returning both values and argmax indices."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    n_blocks = tl.cdiv(total_out.to(tl.int64), BLOCK)
    offs = tl.arange(0, BLOCK).to(tl.int64)

    for b in range(pid, n_blocks, nprog):
        o_idx = b * BLOCK + offs
        o_mask = o_idx < total_out
        nc_idx = o_idx // out_l
        ol_idx = o_idx - nc_idx * out_l
        in_base = nc_idx * in_l
        l_start = ol_idx * stride_w - padding_w
        l_init = tl.where(
            l_start < 0,
            l_start + ((-l_start + dilation_w - 1) // dilation_w) * dilation_w,
            l_start,
        )
        max_idx = l_init
        has_val = tl.zeros([BLOCK], dtype=tl.int1)

        if IS_FP64:
            max_bits = tl.full([BLOCK], -4503599627370496, tl.int64)  # -inf
            max_key = tl.full([BLOCK], -9223372036854775808, tl.int64)
            for k in range(0, kernel_w):
                pos = l_start + k * dilation_w
                valid = o_mask & (pos >= 0) & (pos < in_l)
                safe_pos = tl.where(valid, pos, 0)
                bits = tl.load(in_ptr + in_base + safe_pos, mask=valid, other=0)
                abs_b = bits & 0x7FFFFFFFFFFFFFFF
                is_nan = abs_b > 0x7FF0000000000000
                cur_nan = (max_bits & 0x7FFFFFFFFFFFFFFF) > 0x7FF0000000000000
                key = tl.where(bits < 0, -(abs_b) - 1, bits)
                take = valid & ((~has_val) | ((~cur_nan) & ((key > max_key) | is_nan)))
                max_bits = tl.where(take, bits, max_bits)
                max_key = tl.where(take, key, max_key)
                max_idx = tl.where(take, pos, max_idx)
                has_val = has_val | valid
            tl.store(out_ptr + o_idx, max_bits, mask=o_mask)
        else:
            cmp_ty: tl.constexpr = tl.float32 if IS_BF16 else in_ptr.dtype.element_ty
            max_val = tl.full([BLOCK], float("-inf"), cmp_ty)
            for k in range(0, kernel_w):
                pos = l_start + k * dilation_w
                valid = o_mask & (pos >= 0) & (pos < in_l)
                safe_pos = tl.where(valid, pos, 0)
                val = tl.load(
                    in_ptr + in_base + safe_pos, mask=valid, other=float("-inf")
                )
                if IS_BF16:
                    val = val.to(tl.float32)
                cur_nan = max_val != max_val
                take = valid & (
                    (~has_val) | ((~cur_nan) & ((val > max_val) | (val != val)))
                )
                max_val = tl.where(take, val, max_val)
                max_idx = tl.where(take, pos, max_idx)
                has_val = has_val | valid
            tl.store(
                out_ptr + o_idx,
                max_val.to(out_ptr.dtype.element_ty),
                mask=o_mask,
            )
        tl.store(idx_ptr + o_idx, max_idx, mask=o_mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "nc",
        "in_l",
        "out_l",
        "kernel_w",
        "stride_w",
        "padding_w",
        "dilation_w",
    ]
)
def _max_pool1d_backward_kernel(
    go_ptr,
    idx_ptr,
    gi_ptr,
    nc,
    in_l,
    out_l,
    kernel_w,
    stride_w,
    padding_w,
    dilation_w,
    BLOCK: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    """Race-free gather-accumulate backward kernel for 1-D max pooling."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    l_tiles = tl.cdiv(in_l.to(tl.int64), BLOCK)
    total_tiles = nc.to(tl.int64) * l_tiles
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    eff_span = (kernel_w - 1) * dilation_w

    for task in range(pid, total_tiles, nprog):
        row = task // l_tiles
        lt = task - row * l_tiles
        l0 = lt * BLOCK
        l_in = l0 + lanes
        valid = l_in < in_l
        out_base = row * out_l
        in_base = row * in_l

        num_lo = l0 + padding_w - eff_span
        lo_start = (tl.maximum(0, num_lo) + stride_w - 1) // stride_w
        num_hi = l0 + (BLOCK - 1) + padding_w
        lo_end = tl.minimum(out_l - 1, num_hi // stride_w)

        if IS_FP64:
            acc_bits = tl.zeros([BLOCK], dtype=tl.int64)
            for lo in range(lo_start, lo_end + 1):
                win_idx = tl.load(idx_ptr + out_base + lo)
                hit = valid & (l_in == win_idx)
                g_bits = tl.load(go_ptr + out_base + lo)
                add_bits = tl.where(hit, g_bits, 0)
                acc_bits = _f64_add_bits(acc_bits, add_bits)
            tl.store(gi_ptr + in_base + l_in, acc_bits, mask=valid)
        else:
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for lo in range(lo_start, lo_end + 1):
                win_idx = tl.load(idx_ptr + out_base + lo)
                hit = valid & (l_in == win_idx)
                g_val = tl.load(go_ptr + out_base + lo).to(tl.float32)
                acc += tl.where(hit, g_val, 0.0)
            tl.store(
                gi_ptr + in_base + l_in,
                acc.to(gi_ptr.dtype.element_ty),
                mask=valid,
            )


@libentry()
@triton.jit(do_not_specialize=["in_l", "out_l", "total_out"])
def _max_pool1d_gather_grad_kernel(
    ggi_ptr,
    idx_ptr,
    ggo_ptr,
    in_l,
    out_l,
    total_out,
    BLOCK: tl.constexpr,
):
    """Gather second-order gradients at saved argmax indices."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    n_blocks = tl.cdiv(total_out.to(tl.int64), BLOCK)
    offs = tl.arange(0, BLOCK).to(tl.int64)

    for b in range(pid, n_blocks, nprog):
        o_idx = b * BLOCK + offs
        o_mask = o_idx < total_out
        nc_idx = o_idx // out_l
        win_idx = tl.load(idx_ptr + o_idx, mask=o_mask, other=0)
        in_ok = o_mask & (win_idx >= 0) & (win_idx < in_l)
        safe_pos = tl.where(in_ok, win_idx, 0)
        val = tl.load(ggi_ptr + nc_idx * in_l + safe_pos, mask=in_ok, other=0)
        tl.store(ggo_ptr + o_idx, val, mask=o_mask)


class _MaxPool1dBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        grad_output,
        indices,
        in_n,
        in_c,
        in_l,
        out_l,
        kernel_w,
        stride_w,
        padding_w,
        dilation_w,
        unbatched,
    ):
        ctx.save_for_backward(indices)
        ctx.meta = (in_n, in_c, in_l, out_l, unbatched)
        go = grad_output.unsqueeze(0) if unbatched else grad_output
        if not go.is_contiguous():
            go = go.contiguous()
        grad_in = torch.empty((in_n, in_c, in_l), device=go.device, dtype=go.dtype)
        if grad_in.numel() > 0:
            nc = in_n * in_c
            dev_idx = go.device.index or 0
            nvec = _num_vectorcore(dev_idx)
            is_fp64 = go.dtype == torch.float64
            block = 256 if is_fp64 else 512
            l_tiles = (in_l + block - 1) // block
            grid = (min(nc * l_tiles, nvec),)
            dev_ctx = (
                nullcontext()
                if torch_device_fn.current_device() == dev_idx
                else torch_device_fn.device(go.device)
            )
            go_arg = go.view(torch.int64) if is_fp64 else go
            gi_arg = grad_in.view(torch.int64) if is_fp64 else grad_in
            with dev_ctx:
                _max_pool1d_backward_kernel[grid](
                    go_arg,
                    indices,
                    gi_arg,
                    nc,
                    in_l,
                    out_l,
                    kernel_w,
                    stride_w,
                    padding_w,
                    dilation_w,
                    BLOCK=block,
                    IS_FP64=is_fp64,
                )
        return grad_in.squeeze(0) if unbatched else grad_in

    @staticmethod
    def backward(ctx, grad_grad_input):
        (indices,) = ctx.saved_tensors
        in_n, in_c, in_l, out_l, unbatched = ctx.meta
        ggi = grad_grad_input.unsqueeze(0) if unbatched else grad_grad_input
        if not ggi.is_contiguous():
            ggi = ggi.contiguous()
        grad_grad_out = torch.empty(
            (in_n, in_c, out_l), device=ggi.device, dtype=ggi.dtype
        )
        total_out = grad_grad_out.numel()
        if total_out > 0:
            dev_idx = ggi.device.index or 0
            nvec = _num_vectorcore(dev_idx)
            is_fp64 = ggi.dtype == torch.float64
            block = 256 if is_fp64 else 512
            grid = (min((total_out + block - 1) // block, nvec),)
            dev_ctx = (
                nullcontext()
                if torch_device_fn.current_device() == dev_idx
                else torch_device_fn.device(ggi.device)
            )
            ggi_arg = ggi.view(torch.int64) if is_fp64 else ggi
            ggo_arg = grad_grad_out.view(torch.int64) if is_fp64 else grad_grad_out
            with dev_ctx:
                _max_pool1d_gather_grad_kernel[grid](
                    ggi_arg,
                    indices,
                    ggo_arg,
                    in_l,
                    out_l,
                    total_out,
                    BLOCK=block,
                )
        res = grad_grad_out.squeeze(0) if unbatched else grad_grad_out
        return (res,) + (None,) * 10


class _MaxPool1dFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, kernel_w, stride_w, padding_w, dilation_w, ceil_mode):
        unbatched = input.ndim == 2
        x = input.unsqueeze(0) if unbatched else input
        in_n, in_c, in_l = x.shape
        out_l = _max_pool1d_output_size(
            in_l, kernel_w, stride_w, padding_w, dilation_w, ceil_mode
        )
        if not x.is_contiguous():
            x = x.contiguous()
        output = torch.empty((in_n, in_c, out_l), device=x.device, dtype=x.dtype)
        indices = torch.empty((in_n, in_c, out_l), device=x.device, dtype=torch.int64)
        total_out = output.numel()
        if total_out > 0:
            dev_idx = x.device.index or 0
            nvec = _num_vectorcore(dev_idx)
            is_bf16 = x.dtype == torch.bfloat16
            is_fp64 = x.dtype == torch.float64
            block = 256 if is_fp64 else 512
            grid = (min((total_out + block - 1) // block, nvec),)
            dev_ctx = (
                nullcontext()
                if torch_device_fn.current_device() == dev_idx
                else torch_device_fn.device(x.device)
            )
            in_arg = x.view(torch.int64) if is_fp64 else x
            out_arg = output.view(torch.int64) if is_fp64 else output
            with dev_ctx:
                _max_pool1d_with_indices_kernel[grid](
                    in_arg,
                    out_arg,
                    indices,
                    in_l,
                    out_l,
                    total_out,
                    kernel_w,
                    stride_w,
                    padding_w,
                    dilation_w,
                    BLOCK=block,
                    IS_BF16=is_bf16,
                    IS_FP64=is_fp64,
                )
        ctx.save_for_backward(indices)
        ctx.meta = (
            in_n,
            in_c,
            in_l,
            out_l,
            kernel_w,
            stride_w,
            padding_w,
            dilation_w,
            unbatched,
        )
        return output.squeeze(0) if unbatched else output

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        (
            in_n,
            in_c,
            in_l,
            out_l,
            kernel_w,
            stride_w,
            padding_w,
            dilation_w,
            unbatched,
        ) = ctx.meta
        grad_in = _MaxPool1dBackwardFunction.apply(
            grad_output,
            indices,
            in_n,
            in_c,
            in_l,
            out_l,
            kernel_w,
            stride_w,
            padding_w,
            dilation_w,
            unbatched,
        )
        return grad_in, None, None, None, None, None


def max_pool1d(
    input: torch.Tensor,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    """Apply 1D max pooling on Ascend NPU using dynamic Triton/TLE kernels."""
    logger.debug("GEMS_ASCEND MAX_POOL1D")

    if input.ndim not in (2, 3):
        raise RuntimeError(
            f"max_pool1d: Expected 2D or 3D (batch mode) tensor for input, "
            f"but got {input.ndim}D"
        )

    kernel_w = _parse_1d_param(kernel_size, "kernel_size")
    stride_w = _parse_1d_param(stride, "stride", default=kernel_w)
    padding_w = _parse_1d_param(padding, "padding", default=0)
    dilation_w = _parse_1d_param(dilation, "dilation", default=1)

    if kernel_w <= 0:
        raise ValueError(
            f"kernel_size must be positive, but got kernel_size={kernel_w}"
        )
    if stride_w <= 0:
        raise ValueError(f"stride must be positive, but got stride={stride_w}")
    if dilation_w <= 0:
        raise ValueError(f"dilation must be positive, but got dilation={dilation_w}")
    if padding_w < 0:
        raise RuntimeError(
            f"max_pool1d() padding must be non-negative, but got padding={padding_w}"
        )
    if padding_w > kernel_w // 2:
        raise RuntimeError(
            "max_pool1d() padding should be at most half of kernel size, "
            f"but got padding={padding_w} and kernel_size={kernel_w}"
        )

    unbatched = input.ndim == 2
    x = input.unsqueeze(0) if unbatched else input
    in_n, in_c, in_l = x.shape

    if in_c == 0 or in_l == 0:
        raise RuntimeError(
            "max_pool1d: Expected 2D or 3D (batch mode) tensor with optional 0 dim "
            f"batch size for input, but got:{list(input.shape)}"
        )

    out_l = _max_pool1d_output_size(
        in_l, kernel_w, stride_w, padding_w, dilation_w, ceil_mode
    )
    if out_l <= 0:
        raise RuntimeError(f"max_pool1d() Invalid computed output size: {out_l}")

    if torch.is_grad_enabled() and input.requires_grad:
        return _MaxPool1dFunction.apply(
            input, kernel_w, stride_w, padding_w, dilation_w, ceil_mode
        )

    if not x.is_contiguous():
        x = x.contiguous()
    output = torch.empty((in_n, in_c, out_l), device=x.device, dtype=x.dtype)

    if output.numel() == 0:
        return output.squeeze(0) if unbatched else output

    nc = in_n * in_c
    total_in = nc * in_l
    total_out = nc * out_l
    dev_idx = x.device.index or 0
    nvec = _num_vectorcore(dev_idx)
    is_bf16 = x.dtype == torch.bfloat16
    is_fp64 = x.dtype == torch.float64

    split_tag = (
        _SPLIT_PATTERNS.get((kernel_w, stride_w, padding_w))
        if (not is_fp64 and dilation_w == 1)
        else None
    )
    use_split = False
    if split_tag is not None:
        k_mode, stride_c = split_tag
        max_split_out = _SPLIT_MAX_OUT_S4 if stride_c == 4 else _SPLIT_MAX_OUT
        if in_l == stride_c * out_l and out_l <= max_split_out:
            use_split = True

    use_ceil_2d = False
    use_long_s2 = False
    long_s2_ceil_extra = False
    if (
        not use_split
        and not is_fp64
        and dilation_w == 1
        and stride_w == 2
        and (in_l % 2 == 0)
    ):
        half_l = in_l // 2
        if out_l == half_l and (
            (kernel_w == 2 and padding_w == 0) or (kernel_w == 3 and padding_w == 1)
        ):
            use_long_s2 = True
        elif kernel_w == 3 and padding_w == 1 and out_l == half_l + 1 and in_l >= 512:
            if half_l <= 2048 and (half_l & (half_l - 1)) == 0:
                use_ceil_2d = True
            else:
                use_long_s2 = True
                long_s2_ceil_extra = True

    dev_ctx = (
        nullcontext()
        if torch_device_fn.current_device() == dev_idx
        else torch_device_fn.device(x.device)
    )
    with dev_ctx:
        if use_split:
            out_cap, rows_per_tile = _select_split_tiling(
                nc, out_l, nvec, max_split_out
            )
            in_cap = stride_c * out_cap
            n_tiles = (nc + rows_per_tile - 1) // rows_per_tile
            if total_in >= in_cap:
                max_full_row0 = (total_in - in_cap) // in_l
                full_tiles = min(
                    nc // rows_per_tile, max_full_row0 // rows_per_tile + 1
                )
            else:
                full_tiles = 0
            grid = (min(n_tiles, nvec),)
            full_out = (rows_per_tile * out_l) == out_cap
            out_l_pow2 = (out_l & (out_l - 1)) == 0

            _max_pool1d_split_kernel[grid](
                x,
                output,
                nc,
                in_l,
                out_l,
                float(1.0 / out_l),
                rows_per_tile,
                n_tiles,
                full_tiles,
                OUT_CAP=out_cap,
                STRIDE_C=stride_c,
                K_MODE=k_mode,
                IS_BF16=is_bf16,
                FULL_OUT=full_out,
                OUT_L_POW2=out_l_pow2,
            )
        elif use_ceil_2d:
            half_l = in_l // 2
            max_r = _SPLIT_MAX_OUT // half_l
            r_tile = 1
            while (r_tile << 1) <= max_r and (r_tile << 1) * nvec <= nc:
                r_tile <<= 1
            n_tiles = (nc + r_tile - 1) // r_tile
            full_tiles = nc // r_tile
            total_tasks = max(n_tiles, (nc + 255) // 256)
            grid = (min(total_tasks, nvec),)

            _max_pool1d_ceil_s2_2d_kernel[grid](
                x,
                output,
                nc,
                in_l,
                out_l,
                half_l,
                n_tiles,
                full_tiles,
                R_TILE=r_tile,
                HALF_CAP=half_l,
                IS_BF16=is_bf16,
            )
        elif use_long_s2:
            half_l = in_l // 2
            out_tile = min(_LONG_S2_OUT_TILE, max(64, _next_pow2(half_l)))
            full_ol = half_l // out_tile
            has_tail = 1 if (half_l % out_tile) != 0 else 0
            total_full_tiles = nc * full_ol
            total_tiles = total_full_tiles + (nc if has_tail else 0)
            if long_s2_ceil_extra:
                total_tiles = max(total_tiles, (nc + 255) // 256)
            grid = (min(total_tiles, nvec),)

            _max_pool1d_long_seq_s2_kernel[grid](
                x,
                output,
                nc,
                in_l,
                out_l,
                half_l,
                full_ol,
                total_full_tiles,
                has_tail,
                OUT_TILE=out_tile,
                K_MODE=kernel_w,
                IS_BF16=is_bf16,
                CEIL_EXTRA=long_s2_ceil_extra,
            )
        elif not is_fp64 and in_l <= _MAX_UB_IN and out_l <= _MAX_UB_OUT:
            max_rows = min(max(1, _MAX_UB_IN // in_l), max(1, _MAX_UB_OUT // out_l))
            n_waves = max(1, (nc + nvec * max_rows - 1) // (nvec * max_rows))
            rows_per_tile = max(1, (nc + nvec * n_waves - 1) // (nvec * n_waves))
            in_cap = min(_MAX_UB_IN, max(64, _next_pow2(rows_per_tile * in_l)))
            out_cap = min(_MAX_UB_OUT, max(64, _next_pow2(rows_per_tile * out_l)))
            rows_per_tile = min(rows_per_tile, in_cap // in_l, out_cap // out_l)

            n_tiles = (nc + rows_per_tile - 1) // rows_per_tile
            if total_in >= in_cap:
                max_full_row0 = (total_in - in_cap) // in_l
                full_tiles = min(
                    nc // rows_per_tile, max_full_row0 // rows_per_tile + 1
                )
            else:
                full_tiles = 0
            grid = (min(n_tiles, nvec),)
            k_static = kernel_w if kernel_w in (2, 3) else 0
            full_out = (rows_per_tile * out_l) == out_cap

            _max_pool1d_row_pack_kernel[grid](
                x,
                output,
                nc,
                in_l,
                out_l,
                float(1.0 / out_l),
                rows_per_tile,
                n_tiles,
                full_tiles,
                kernel_w,
                stride_w,
                padding_w,
                dilation_w,
                IN_CAP=in_cap,
                OUT_CAP=out_cap,
                K_STATIC=k_static,
                IS_BF16=is_bf16,
                FULL_OUT=full_out,
            )
        else:
            # Try long-sequence UB-staged tiling when a tile's input span fits in UB.
            eff_k = (kernel_w - 1) * dilation_w + 1
            chosen_out_tile = 0
            chosen_in_cap = 0
            if not is_fp64:
                for cand_out in (512, 256, 128, 64):
                    span = (cand_out - 1) * stride_w + eff_k
                    if span <= _MAX_UB_IN:
                        chosen_out_tile = cand_out
                        chosen_in_cap = max(64, _next_pow2(span))
                        break

            if chosen_out_tile > 0:
                ol_tiles = (out_l + chosen_out_tile - 1) // chosen_out_tile
                full_ol_start = (padding_w + stride_w * chosen_out_tile - 1) // (
                    stride_w * chosen_out_tile
                )
                max_ol0_by_in = (in_l + padding_w - chosen_in_cap) // stride_w
                max_ol0_by_out = out_l - chosen_out_tile
                max_ol0 = min(max_ol0_by_in, max_ol0_by_out)
                if max_ol0 >= 0:
                    full_ol_end = min(ol_tiles, max_ol0 // chosen_out_tile + 1)
                else:
                    full_ol_end = 0
                full_ol_start = min(full_ol_start, ol_tiles)
                full_ol_count = max(0, full_ol_end - full_ol_start)
                total_full_tiles = nc * full_ol_count
                total_edge_tiles = nc * (ol_tiles - full_ol_count)
                grid = (min(nc * ol_tiles, nvec),)

                _max_pool1d_long_seq_kernel[grid](
                    x,
                    output,
                    nc,
                    in_l,
                    out_l,
                    kernel_w,
                    stride_w,
                    padding_w,
                    dilation_w,
                    ol_tiles,
                    full_ol_start,
                    full_ol_count,
                    total_full_tiles,
                    total_edge_tiles,
                    IN_CAP=chosen_in_cap,
                    OUT_TILE=chosen_out_tile,
                    IS_BF16=is_bf16,
                )
            else:
                block = 256 if is_fp64 else 512
                n_blocks = (total_out + block - 1) // block
                grid = (min(n_blocks, nvec),)
                in_arg = x.view(torch.int64) if is_fp64 else x
                out_arg = output.view(torch.int64) if is_fp64 else output
                _max_pool1d_general_kernel[grid](
                    in_arg,
                    out_arg,
                    in_l,
                    out_l,
                    total_out,
                    kernel_w,
                    stride_w,
                    padding_w,
                    dilation_w,
                    BLOCK=block,
                    IS_BF16=is_bf16,
                    IS_FP64=is_fp64,
                )

    if unbatched:
        output = output.squeeze(0)
    return output
