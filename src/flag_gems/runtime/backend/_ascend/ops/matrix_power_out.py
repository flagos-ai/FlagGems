# Copyright 2026, The FlagOS Contributors.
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

"""Ascend kernels and launch plans for aten::matrix_power.out.

Positive powers use an ordered sequence of square matrix products. Negative
powers first compute a checked FP32 inverse. On 910B the optional C++ launcher
can enqueue an entire product sequence on the caller's current NPU stream.
"""

import logging
import math
from functools import lru_cache

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
from torch.linalg import LinAlgError

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..native_runtime import get_raw_stream_no_wait
from .copy import copy_ as _ascend_copy
from .linalg_lu_factor_ex import linalg_lu_factor_ex as _ascend_lu_factor_ex
from .max import max as _ascend_max

logger = logging.getLogger(__name__)

# A missing toolchain or an incompatible launcher ABI leaves JIT dispatch
# available. Do not catch failures from executing a compiled plan.
_LAUNCHER_ERRORS = (ImportError, AttributeError, OSError, RuntimeError, TypeError)


@lru_cache(maxsize=32)
def _get_device_cores(device_index):
    """Choose the grid for the device that owns the input."""
    from triton.runtime import driver

    props = driver.active.utils.get_device_properties(device_index)
    cube = int(props.get("num_aicore") or props.get("ai_core_num") or 1)
    vector = int(props.get("num_vectorcore") or cube)
    return cube, vector


@lru_cache(maxsize=32)
def _prefer_cube_init(device):
    # With CANN 9.2.1 a dynamic zero accumulator can add an AIV task to
    # every Cube product. Keep the older uniform loop on earlier toolkits.
    from packaging.version import InvalidVersion, Version

    from flag_gems.utils.cann_version import get_cann_version

    if not torch_device_fn.get_device_name(device).startswith("Ascend910B"):
        return False
    version = get_cann_version(module="CANN")
    try:
        return version is not None and Version(version) >= Version("9.2.1")
    except (InvalidVersion, TypeError):
        return False


def _select_cube_config(B: int, M: int, es: int, num_aic: int, cube_init=False):
    """Select Cube tile sizes (BM, BN, BK, GROUP_M, PEEL_K0).

    Balance L1/L0C capacity, Cube occupancy and the cost of initializing
    a reduction. Keep matrix extents dynamic.
    """
    if M <= 16:
        return 16, 16, 16, 1, True
    if M <= 32:
        return 32, 32, 32, 1, True
    if M <= 64:
        return 64, 64, 64, 1, True

    # For short reductions just past a tile boundary, spread the output
    # over more cores within one wave. Balance K across two aligned FP32
    # panels or a single half-precision panel of the same byte width.
    if cube_init and B == 1:
        if es == 4 and 128 < M <= 4 * 48 and triton.cdiv(M, 48) ** 2 <= num_aic:
            return 48, 48, 16 * triton.cdiv(M, 32), 1, True
        if 256 < M <= 3 * 96 and triton.cdiv(M, 96) * triton.cdiv(M, 64) <= num_aic:
            return 96, 64, 144 if es == 4 else 288, 1, True

    # Keep N and K aligned and distribute the rows over complete Cube
    # waves. For example, 8 columns on 24 cores allow 3 rows per wave.
    # Six 176-row tiles cover 1024 rows in two waves instead of three.
    if B == 1 and es == 4 and M % 128 == 0:
        cols = M // 128
        if num_aic % cols == 0:
            rows_per_wave = num_aic // cols
            rows = cols - cols % rows_per_wave
            if 0 < rows < cols:
                bm = 16 * triton.cdiv(M, 16 * rows)
                # Only mask the final row tile. Leave room in L0C and
                # reject padding that costs as much as the original wave.
                if (
                    bm <= 192
                    and triton.cdiv(M, bm) == rows
                    and rows * bm < (rows + rows_per_wave) * 128
                ):
                    if cube_init:
                        return bm, 128, 64, 1, True
                    return bm, 128, 128, 1, False

    # Dense full waves usually benefit from a uniform K loop.
    # A shorter K tile keeps FP32 pipelines busy on medium grids. Wider
    # half-precision tiles amortize loads and favor row-major traversal.
    if M % 256 == 0 and M * M >= num_aic * 128 * 256:
        if es >= 4:
            bk = 64 if (M // 128) ** 2 <= 256 else 128
            # When a double-width output tile fills complete waves, reuse
            # each A panel across both columns and start the accumulation
            # on Cube instead of materializing a zero accumulator on AIV.
            if cube_init and B == 1 and bk == 64:
                wide_tiles = (M // 128) * (M // 256)
                if wide_tiles % num_aic == 0:
                    return 128, 256, bk, 1, True
            return 128, 128, bk, 8, False
        if cube_init and M // 128 <= 16:
            return 128, 256, 128, 1, True
        return 128, 256, 256, 1, False

    if es >= 4:
        # A nearly empty second wave does not cost a full wave when
        # its last tile is masked. Avoid splitting the full tiles in half.
        square_tiles = triton.cdiv(M, 128) ** 2
        if M % 128 and num_aic < square_tiles < 2 * num_aic:
            if cube_init and B == 1:
                # Round a single wave of row and column tiles to Cube
                # alignment instead of launching a nearly empty second wave.
                rows = math.isqrt(num_aic)
                cols = num_aic // rows
                bm = 16 * triton.cdiv(M, cols * 16)
                bn = 16 * triton.cdiv(M, rows * 16)
                if bm <= 128 and bn <= 144:
                    return bm, bn, 128, 1, True
            return 128, 128, 128, 1, False

        candidates = (
            ((128, 256), (128, 128), (64, 128)) if M >= 128 else ((64, 128), (64, 64))
        )
        bm, bn = 128, 128
        best_cost = None
        for cm, cn in candidates:
            # Wide FP32 tiles are only used for unmasked K reductions.
            if cn > 128 and M % 128:
                continue
            if (cm > M and cm > 64) or (cn > M and cn > 64):
                continue
            tiles = B * triton.cdiv(M, cm) * triton.cdiv(M, cn)
            waves = triton.cdiv(tiles, num_aic)
            util = tiles / (waves * num_aic)
            cost = (1.0 / util) * (1.0 + 4.0 * (1.0 / cm + 1.0 / cn))
            if best_cost is None or cost < best_cost:
                best_cost = cost
                bm, bn = cm, cn
        bk = 128 if M >= 128 else 64
        num_k = triton.cdiv(M, bk)
        peel_k0 = num_k <= 16
    else:
        single_wave_64x128 = B * triton.cdiv(M, 64) * triton.cdiv(M, 128) <= num_aic
        if single_wave_64x128 and M <= 512:
            bm, bn, bk = 64, 128, 128
            peel_k0 = True
        elif M <= 1024:
            bm, bn = 128, 128
            bk = 256 if M >= 512 else 128
            peel_k0 = True
        else:
            bm, bn, bk = 128, 256, 256
            peel_k0 = False

    tiles_per_b = triton.cdiv(M, bm) * triton.cdiv(M, bn)
    group_m = 1 if tiles_per_b <= 64 else 8
    return bm, bn, bk, group_m, peel_k0


@triton.jit(
    do_not_specialize=[
        "B",
        "M",
        "stride_ab",
        "stride_am",
        "stride_bb",
        "stride_bk",
        "stride_ob",
        "stride_om",
    ]
)
def _bmm_small_fp32_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    B,
    M,
    stride_ab,
    stride_am,
    stride_bb,
    stride_bk,
    stride_ob,
    stride_om,
    BLOCK: tl.constexpr,
):
    # A whole RHS fits in UB. Keeping these short reductions on Vector
    # avoids depending on the incoming Cube HF32 mode on 910B.
    lanes = tl.arange(0, BLOCK)
    valid = lanes < M
    for index in range(tl.program_id(0), B * M, tl.num_programs(0)):
        batch = index // M
        row = index % M
        a = a_ptr + batch.to(tl.int64) * stride_ab + row * stride_am
        b = b_ptr + batch.to(tl.int64) * stride_bb
        out = o_ptr + batch.to(tl.int64) * stride_ob + row * stride_om
        lhs = tl.load(a + lanes, mask=valid, other=0.0)
        rhs = tl.load(
            b + lanes[:, None] * stride_bk + lanes[None, :],
            mask=valid[:, None] & valid[None, :],
            other=0.0,
        )
        product = tl.sum(lhs[:, None] * rhs, axis=0)
        tl.store(out + lanes, product, mask=valid)


@triton.jit(
    do_not_specialize=[
        "B",
        "M",
        "stride_ab",
        "stride_am",
        "stride_bb",
        "stride_bk",
        "stride_ob",
        "stride_om",
    ]
)
def _bmm_square_cube_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    B,
    M,
    stride_ab,
    stride_am,
    stride_bb,
    stride_bk,
    stride_ob,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    PEEL_K0: tl.constexpr,
    IS_BATCHED: tl.constexpr,
    K_PANEL: tl.constexpr,
):
    """Persistent dynamic square BMM kernel over contiguous last-dim matrices."""
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(M, BLOCK_N)
    tiles_per_b = grid_m * grid_n
    total_tiles = B * tiles_per_b if IS_BATCHED else tiles_per_b
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)

    rm = tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    num_k = tl.cdiv(M, BLOCK_K)

    for flat in range(pid0, total_tiles, nprog):
        if IS_BATCHED:
            pid_b = flat // tiles_per_b
            tile_id = flat % tiles_per_b
            ab = a_ptr + tl.cast(pid_b, tl.int64) * stride_ab
            bb = b_ptr + tl.cast(pid_b, tl.int64) * stride_bb
            ob = o_ptr + tl.cast(pid_b, tl.int64) * stride_ob
        else:
            tile_id = flat
            ab = a_ptr
            bb = b_ptr
            ob = o_ptr

        if GROUP_M > 1:
            width = GROUP_M * grid_n
            group_id = tile_id // width
            group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
            pid_m = group_id * GROUP_M + (tile_id % group_size)
            pid_n = (tile_id % width) // group_size
        else:
            pid_m = tile_id // grid_n
            pid_n = tile_id % grid_n

        row_start = pid_m * BLOCK_M
        col_start = pid_n * BLOCK_N
        ram = row_start + rm
        rbn = col_start + rn

        a_ptrs = (
            ab
            + tl.cast(row_start, tl.int64) * stride_am
            + rm[:, None] * stride_am
            + rk[None, :]
        )
        b_ptrs = (
            bb + tl.cast(col_start, tl.int64) + rk[:, None] * stride_bk + rn[None, :]
        )

        if not EVEN_M_N:
            mask_m = ram < M
            mask_n = rbn < M

        if K_PANEL:
            # The native Cube schedule stripes the output along columns for
            # FP32 and rows for 16-bit types. Adjacent stripes start on
            # opposite sides of the same boundary and walk the panels in
            # opposite directions. Preserve the order *within* a panel.
            major = col_start if K_PANEL == 128 else row_start
            width = M // 8
            boundary = major & -(2 * width)
            flip = tl.where((major & width) != 0, M - K_PANEL, 0)
            offset = (boundary + flip) & (M - 1)
            a_base = a_ptrs
            b_base = b_ptrs
            a_ptrs += offset
            b_ptrs += offset * stride_bk

        if PEEL_K0:
            # Peeling kb == 0 avoids emitting tl.zeros on AIV, keeping the
            # kernel pure AI_CORE (bs_task_type == 20) for short/medium K.
            if EVEN_M_N and EVEN_K:
                a0 = tl.load(a_ptrs)
                b0 = tl.load(b_ptrs)
            elif EVEN_M_N:
                mask_k0 = rk < M
                a0 = tl.load(a_ptrs, mask=mask_k0[None, :], other=0.0)
                b0 = tl.load(b_ptrs, mask=mask_k0[:, None], other=0.0)
            elif EVEN_K:
                a0 = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                b0 = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
            else:
                mask_k0 = rk < M
                a0 = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k0[None, :], other=0.0)
                b0 = tl.load(b_ptrs, mask=mask_k0[:, None] & mask_n[None, :], other=0.0)
            acc = tl.dot(a0, b0, allow_tf32=False)
            for kb in range(1, num_k):
                if K_PANEL:
                    offset = (boundary + ((kb * BLOCK_K) ^ flip)) & (M - 1)
                    a_ptrs = a_base + offset
                    b_ptrs = b_base + offset * stride_bk
                else:
                    a_ptrs += BLOCK_K
                    b_ptrs += BLOCK_K * stride_bk
                if EVEN_M_N and EVEN_K:
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                elif EVEN_M_N:
                    mask_k = rk < (M - kb * BLOCK_K)
                    a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0)
                    b = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
                elif EVEN_K:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                    b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
                else:
                    mask_k = rk < (M - kb * BLOCK_K)
                    a = tl.load(
                        a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0
                    )
                    b = tl.load(
                        b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0
                    )
                acc = tl.dot(a, b, acc, allow_tf32=False)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for kb in range(0, num_k):
                if EVEN_M_N and EVEN_K:
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                elif EVEN_M_N:
                    mask_k = rk < (M - kb * BLOCK_K)
                    a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0)
                    b = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
                elif EVEN_K:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                    b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
                else:
                    mask_k = rk < (M - kb * BLOCK_K)
                    a = tl.load(
                        a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0
                    )
                    b = tl.load(
                        b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0
                    )
                acc = tl.dot(a, b, acc, allow_tf32=False)
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K * stride_bk

        o_ptrs = (
            ob
            + tl.cast(row_start, tl.int64) * stride_om
            + tl.cast(col_start, tl.int64)
            + rm[:, None] * stride_om
            + rn[None, :]
        )
        if EVEN_M_N:
            tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty))
        else:
            tl.store(
                o_ptrs,
                acc.to(o_ptr.dtype.element_ty),
                mask=mask_m[:, None] & mask_n[None, :],
            )


@triton.jit(
    do_not_specialize=[
        "M",
        "mat_elems",
        "total_elems",
        "nfull",
        "base_tiles",
        "extra_tiles",
    ]
)
def _eye_or_copy_tle_kernel(
    src_ptr,
    out_ptr,
    M,
    mat_elems,
    total_elems,
    nfull,
    base_tiles,
    extra_tiles,
    TILE: tl.constexpr,
    MODE_EYE: tl.constexpr,
):
    """TLE UB-pipelined vector kernel for batched eye fill (n=0) or copy (n=1)."""
    pid = tl.program_id(0)
    lane = tl.arange(0, TILE)
    my_tiles = base_tiles + tl.where(pid < extra_tiles, 1, 0)
    start_tile = pid * base_tiles + tl.minimum(pid, extra_tiles)

    if MODE_EYE:
        ub = tle.dsa.alloc(
            [TILE],
            dtype=out_ptr.dtype.element_ty,
            mem_addr_space=tle.dsa.ascend.UB,
        )
        zero_vec = tl.zeros((TILE,), dtype=out_ptr.dtype.element_ty)
        zero_ub = tle.dsa.to_buffer(zero_vec, bind_buffer=ub)
        for i in tle.dsa.pipeline(0, my_tiles, 1, num_stages=2):
            offs = tl.cast(start_tile + i, tl.int64) * TILE + lane
            tle.dsa.copy(zero_ub, out_ptr + offs, [TILE])

        # Write 1.0 to diagonal positions strictly inside this program's range
        # using scalar bounds per batch (zero vector div/mod overhead).
        p_start = tl.cast(start_tile, tl.int64) * TILE
        p_end = tl.cast(start_tile + my_tiles, tl.int64) * TILE
        m64 = tl.cast(M, tl.int64)
        me64 = tl.cast(mat_elems, tl.int64)
        diag_step = m64 + 1
        one_val = tl.full((), 1.0, dtype=out_ptr.dtype.element_ty)
        if p_end > p_start:
            b0 = p_start // me64
            b1 = (p_end - 1) // me64
            for b in range(b0, b1 + 1):
                b_base = b * me64
                loc_lo = tl.maximum(p_start - b_base, 0)
                loc_hi = tl.minimum(p_end - b_base, me64)
                r0 = (loc_lo + m64) // diag_step
                r1 = tl.minimum((loc_hi + m64) // diag_step, m64)
                for r in range(r0, r1):
                    tl.store(out_ptr + b_base + r * diag_step, one_val)
    else:
        for i in tle.dsa.pipeline(0, my_tiles, 1, num_stages=2):
            offs = tl.cast(start_tile + i, tl.int64) * TILE + lane
            val = tl.load(src_ptr + offs)
            tl.store(out_ptr + offs, val)

    rem = total_elems - tl.cast(nfull, tl.int64) * TILE
    if (pid == 0) and (rem > 0):
        tail_lo = tl.cast(nfull, tl.int64) * TILE
        offs = tail_lo + lane
        mask = offs < total_elems
        if MODE_EYE:
            tl.store(
                out_ptr + offs,
                tl.zeros((TILE,), dtype=out_ptr.dtype.element_ty),
                mask=mask,
            )
            m64 = tl.cast(M, tl.int64)
            me64 = tl.cast(mat_elems, tl.int64)
            diag_step = m64 + 1
            one_val = tl.full((), 1.0, dtype=out_ptr.dtype.element_ty)
            b0 = tail_lo // me64
            b1 = (total_elems - 1) // me64
            for b in range(b0, b1 + 1):
                b_base = b * me64
                loc_lo = tl.maximum(tail_lo - b_base, 0)
                loc_hi = tl.minimum(total_elems - b_base, me64)
                r0 = (loc_lo + m64) // diag_step
                r1 = tl.minimum((loc_hi + m64) // diag_step, m64)
                for r in range(r0, r1):
                    tl.store(out_ptr + b_base + r * diag_step, one_val)
        else:
            val = tl.load(src_ptr + offs, mask=mask, other=0.0)
            tl.store(out_ptr + offs, val, mask=mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "B",
        "M",
        "stride_lb",
        "stride_lm",
        "stride_pb",
        "stride_ob",
        "stride_om",
    ]
)
def _lu_inv_tle_kernel(
    lu_ptr,
    piv_ptr,
    out_ptr,
    B,
    M,
    stride_lb,
    stride_lm,
    stride_pb,
    stride_ob,
    stride_om,
    BLOCK_C: tl.constexpr,
    EVEN_C: tl.constexpr,
):
    """Solve P L U X = I for X = A^-1 via TLE UB-buffered column-blocked substitution."""
    grid_c = tl.cdiv(M, BLOCK_C)
    total = B * grid_c
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    rc = tl.arange(0, BLOCK_C)

    if EVEN_C:
        acc_ub = tle.dsa.alloc(
            [BLOCK_C],
            dtype=tl.float32,
            mem_addr_space=tle.dsa.ascend.UB,
        )
        tmp_ub = tle.dsa.alloc(
            [BLOCK_C],
            dtype=tl.float32,
            mem_addr_space=tle.dsa.ascend.UB,
        )

    for flat in range(pid0, total, nprog):
        pid_b = flat // grid_c
        pid_c = flat % grid_c
        col_start = pid_c * BLOCK_C
        cols = col_start + rc
        if not EVEN_C:
            cmask = cols < M

        lp = lu_ptr + tl.cast(pid_b, tl.int64) * stride_lb
        pp = piv_ptr + tl.cast(pid_b, tl.int64) * stride_pb
        op = out_ptr + tl.cast(pid_b, tl.int64) * stride_ob

        # Track the single 1-entry position in P^T * e_c for BLOCK_C columns in parallel.
        pos = cols.to(tl.int32)
        for k in range(0, M):
            p = tl.load(pp + k).to(tl.int32) - 1
            # Reflect either endpoint across the pair. Nested selects lose
            # consecutive row swaps on Ascend when a pivot is reused.
            pos = tl.where((pos == k) | (pos == p), k + p - pos, pos)

        # Forward substitution: L Y = P^T I (unit diagonal L), stored into out_ptr.
        for i in range(0, M):
            acc = tl.where(pos == i, 1.0, 0.0).to(tl.float32)
            for j in range(0, i):
                l_ij = tl.load(lp + i * stride_lm + j).to(tl.float32)
                if EVEN_C:
                    tle.dsa.copy(op + j * stride_om + cols, tmp_ub, [BLOCK_C])
                    y_j = tle.dsa.to_tensor(tmp_ub, writable=False)
                else:
                    y_j = tl.load(op + j * stride_om + cols, mask=cmask, other=0.0).to(
                        tl.float32
                    )
                acc = acc - l_ij * y_j
            if EVEN_C:
                buf = tle.dsa.to_buffer(acc, bind_buffer=acc_ub)
                tle.dsa.copy(buf, op + i * stride_om + cols, [BLOCK_C])
            else:
                tl.store(op + i * stride_om + cols, acc, mask=cmask)

        # Backward substitution: U X = Y, overwriting out_ptr in reverse order.
        for rev in range(0, M):
            i = M - 1 - rev
            if EVEN_C:
                # The loop-carried accumulator must share the memory space
                # of its arithmetic updates. Bind the UB only on writeback.
                acc = tl.load(op + i * stride_om + cols).to(tl.float32)
            else:
                acc = tl.load(op + i * stride_om + cols, mask=cmask, other=0.0).to(
                    tl.float32
                )
            for j in range(i + 1, M):
                u_ij = tl.load(lp + i * stride_lm + j).to(tl.float32)
                if EVEN_C:
                    tle.dsa.copy(op + j * stride_om + cols, tmp_ub, [BLOCK_C])
                    x_j = tle.dsa.to_tensor(tmp_ub, writable=False)
                else:
                    x_j = tl.load(op + j * stride_om + cols, mask=cmask, other=0.0).to(
                        tl.float32
                    )
                acc = acc - u_ij * x_j
            u_ii = tl.load(lp + i * stride_lm + i).to(tl.float32)
            x_i = acc / u_ii
            if EVEN_C:
                buf = tle.dsa.to_buffer(x_i, bind_buffer=acc_ub)
                tle.dsa.copy(buf, op + i * stride_om + cols, [BLOCK_C])
            else:
                tl.store(op + i * stride_om + cols, x_i, mask=cmask)


@triton.jit(do_not_specialize=["M"])
def _small_inv_kernel(src, dst, info, order, M, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    r = tl.arange(0, BLOCK)
    valid = (r[:, None] < M) & (r[None, :] < M)
    offset = b * M * M
    a = tl.load(src + offset + r[:, None] * M + r[None, :], mask=valid, other=0.0)
    row_map = tl.full((BLOCK,), -1, tl.int32)
    col_map = tl.full((BLOCK,), -1, tl.int32)
    failed = tl.full((), 0, tl.int32)
    for k in range(0, M):
        # Pivot on an unused equation. Exchange x[k] with the right-hand
        # side of equation p, so one tile holds the entire tableau.
        col = tl.sum(tl.where(r[None, :] == k, a, 0.0), 1)
        mag = tl.where((row_map == -1) & (r < M), tl.abs(col), -1.0)
        largest = tl.max(mag, 0)
        p = tl.min(tl.where(mag == largest, r, BLOCK), 0)
        pivot = tl.sum(tl.where(r == p, col, 0.0), 0)
        bad = (pivot == 0.0) | (pivot != pivot)
        failed = tl.maximum(failed, bad.to(tl.int32))
        pivot = tl.where(bad, 1.0, pivot)
        row = tl.sum(tl.where(r[:, None] == p, a, 0.0), 0)
        row = tl.where(r == k, -1.0, row)
        multipliers = tl.where(r == p, 1.0, col) / pivot
        keep = (r[:, None] != p) & (r[None, :] != k)
        a = tl.where(keep, a, 0.0) - multipliers[:, None] * row[None, :]
        row_map = tl.where(r == p, k, row_map)
        col_map = tl.where(r == k, p, col_map)
    tl.store(info + b, failed)
    tl.store(dst + offset + r[:, None] * M + r[None, :], a, mask=valid)
    tl.store(order + b * 2 * BLOCK + r, row_map)
    tl.store(order + b * 2 * BLOCK + BLOCK + r, col_map)


@triton.jit(do_not_specialize=["M"])
def _permute_inv_kernel(work, order, dst, M, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // M
    row = pid % M
    cols = tl.arange(0, BLOCK)
    srcrow = tl.load(order + b * 2 * BLOCK + BLOCK + row)
    srccols = tl.load(order + b * 2 * BLOCK + cols)
    base = b * M * M
    val = tl.load(work + base + srcrow * M + srccols, mask=cols < M, other=0.0)
    tl.store(dst + base + row * M + cols, val, mask=cols < M)


@triton.jit(do_not_specialize=["M"])
def _inverse_residual_kernel(a, b, out, M, BLOCK: tl.constexpr, CORRECT: tl.constexpr):
    # One FP32 iterative refinement step: R = I - A X, X' = X + X R.
    pid = tl.program_id(0)
    batch = pid // M
    row = pid % M
    k = tl.arange(0, BLOCK)
    base = batch * M * M
    idx = base + row * M + k
    lhs = tl.load(a + idx, mask=k < M, other=0.0)
    rhs = tl.load(
        b + base + k[:, None] * M + k[None, :],
        mask=(k[:, None] < M) & (k[None, :] < M),
        other=0.0,
    )
    product = tl.sum(lhs[:, None] * rhs, axis=0)
    if CORRECT:
        result = lhs + product
    else:
        result = (k == row).to(tl.float32) - product
    tl.store(out + idx, result, mask=k < M)


@triton.jit(do_not_specialize=["M"])
def _inverse_row_kernel(a, b, out, info, M, BLOCK: tl.constexpr, STEP: tl.constexpr):
    pid = tl.program_id(0)
    base = pid // M * M * M
    row = pid % M
    k = tl.arange(0, BLOCK)
    idx = base + row * M + k
    lhs = tl.load(a + idx, mask=k < M, other=0.0)
    matrix = a if STEP == "seed" else b
    rhs = tl.load(
        matrix + base + k[:, None] * M + k[None, :],
        mask=(k[:, None] < M) & (k[None, :] < M),
        other=0.0,
    )
    eye = (k == row).to(tl.float32)
    if STEP == "seed":
        # X = 2I - A, R = I - AX = (I - A)^2.
        diff = eye - lhs
        tl.store(b + idx, eye + diff, mask=k < M)
        result = diff - tl.sum(diff[:, None] * rhs, axis=0)
    elif STEP == "update":
        result = lhs + tl.sum(lhs[:, None] * rhs, axis=0)
    else:
        result = eye - tl.sum(lhs[:, None] * rhs, axis=0)
        if STEP == "check":
            inv = tl.load(b + idx, mask=k < M, other=0.0)
            # Bound all three infinity norms, including the factors of the
            # residual product. Large cancelling products must use pivoting.
            ok = (
                (tl.sum(tl.abs(result), 0) < 1e-4)
                & (tl.sum(tl.abs(lhs), 0) < 4.0)
                & (tl.sum(tl.abs(inv), 0) < 4.0)
            )
            tl.store(info + pid, tl.where(ok, 0, 1))
    tl.store(out + idx, result, mask=k < M)


@lru_cache(maxsize=128)
def _dense_launcher(device, dtype, batch, m, mode, aligned):
    """Cache only executable code and scalar arguments, never tensors or streams.

    All operands have dense row-major storage. A contiguous offset view may
    have weaker alignment than the mock pointers used by Triton warmup.
    Let the JIT specialize those launches on the actual pointers.
    """
    cube, vector = _get_device_cores(device)
    es = 4 if dtype == torch.float32 else 2
    size = m * m
    if mode < 2:
        kernel = _eye_or_copy_tle_kernel
        tile = 8192 if es == 4 else 16384
        total = batch * size
        full = total // tile
        blocks = max(1, min(vector, full))
        args = (m, size, total, full, full // blocks, full % blocks, tile, mode == 0)
        pointers = (dtype, dtype)
        options = {}
    elif dtype == torch.float32 and m <= 64 and batch * m < 2**31:
        kernel = _bmm_small_fp32_kernel
        blocks = min(vector, batch * m)
        block = max(16, triton.next_power_of_2(m))
        args = (batch, m, size, m, size, m, size, m, block)
        pointers = (dtype, dtype, dtype)
        options = {}
    else:
        kernel = _bmm_square_cube_kernel
        cube_init = _prefer_cube_init(device)
        bm, bn, bk, group, peel = _select_cube_config(batch, m, es, cube, cube_init)
        # Use the native 512-byte panel order for medium grids on 910B1.
        # Require full K panels and one output stripe per tile. A power of
        # two permits wrapping the panel offset without integer division.
        panel = 512 // es
        stripe = m // 8
        stagger = (
            cube_init
            and batch == 1
            and cube == 24
            and m & (m - 1) == 0
            and stripe >= 128
            and m <= cube * 128
            and stripe % (bn if es == 4 else bm) == 0
            and panel % bk == 0
        )
        blocks = min(cube, batch * triton.cdiv(m, bm) * triton.cdiv(m, bn))
        args = (
            batch,
            m,
            size,
            m,
            size,
            m,
            size,
            m,
            bm,
            bn,
            bk,
            group,
            m % bm == 0 and m % bn == 0,
            m % bk == 0,
            peel or stagger,
            batch > 1,
            panel if stagger else 0,
        )
        pointers = (dtype, dtype, dtype)
        options = dict(multibuffer=True, unit_flag=True, sync_solver=False)
    grid = (blocks, 1, 1)
    if not aligned:
        return (lambda *tensors: kernel[grid](*tensors, *args, **options)), None, blocks

    from triton.runtime import driver

    stream = get_raw_stream_no_wait() or driver.active.get_current_stream
    compiled = kernel.warmup(*pointers, *args, grid=grid, **options)
    run = compiled[grid]

    def launch(*tensors):
        run(*tensors, *args, stream=stream(device))

    return launch, compiled, blocks


@lru_cache(maxsize=32)
def _inverse_launchers(device, batch, m):
    grid = (batch, 1, 1)
    rows = (batch * m, 1, 1)
    fp, i32 = torch.float32, torch.int32
    factor = _small_inv_kernel.warmup(fp, fp, i32, i32, m, 64, grid=grid)
    permute = _permute_inv_kernel.warmup(fp, i32, fp, m, 64, grid=rows)
    residual = _inverse_residual_kernel.warmup(fp, fp, fp, m, 64, False, grid=rows)
    correct = _inverse_residual_kernel.warmup(fp, fp, fp, m, 64, True, grid=rows)
    return factor[grid], permute[rows], residual[rows], correct[rows]


def _singular():
    raise LinAlgError(
        "linalg.inv: The diagonal element is zero, the inversion could not "
        "be completed because the input matrix is singular."
    )


@lru_cache(maxsize=32)
def _iteration_plan(device, batch, m):
    if not torch_device_fn.get_device_name(device).startswith("Ascend910B"):
        return None
    try:
        return _build_iteration_plan(device, batch, m)
    except _LAUNCHER_ERRORS as exc:
        logger.debug("Matrix inverse queue adapter unavailable: %s", exc)
        return None


def _build_iteration_plan(device, batch, m):
    submit = _host_launcher()
    if submit is None or not hasattr(submit, "inverse"):
        return None
    grid = (batch * m, 1, 1)
    fp = torch.float32
    kernels = tuple(
        _inverse_row_kernel.warmup(fp, fp, fp, torch.int32, m, 64, step, grid=grid)
        for step in ("seed", "update", "residual", "check")
    )
    for kernel in kernels:
        kernel[grid]  # Resolve the device function before checking the ABI.
    if not all(_supports_packed_launch(kernel, 4) for kernel in kernels):
        return None
    return submit.inverse(kernels, device, m, grid[0])


def _try_refined_inverse(a, dest):
    # A short Newton-Schulz iteration accelerates well-conditioned batches.
    # Every row must pass before publishing any result, even for aliased out.
    batch, m, _ = a.shape
    plan = _iteration_plan(a.get_device(), batch, m)
    if plan is None:
        return None
    if dest is None or not dest.is_contiguous() or dest.data_ptr() % 16:
        dest = torch.empty_like(a)
    return dest if plan(a, dest) else None


def _invert_batched(a3: torch.Tensor, num_aiv: int, dest=None) -> torch.Tensor:
    """Invert contiguous 3-D float32 square tensor (B, M, M) on NPU."""
    B, M, _ = a3.shape
    if 32 < M <= 64 and B <= 64 and a3.data_ptr() % 16 == 0:
        if B * M <= 4 * num_aiv:
            result = _try_refined_inverse(a3, dest)
            if result is not None:
                return result
        raw = get_raw_stream_no_wait()
        stream = raw(a3.get_device()) if raw is not None else None
        factor, permute, residual, correct = _inverse_launchers(a3.get_device(), B, M)
        work = torch.empty_like(a3)
        info = torch.empty(B, device=a3.device, dtype=torch.int32)
        order = torch.empty((B, 2, 64), device=a3.device, dtype=torch.int32)
        factor(a3, work, info, order, M, 64, stream=stream)
        # Guard singular pivots on device, then check the whole batch
        # before using the permutations or exposing any result.
        if any(info.tolist()):
            _singular()
        inv = torch.empty_like(a3)
        permute(work, order, inv, M, 64, stream=stream)
        residual(a3, inv, work, M, 64, False, stream=stream)
        # The last kernel consumes only the two temporaries. Even an
        # aliased output is safe now, after the last read of the input.
        if dest is None or not dest.is_contiguous() or dest.data_ptr() % 16:
            dest = inv
        correct(inv, work, dest, M, 64, True, stream=stream)
        return dest
    lu_res = _ascend_lu_factor_ex(a3)
    # info is zero on success, otherwise the one-based failing pivot.
    # Check all batches before any division in the triangular solve.
    info = lu_res.info
    status = info if info.numel() == 1 else _ascend_max(info)
    if status.item() != 0:
        _singular()
    lu = lu_res.LU.contiguous()
    pivots = lu_res.pivots.contiguous()
    inv = torch.empty((B, M, M), dtype=a3.dtype, device=a3.device)
    block_c = 64
    total = B * triton.cdiv(M, block_c)
    nprog = min(num_aiv, total)
    _lu_inv_tle_kernel[(nprog,)](
        lu,
        pivots,
        inv,
        B,
        M,
        lu.stride(0),
        lu.stride(1),
        pivots.stride(0),
        inv.stride(0),
        inv.stride(1),
        BLOCK_C=block_c,
        EVEN_C=(M % block_c == 0),
    )
    return inv


@lru_cache(maxsize=1)
def _host_launcher():
    """Avoid rebuilding an unavailable extension on every new shape."""
    try:
        return _build_host_launcher()
    except _LAUNCHER_ERRORS as exc:
        logger.debug("Matrix power queue adapter unavailable: %s", exc)
        return None


def _build_host_launcher():
    import os
    from pathlib import Path

    from torch.utils.cpp_extension import load

    from ..native_runtime import get_torch_npu

    runtime = get_torch_npu()
    home = os.environ.get("ASCEND_HOME_PATH")
    if runtime is None or not home:
        return None
    npu = Path(runtime.__file__).resolve().parent
    cann = Path(home)
    # Optimize the host's dispatch and queue handling only. All arithmetic
    # stays in the original Triton kernels, with their original math flags.
    return load(
        name="_flag_gems_matrix_power",
        sources=[str(Path(__file__).with_name("_matrix_power_launcher.cpp"))],
        extra_cflags=["-O2", "-fvisibility=hidden"],
        extra_include_paths=[
            str(npu / "include"),
            str(cann / "include"),
            str(cann / "include" / "experiment"),
            str(cann / "include" / "experiment" / "msprof"),
            str(cann / "pkg_inc"),
            str(cann / "pkg_inc" / "profiling"),
        ],
        extra_ldflags=[f"-L{npu}/lib", "-ltorch_npu", f"-L{cann}/lib64", "-lruntime"],
        with_cuda=False,
    )


def _supports_packed_launch(compiled, num_ptrs):
    """Recognize the 910B launcher ABI. Other builds use the JIT runner."""
    import re

    from triton.backends.ascend.driver import make_launcher

    runner = compiled.run
    if (
        getattr(runner, "compile_only", False)
        or getattr(runner, "enable_msprof_register_tensor", False)
        or getattr(compiled.metadata, "debug_enabled", False)
        or getattr(compiled.metadata, "debug", False)
    ):
        return False
    src = compiled.src

    def normalize(mapping):
        return {
            (src.fn.arg_names.index(k) if isinstance(k, str) else k): v
            for k, v in mapping.items()
        }

    source = make_launcher(
        normalize(src.constants), normalize(src.signature), compiled.metadata
    )
    fields = re.search(
        r"struct __attribute__\(\(packed\)\)\s*\{(.*?)\}\s*args\s*=\s*\{", source, re.S
    )
    if fields is None or "rtKernelLaunch(func, blockNum" not in source:
        return False
    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", fields[1], flags=re.S)
    pattern = (
        r"(void\s*\*|int32_t|uint32_t)\s+(\w+)\s+__attribute__\(\(aligned\((\d+)\)\)\);"
    )
    layout = [
        (ty.replace(" ", ""), key, int(align))
        for ty, key, align in re.findall(pattern, body)
    ]
    expected = [
        ("void*", key, 8) for key in ("ffts_addr", "syncBlockLock", "workspace_addr")
    ]
    expected.extend(("void*", f"arg{i}", 8) for i in range(num_ptrs))
    argc = {2: 8, 3: 11, 4: 5}[num_ptrs]
    expected.extend(("int32_t", f"arg{i}", 4) for i in range(num_ptrs, argc))
    expected.extend(("int32_t", f"grid{d}", 4) for d in "XYZ")
    return (
        expected == layout
        and not re.sub(pattern, "", body).strip()
        and "totalWorkSpaceSize =" not in source
        and "uint64_t syncBlockLockSize =" not in source
    )


@lru_cache(maxsize=128)
def _power_schedule(n):
    """Return (left, right, destination) slots for each product in ATen order.

    Slots 0 and 1 refer to the input and output. Slots 2 and 3 are scratch
    buffers. The last product always writes to slot 1.
    """
    if n == 2:
        return ((0, 0, 1),)
    if n == 3:
        return ((0, 0, 2), (2, 0, 1))
    if n == 4:
        return ((0, 0, 2), (2, 2, 1))
    # Keep ATen's operand order. Rounding the intermediate powers means
    # A @ A**4 and A**4 @ A can give different low-precision results.
    steps = []
    base, result = 0, None

    def product(left, right):
        slot = next(i for i in (1, 2, 3) if i != base and i != result)
        steps.append((left, right, slot))
        return slot

    while n:
        if n & 1:
            result = base if result is None else product(result, base)
        n >>= 1
        if n:
            base = product(base, base)
    last = steps[-1][2]
    slots = [0, 1, 2, 3]
    slots[1], slots[last] = slots[last], slots[1]
    return tuple((slots[a], slots[b], slots[c]) for a, b, c in steps)


def _matrix_power_positive(a, n, dest, launch):
    buffers = [a, dest, None, None]
    for left, right, target in _power_schedule(n):
        if buffers[target] is None:
            buffers[target] = torch.empty_like(a)
        launch(buffers[left], buffers[right], buffers[target])


@lru_cache(maxsize=128)
def _queued_plan(device, dtype, batch, m, n):
    mode = min(n, 2)
    _, compiled, blocks = _dense_launcher(device, dtype, batch, m, mode, True)
    if batch * m * m >= 2**31 or not torch_device_fn.get_device_name(
        device
    ).startswith("Ascend910B"):
        return None
    try:
        if not _supports_packed_launch(compiled, 2 if mode < 2 else 3):
            return None
        submit = _host_launcher()
    except _LAUNCHER_ERRORS as exc:
        logger.debug("Matrix power queue adapter unavailable: %s", exc)
        return None
    if submit is None:
        return None
    steps = b""
    if n >= 2:
        steps = bytes(i for step in _power_schedule(n) for i in step)
    return submit.plan(
        compiled, compiled.function, device, dtype, m, batch, blocks, n, steps
    )


_last_plan = None


def matrix_power_out(A: torch.Tensor, n: int, *, out: torch.Tensor) -> torch.Tensor:
    """Ascend Triton-TLE implementation of ``aten::matrix_power.out``.

    Computes the ``n``-th matrix power of a batched square matrix ``A`` and
    writes the result into ``out``, safely handling storage aliasing (e.g.
    ``out is A``), non-contiguous layouts, empty tensors, and zero/negative
    exponents.
    """
    logger.debug("GEMS_ASCEND MATRIX_POWER_OUT")
    plan = _last_plan
    if plan is not None and plan(A, n, out):
        return out

    if out is None:
        raise TypeError("matrix_power_out(): out must be provided")
    if A.ndim < 2:
        raise RuntimeError(
            f"matrix_power_out: A must be at least 2-D, got shape {tuple(A.shape)}"
        )
    M = A.shape[-1]
    if A.shape[-2] != M:
        raise RuntimeError(
            f"matrix_power_out: A must be square, got ({A.shape[-2]}, {M})"
        )
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError(f"matrix_power_out: n must be int, got {type(n).__name__}")
    if A.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError(
            f"matrix_power_out: Ascend backend supports float16, bfloat16, float32, "
            f"got {A.dtype}"
        )
    if out.device != A.device:
        raise RuntimeError(
            f"matrix_power_out: out device {out.device} does not match A device {A.device}"
        )
    if out.dtype != A.dtype:
        raise RuntimeError(
            f"matrix_power_out: out dtype {out.dtype} does not match A dtype {A.dtype}"
        )
    if n < 0 and A.dtype in (torch.float16, torch.bfloat16):
        raise RuntimeError(
            f"linalg.inv: Low precision dtypes not supported. Got {A.dtype}"
        )

    device = A.get_device()
    if torch_device_fn.current_device() != device:
        with torch_device_fn.device(A.device):
            return _matrix_power_out(A, n, out, M, device)
    return _matrix_power_out(A, n, out, M, device)


def _matrix_power_out(A, n, out, m, device):
    if out.shape != A.shape:
        if torch._C._is_alias_of(out, A):
            A = A.clone()
        out.resize_(A.shape)
    if A.numel() == 0 or (n == 1 and out is A):
        return out
    global _last_plan
    batch = A.numel() // (m * m)
    if n >= 0 and A.is_contiguous() and out.is_contiguous():
        plan = _queued_plan(device, A.dtype, batch, m, n)
        if plan is not None and plan(A, n, out):
            _last_plan = plan
            return out
    if n == 1:
        if torch._C._is_alias_of(out, A):
            A = A.clone(memory_format=torch.contiguous_format)
        if not (out.is_contiguous() and A.is_contiguous()):
            _ascend_copy(out, A)
            return out
    elif n < 0:
        _, vector = _get_device_cores(device)
        a3 = A.contiguous()
        if a3.ndim != 3:
            a3 = a3.view(batch, m, m)
        inv = _invert_batched(a3, vector, out if n == -1 else None)
        if inv is out:
            return out
        A = inv.view(A.shape)
        n = -n
    elif n > 1:
        A = A.contiguous()

    # A zero power never reads the input. Products may only write into
    # independent storage, including when the destination is a sliced view.
    dst = out
    if not out.is_contiguous() or (n > 1 and torch._C._is_alias_of(out, A)):
        dst = torch.empty(A.shape, dtype=A.dtype, device=A.device)
    if n == 0:
        A = dst
    aligned = (A.data_ptr() | dst.data_ptr()) % 16 == 0
    launch, _, _ = _dense_launcher(device, A.dtype, batch, m, min(n, 2), aligned)
    if n <= 1:
        launch(A, dst)
    else:
        _matrix_power_positive(A, n, dst, launch)
    if dst is not out:
        _ascend_copy(out, dst)
    return out


def _register_matrix_power_out(lib, key, dispatch_key):
    # Use the current Library's lifetime, including scoped only_enable and
    # use_gems registrations. Logging and instrumentation use Python dispatch.
    if (
        key != "matrix_power.out"
        or dispatch_key != "PrivateUse1"
        or logger.isEnabledFor(logging.DEBUG)
        or getattr(lib, "m", None) is None
    ):
        return False
    try:
        if not torch_device_fn.get_device_name().startswith("Ascend910B"):
            return False
        module = _host_launcher()
        if module is None:
            return False
        module.install(lib.m)
        return True
    except _LAUNCHER_ERRORS as exc:
        logger.debug("Using Python dispatch for matrix_power_out: %s", exc)
        return False


matrix_power_out._register_ascend_impl = _register_matrix_power_out
