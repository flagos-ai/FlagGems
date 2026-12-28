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

import logging

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .linalg_lu_factor_ex import linalg_lu_factor_ex as _ascend_lu_factor_ex

logger = logging.getLogger(__name__)

_DEVICE_CORES_CACHE = {}


def _get_device_cores(device):
    """Query Ascend physical AI Cube / Vector core counts dynamically."""
    idx = 0 if device.index is None else int(device.index)
    cached = _DEVICE_CORES_CACHE.get(idx)
    if cached is not None:
        return cached
    num_aic, num_aiv = 1, 1
    try:
        from triton.runtime import driver

        props = driver.active.utils.get_device_properties(idx)
        if isinstance(props, dict):
            num_aic = int(
                props.get("num_aicore")
                or props.get("ai_core_num")
                or props.get("num_sm")
                or 1
            )
            num_aiv = int(props.get("num_vectorcore") or num_aic)
    except Exception:
        try:
            num_aic = int(torch.npu.get_device_properties(idx).ai_core_num)
            num_aiv = num_aic * 2
        except Exception:
            num_aic, num_aiv = 1, 1
    result = (max(1, num_aic), max(1, num_aiv))
    _DEVICE_CORES_CACHE[idx] = result
    return result


def _has_internal_overlap(t: torch.Tensor) -> bool:
    """Return True if a tensor maps multiple logical coordinates to one element."""
    if t.numel() <= 1:
        return False
    dims = []
    for sz, st in zip(t.shape, t.stride()):
        if sz <= 1:
            continue
        if st <= 0:
            return True
        dims.append((st, sz))
    dims.sort()
    span = 1
    for st, sz in dims:
        if st < span:
            return True
        span += (sz - 1) * st
    return False


def _select_cube_config(B: int, M: int, es: int, num_aic: int):
    """Select hardware-aware power-of-two (BM, BN, BK, GROUP_M, PEEL_K0).

    Derived purely from on-chip L1/L0C capacity bounds, AI Cube wave efficiency,
    and K-loop pipeline depth with zero static shape specialization.
    """
    if M <= 16:
        return 16, 16, 16, 1, True
    if M <= 32:
        return 32, 32, 32, 1, True
    if M <= 64:
        return 64, 64, 64, 1, True

    if es >= 4:
        candidates = (
            ((128, 256), (128, 128), (64, 128)) if M >= 128 else ((64, 128), (64, 64))
        )
        bm, bn = 128, 128
        best_cost = None
        for cm, cn in candidates:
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


# ===========================================================================
# Kernel 1: Dynamic Persistent Square Cube BMM (Pure AI_CORE when PEEL_K0=True)
# ===========================================================================


@libentry()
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


# ===========================================================================
# Kernel 2: TLE Vector Kernel for Batched Identity (n == 0) and Copy (n == 1)
# ===========================================================================


@libentry()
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


# ===========================================================================
# Kernel 3: TLE Vectorized In-Place LU Triangular Solve for Matrix Inverse (n < 0)
# ===========================================================================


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
            pos = tl.where(pos == k, p, tl.where(pos == p, k, pos))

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
                tle.dsa.copy(op + i * stride_om + cols, acc_ub, [BLOCK_C])
                acc = tle.dsa.to_tensor(acc_ub, writable=True)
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


# ===========================================================================
# Host Launch Helpers
# ===========================================================================


def _launch_bmm(a: torch.Tensor, b: torch.Tensor, dst: torch.Tensor, num_aic: int):
    """Launch dynamic Cube square BMM on contiguous 3-D tensors (B, M, M)."""
    B, M, _ = a.shape
    es = a.element_size()
    bm, bn, bk, group_m, peel_k0 = _select_cube_config(B, M, es, num_aic)
    total_tiles = B * triton.cdiv(M, bm) * triton.cdiv(M, bn)
    nprog = min(num_aic, total_tiles)
    even_mn = (M % bm == 0) and (M % bn == 0)
    even_k = M % bk == 0
    is_batched = B > 1
    _bmm_square_cube_kernel[(nprog,)](
        a,
        b,
        dst,
        B,
        M,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        dst.stride(0),
        dst.stride(1),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        GROUP_M=group_m,
        EVEN_M_N=even_mn,
        EVEN_K=even_k,
        PEEL_K0=peel_k0,
        IS_BATCHED=is_batched,
        multibuffer=True,
        unit_flag=True,
    )


def _launch_eye_or_copy(
    src: torch.Tensor, dst: torch.Tensor, M: int, mode_eye: bool, num_aiv: int
):
    """Launch TLE vector kernel to fill batched identity or copy contiguous buffer."""
    total_elems = dst.numel()
    if total_elems == 0:
        return
    tile = 8192 if dst.element_size() >= 4 else 16384
    nfull = total_elems // tile
    nprog = max(1, min(num_aiv, max(1, nfull)))
    base_tiles = nfull // nprog
    extra_tiles = nfull % nprog
    _eye_or_copy_tle_kernel[(nprog,)](
        src,
        dst,
        M,
        M * M,
        total_elems,
        nfull,
        base_tiles,
        extra_tiles,
        TILE=tile,
        MODE_EYE=mode_eye,
    )


def _invert_batched(a3: torch.Tensor, num_aiv: int) -> torch.Tensor:
    """Invert contiguous 3-D float32 square tensor (B, M, M) on NPU."""
    B, M, _ = a3.shape
    try:
        lu_res = _ascend_lu_factor_ex(a3)
    except RuntimeError as exc:
        # Tiny blocked matrices can raise before returning the LU ``info``
        # tensor. Keep the singular-inverse error consistent across paths.
        message = str(exc).lower()
        if "zero" not in message and "singular" not in message:
            raise
        raise RuntimeError(
            "linalg.inv: The diagonal element is zero, the inversion could not "
            "be completed because the input matrix is singular."
        ) from exc
    info = lu_res.info
    if info.numel() > 0 and int(info.max().item()) != 0:
        raise RuntimeError(
            "linalg.inv: The diagonal element is zero, the inversion could not "
            "be completed because the input matrix is singular."
        )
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


def _matrix_power_positive(
    a3: torch.Tensor,
    n: int,
    dest3: torch.Tensor,
    num_aic: int,
):
    """Compute a3 ** n (n >= 2) into contiguous dest3 with minimal workspace."""
    if n == 2:
        _launch_bmm(a3, a3, dest3, num_aic)
        return

    if n == 3:
        tmp = torch.empty_like(a3)
        _launch_bmm(a3, a3, tmp, num_aic)
        _launch_bmm(tmp, a3, dest3, num_aic)
        return

    if n == 4:
        tmp = torch.empty_like(a3)
        _launch_bmm(a3, a3, tmp, num_aic)
        _launch_bmm(tmp, tmp, dest3, num_aic)
        return

    if n == 5:
        # Reuse dest3 as ping-pong slot: 1 workspace allocation, 0 trailing copy.
        tmp = torch.empty_like(a3)
        _launch_bmm(a3, a3, dest3, num_aic)
        _launch_bmm(dest3, dest3, tmp, num_aic)
        _launch_bmm(tmp, a3, dest3, num_aic)
        return

    # General binary exponentiation for any n >= 5 using pre-computed schedule
    # with at most 2 temporary workspaces + dest3 so the final multiply writes
    # directly into dest3 with zero trailing copy.
    ops = []
    # Abstract slots: -1 = a3, 0/1/2 = writable slots (2 = dest3 when safe)
    slot_pool = [0, 1, 2]

    def _pick_slot(excl_a, excl_b):
        for s in slot_pool:
            if s != excl_a and s != excl_b:
                return s
        return 0

    base = -1
    res = -2
    rem = n
    while rem > 0:
        if rem & 1:
            if res == -2:
                res = base
            else:
                dst_s = _pick_slot(res, base)
                ops.append((res, base, dst_s))
                res = dst_s
        rem >>= 1
        if rem > 0:
            dst_s = _pick_slot(base, res)
            ops.append((base, base, dst_s))
            base = dst_s

    final_slot = ops[-1][2]
    # Map abstract slot -> concrete tensor; assign final_slot directly to dest3
    # whenever dest3 does not alias a3 and final_slot is not read after being
    # overwritten (always true for the last op's dst).
    slot_map = {-1: a3}
    slot_map[final_slot] = dest3
    for lhs, rhs, dst_s in ops:
        if dst_s not in slot_map:
            slot_map[dst_s] = torch.empty_like(a3)
        _launch_bmm(slot_map[lhs], slot_map[rhs], slot_map[dst_s], num_aic)
    if slot_map[final_slot] is not dest3:
        dest3.copy_(slot_map[final_slot])


# ===========================================================================
# Public Entry Point
# ===========================================================================


def matrix_power_out(A: torch.Tensor, n: int, *, out: torch.Tensor) -> torch.Tensor:
    """Ascend Triton-TLE implementation of ``aten::matrix_power.out``.

    Computes the ``n``-th matrix power of a batched square matrix ``A`` and
    writes the result into ``out``, safely handling storage aliasing (e.g.
    ``out is A``), non-contiguous layouts, empty tensors, and zero/negative
    exponents.
    """
    logger.debug("GEMS_ASCEND MATRIX_POWER_OUT")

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

    aliases_a = torch._C._is_alias_of(out, A)
    if out.shape != A.shape:
        if aliases_a:
            A = A.clone()
            aliases_a = False
        out.resize_(A.shape)

    if A.numel() == 0:
        return out

    num_aic, num_aiv = _get_device_cores(A.device)
    out_overlap = _has_internal_overlap(out)
    direct_out = (not aliases_a) and (not out_overlap) and out.is_contiguous()

    B = A.numel() // (M * M)

    with torch_device_fn.device(A.device):
        if n == 0:
            if direct_out:
                _launch_eye_or_copy(out.reshape(-1), out.reshape(-1), M, True, num_aiv)
            else:
                tmp = torch.empty(A.shape, dtype=A.dtype, device=A.device)
                _launch_eye_or_copy(tmp.reshape(-1), tmp.reshape(-1), M, True, num_aiv)
                out.copy_(tmp)
            return out

        if n == 1:
            if out is A and not out_overlap:
                return out
            if direct_out and A.is_contiguous():
                _launch_eye_or_copy(A.reshape(-1), out.reshape(-1), M, False, num_aiv)
            else:
                src = A.clone() if aliases_a else A
                out.copy_(src)
            return out

        # Materialize contiguous 3-D view (B, M, M); clone if aliased with out.
        if aliases_a or not A.is_contiguous():
            a3 = A.reshape(B, M, M).contiguous()
            if torch._C._is_alias_of(out, a3):
                a3 = a3.clone()
        else:
            a3 = A.reshape(B, M, M)

        if n < 0:
            a3 = _invert_batched(a3, num_aiv)
            n = -n
            # a3 is now a fresh independent buffer; never aliases out.
            aliases_a = False
            direct_out = (not out_overlap) and out.is_contiguous()
            if n == 1:
                if direct_out:
                    _launch_eye_or_copy(
                        a3.reshape(-1), out.reshape(-1), M, False, num_aiv
                    )
                else:
                    out.copy_(a3.reshape(A.shape))
                return out

        if direct_out:
            dest3 = out.reshape(B, M, M)
            _matrix_power_positive(a3, n, dest3, num_aic)
        else:
            dest3 = torch.empty((B, M, M), dtype=A.dtype, device=A.device)
            _matrix_power_positive(a3, n, dest3, num_aic)
            out.copy_(dest3.reshape(A.shape))

    return out
