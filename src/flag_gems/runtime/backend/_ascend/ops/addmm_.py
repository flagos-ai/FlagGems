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

import logging

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_DEVICE_PROPS_CACHE = {}


def _get_device_cores(device):
    """Query Ascend physical AI Cube / Vector core counts dynamically."""
    idx = 0 if device.index is None else int(device.index)
    cached = _DEVICE_PROPS_CACHE.get(idx)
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
    _DEVICE_PROPS_CACHE[idx] = result
    return result


def _has_internal_overlap_2d(t: torch.Tensor) -> bool:
    """Return True if a 2-D tensor maps multiple logical elements to one address."""
    if t.numel() <= 1:
        return False
    s0, s1 = t.shape
    st0, st1 = t.stride()
    if (s0 > 1 and st0 == 0) or (s1 > 1 and st1 == 0):
        return True
    if st0 < 0 or st1 < 0:
        return True
    if s0 > 1 and s1 > 1:
        lo_size, lo_stride, hi_stride = (s1, st1, st0) if st1 <= st0 else (s0, st0, st1)
        if hi_stride < lo_size * lo_stride:
            return True
    return False


def _select_tile_config(M: int, N: int, K: int, es: int, num_aic: int, beta_zero: bool):
    """Select hardware-aware power-of-two (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M).

    All choices are derived solely from on-chip UB/L1/L0C capacity bounds and
    AI Cube core wave occupancy, with zero static shape specialization.
    """
    if M <= 16:
        bm = 16
        bn = 16 if N <= 16 else (64 if N <= 64 else 128)
    elif M <= 64:
        bm = 64
        bn = 64 if N <= 64 else 128
    else:
        # Fused 2-D bias epilogue shares UB across 2 AIV sub-blocks per AIC;
        # capping BM*BN <= 16384 keeps fp32 accumulators + bias within 192 KiB UB.
        # When beta == 0, bias is not loaded so L0C allows BM*BN <= 32768.
        if beta_zero and M >= 128 and N >= 256:
            candidates = ((128, 256), (128, 128), (64, 128), (128, 64))
        elif es >= 4:
            # FP32 has 2x byte footprint per tile; prefer higher core utilization
            # when total tiles are fewer than one full AIC wave.
            candidates = ((128, 128), (64, 128), (128, 64), (64, 64))
        else:
            candidates = ((128, 128), (64, 128), (128, 64), (64, 64))

        bm, bn = 128, 128
        best_cost = None
        for cm, cn in candidates:
            if cm > M and cm > 64:
                continue
            if cn > N and cn > 64:
                continue
            tm = triton.cdiv(M, cm)
            tn = triton.cdiv(N, cn)
            tiles = tm * tn
            waves = triton.cdiv(tiles, num_aic)
            # Per-wave L1 operand fill volume proportional to waves * (cm + cn) * es.
            # For narrow single-wave low-precision launches (es <= 2), fewer tiles
            # reduce per-block launch/epilogue synchronization overhead.
            if waves == 1 and es <= 2:
                cost = (waves, tiles, -(cm * cn))
            else:
                cost = (waves, es * (cm + cn), tiles, -(cm * cn))
            if best_cost is None or cost < best_cost:
                best_cost = cost
                bm, bn = cm, cn

    # L1 single-stage capacity bound: es * max(bm, bn) * bk <= 65536 B.
    # For fp32 (es >= 4), require >= 4 K-loop steps to saturate double-buffer pipelining.
    max_bk = 256 if (es == 2 and max(bm, bn) <= 128) else 128
    min_k_steps = 4 if es >= 4 else 2
    bk = 32
    for cand in (256, 128, 64, 32):
        if cand <= max_bk and K >= cand and K % cand == 0:
            if cand == 32 or K >= cand * min_k_steps or (cand == 64 and K >= 128):
                bk = cand
                break
    else:
        cand = max_bk
        while cand > 32 and cand > K:
            cand //= 2
        bk = cand

    grid_m = triton.cdiv(M, bm)
    grid_n = triton.cdiv(N, bn)
    if grid_m * grid_n <= num_aic or grid_m <= 1:
        group_m = 1
    elif grid_m < 8:
        group_m = 4
    else:
        group_m = 8
    return bm, bn, bk, group_m


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K", "alpha", "beta"])
def _addmm_inplace_cube_tle_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    alpha,
    beta,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    BETA_IS_ZERO: tl.constexpr,
    UNIT_SCALARS: tl.constexpr,
    USE_TLE_BIAS: tl.constexpr,
    A_COL_MAJOR: tl.constexpr,
    B_COL_MAJOR: tl.constexpr,
):
    """Persistent dynamic Cube + TLE UB DMA in-place addmm_ kernel."""
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    total_tiles = grid_m * grid_n
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    num_steps = tl.cdiv(total_tiles - pid0, nprog)

    for step_idx in range(0, num_steps):
        pid = pid0 + step_idx * nprog
        if GROUP_M > 1:
            width = GROUP_M * grid_n
            group_id = pid // width
            group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
            pid_m = group_id * GROUP_M + (pid % group_size)
            pid_n = (pid % width) // group_size
        else:
            pid_m = pid // grid_n
            pid_n = pid % grid_n

        row_start = pid_m * BLOCK_M
        col_start = pid_n * BLOCK_N
        rm = tl.arange(0, BLOCK_M)
        rn = tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)

        # Promote only tile base offsets to int64 so >2^31 element tensors never overflow.
        a_base = a_ptr + tl.cast(row_start, tl.int64) * stride_am
        b_base = b_ptr + tl.cast(col_start, tl.int64) * stride_bn
        if A_COL_MAJOR:
            a_ptrs = a_base + rk[:, None] * stride_ak + rm[None, :] * stride_am
        else:
            a_ptrs = a_base + rm[:, None] * stride_am + rk[None, :] * stride_ak
        if B_COL_MAJOR:
            b_ptrs = b_base + rn[:, None] * stride_bn + rk[None, :] * stride_bk
        else:
            b_ptrs = b_base + rk[:, None] * stride_bk + rn[None, :] * stride_bn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        num_k = tl.cdiv(K, BLOCK_K)
        if not EVEN_M_N:
            mask_m = (row_start + rm) < M
            mask_n = (col_start + rn) < N

        for kb in range(0, num_k):
            if EVEN_M_N and EVEN_K:
                a_raw = tl.load(a_ptrs)
                b_raw = tl.load(b_ptrs)
            elif EVEN_M_N:
                mask_k = rk < (K - kb * BLOCK_K)
                a_raw = tl.load(
                    a_ptrs,
                    mask=mask_k[:, None] if A_COL_MAJOR else mask_k[None, :],
                    other=0.0,
                )
                b_raw = tl.load(
                    b_ptrs,
                    mask=mask_k[None, :] if B_COL_MAJOR else mask_k[:, None],
                    other=0.0,
                )
            elif EVEN_K:
                a_raw = tl.load(
                    a_ptrs,
                    mask=mask_m[None, :] if A_COL_MAJOR else mask_m[:, None],
                    other=0.0,
                )
                b_raw = tl.load(
                    b_ptrs,
                    mask=mask_n[:, None] if B_COL_MAJOR else mask_n[None, :],
                    other=0.0,
                )
            else:
                mask_k = rk < (K - kb * BLOCK_K)
                a_mask = (
                    (mask_k[:, None] & mask_m[None, :])
                    if A_COL_MAJOR
                    else (mask_m[:, None] & mask_k[None, :])
                )
                b_mask = (
                    (mask_n[:, None] & mask_k[None, :])
                    if B_COL_MAJOR
                    else (mask_k[:, None] & mask_n[None, :])
                )
                a_raw = tl.load(a_ptrs, mask=a_mask, other=0.0)
                b_raw = tl.load(b_ptrs, mask=b_mask, other=0.0)
            a = tl.trans(a_raw) if A_COL_MAJOR else a_raw
            b = tl.trans(b_raw) if B_COL_MAJOR else b_raw
            acc = tl.dot(a, b, acc, allow_tf32=False)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        c_base = (
            c_ptr
            + tl.cast(row_start, tl.int64) * stride_cm
            + tl.cast(col_start, tl.int64) * stride_cn
        )
        c_ptrs = c_base + rm[:, None] * stride_cm + rn[None, :] * stride_cn

        if BETA_IS_ZERO:
            if not UNIT_SCALARS:
                acc = acc * alpha
        else:
            if EVEN_M_N and USE_TLE_BIAS:
                bias_ub = tle.dsa.alloc(
                    [BLOCK_M, BLOCK_N],
                    dtype=c_ptr.dtype.element_ty,
                    mem_addr_space=tle.dsa.ascend.UB,
                )
                c_bp = tl.make_block_ptr(
                    base=c_ptr,
                    shape=(M, N),
                    strides=(stride_cm, stride_cn),
                    offsets=(row_start, col_start),
                    block_shape=(BLOCK_M, BLOCK_N),
                    order=(1, 0),
                )
                tle.dsa.copy(c_bp, bias_ub, [BLOCK_M, BLOCK_N])
                bias = tle.dsa.to_tensor(bias_ub, writable=False).to(tl.float32)
            elif EVEN_M_N:
                bias = tl.load(c_ptrs).to(tl.float32)
            else:
                mask_mn = mask_m[:, None] & mask_n[None, :]
                bias = tl.load(c_ptrs, mask=mask_mn, other=0.0).to(tl.float32)

            if UNIT_SCALARS:
                acc = acc + bias
            else:
                acc = acc * alpha + bias * beta

        out = acc.to(c_ptr.dtype.element_ty)
        if EVEN_M_N:
            tl.store(c_ptrs, out)
        else:
            tl.store(c_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


@libentry()
@triton.jit(
    do_not_specialize=[
        "M",
        "N",
        "stride_cm",
        "stride_cn",
        "n",
        "nfull",
        "base_tiles",
        "extra_tiles",
        "beta",
    ]
)
def _addmm_inplace_scale_tle_kernel(
    c_ptr,
    beta,
    M,
    N,
    stride_cm,
    stride_cn,
    n,
    nfull,
    base_tiles,
    extra_tiles,
    TILE: tl.constexpr,
    IS_CONTIG: tl.constexpr,
    BETA_IS_ZERO: tl.constexpr,
):
    """In-place TLE Vector kernel for K == 0 or alpha == 0 (scale or zero fill)."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    lane = tl.arange(0, TILE)

    if IS_CONTIG:
        my_tiles = base_tiles + tl.where(pid < extra_tiles, 1, 0)
        start_tile = pid * base_tiles + tl.minimum(pid, extra_tiles)
        ub = tle.dsa.alloc(
            [TILE],
            dtype=c_ptr.dtype.element_ty,
            mem_addr_space=tle.dsa.ascend.UB,
        )
        for i in tle.dsa.pipeline(0, my_tiles, 1, num_stages=2):
            offs = tl.cast(start_tile + i, tl.int64) * TILE + lane
            if BETA_IS_ZERO:
                zeros = tl.zeros((TILE,), dtype=c_ptr.dtype.element_ty)
                out_ub = tle.dsa.to_buffer(zeros, bind_buffer=ub)
                tle.dsa.copy(out_ub, c_ptr + offs, [TILE])
            else:
                tle.dsa.copy(c_ptr + offs, ub, [TILE])
                x = tle.dsa.to_tensor(ub, writable=False).to(tl.float32)
                y = (x * beta).to(c_ptr.dtype.element_ty)
                out_ub = tle.dsa.to_buffer(y, bind_buffer=ub)
                tle.dsa.copy(out_ub, c_ptr + offs, [TILE])

        rem = n - tl.cast(nfull, tl.int64) * TILE
        if (pid == 0) and (rem > 0):
            tail_offs = tl.cast(nfull, tl.int64) * TILE + lane
            mask = tail_offs < n
            if BETA_IS_ZERO:
                tl.store(
                    c_ptr + tail_offs,
                    tl.zeros((TILE,), dtype=c_ptr.dtype.element_ty),
                    mask=mask,
                )
            else:
                x = tl.load(c_ptr + tail_offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(
                    c_ptr + tail_offs, (x * beta).to(c_ptr.dtype.element_ty), mask=mask
                )
    else:
        total_blocks = tl.cdiv(n, TILE)
        for blk in range(pid, total_blocks, nprog):
            lin = tl.cast(blk, tl.int64) * TILE + lane
            mask = lin < n
            safe_lin = tl.where(mask, lin, 0)
            row = safe_lin // N
            col = safe_lin % N
            ptrs = c_ptr + row * stride_cm + col * stride_cn
            if BETA_IS_ZERO:
                tl.store(
                    ptrs, tl.zeros((TILE,), dtype=c_ptr.dtype.element_ty), mask=mask
                )
            else:
                x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
                tl.store(ptrs, (x * beta).to(c_ptr.dtype.element_ty), mask=mask)


def _launch_scale_or_zero(self: torch.Tensor, beta: float, beta_zero: bool):
    M, N = self.shape
    n = M * N
    _, num_aiv = _get_device_cores(self.device)
    is_contig = self.is_contiguous()
    if is_contig:
        tile = 8192 if self.element_size() <= 2 else 4096
        if n < tile:
            tile = max(64, triton.next_power_of_2(n))
        nfull = n // tile
        grid_size = max(1, min(num_aiv, nfull))
        base_tiles, extra_tiles = divmod(nfull, grid_size)
    else:
        tile = 1024
        nfull = 0
        base_tiles = 0
        extra_tiles = 0
        grid_size = max(1, min(num_aiv, triton.cdiv(n, tile)))
    with torch_device_fn.device(self.device):
        _addmm_inplace_scale_tle_kernel[(grid_size,)](
            self,
            beta,
            M,
            N,
            self.stride(0),
            self.stride(1),
            n,
            nfull,
            base_tiles,
            extra_tiles,
            TILE=tile,
            IS_CONTIG=is_contig,
            BETA_IS_ZERO=beta_zero,
        )
    return self


def addmm_(self, mat1, mat2, *, beta=1, alpha=1):
    """In-place fused matrix multiply-add for Ascend NPU using FlagTree TLE."""
    logger.debug("GEMS_ASCEND ADDMM_")
    if self.ndim != 2 or mat1.ndim != 2 or mat2.ndim != 2:
        raise RuntimeError(
            f"addmm_ expects 2-D tensors, got self={self.ndim}D, "
            f"mat1={mat1.ndim}D, mat2={mat2.ndim}D"
        )
    if not self.dtype.is_floating_point:
        raise AssertionError("Only floating-point dtypes are supported")
    if mat1.dtype != self.dtype or mat2.dtype != self.dtype:
        raise RuntimeError(
            f"Expected self, mat1, and mat2 to have the same dtype, "
            f"got {self.dtype}, {mat1.dtype}, and {mat2.dtype}"
        )
    M, K = mat1.shape
    K2, N = mat2.shape
    if K != K2:
        raise AssertionError("Incompatible dimensions")
    if self.shape != (M, N):
        raise RuntimeError(
            f"output with shape {list(self.shape)} doesn't match the broadcast shape [{M}, {N}]"
        )
    if _has_internal_overlap_2d(self):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location. Please clone() the tensor before "
            "performing the operation."
        )

    if M == 0 or N == 0:
        return self

    alpha_f = float(alpha)
    beta_f = float(beta)
    beta_zero = beta_f == 0.0
    alpha_zero = alpha_f == 0.0

    # Match PyTorch semantics: K == 0 or alpha == 0 skips mat1 @ mat2 completely.
    if K == 0 or alpha_zero:
        if not beta_zero and beta_f == 1.0:
            return self
        return _launch_scale_or_zero(self, beta_f, beta_zero)

    # Alias protection: clone operands sharing storage with `self` before in-place write.
    if torch._C._is_alias_of(self, mat1):
        mat1 = mat1.clone()
    if torch._C._is_alias_of(self, mat2):
        mat2 = mat2.clone()

    # Preserve row-major (NN) and column-major (NT/TN/TT) views; materialize general strided views.
    if mat1.stride(0) > 1 and mat1.stride(1) > 1:
        mat1 = mat1.contiguous()
    if mat2.stride(0) > 1 and mat2.stride(1) > 1:
        mat2 = mat2.contiguous()

    # If `self` is not row-unit-stride (e.g. transposed or general strided slice),
    # compute in a contiguous buffer and scatter back in-place so all DMA loads/stores
    # remain unit-stride contiguous while preserving `self`'s identity and strides.
    self_non_row_unit = (self.stride(1) != 1) and (N > 1)
    target = self.contiguous() if (self_non_row_unit and not beta_zero) else None
    if self_non_row_unit and beta_zero:
        target = torch.empty((M, N), device=self.device, dtype=self.dtype)
    out_tensor = target if target is not None else self

    a_col_major = mat1.stride(0) == 1 and mat1.stride(1) > 1
    b_col_major = mat2.stride(0) == 1 and mat2.stride(1) > 1

    num_aic, _ = _get_device_cores(self.device)
    bm, bn, bk, group_m = _select_tile_config(
        M, N, K, self.element_size(), num_aic, beta_zero
    )
    even_mn = (M % bm == 0) and (N % bn == 0)
    even_k = K % bk == 0
    unit_scalars = (alpha_f == 1.0) and (beta_zero or beta_f == 1.0)
    use_tle_bias = (
        (not beta_zero)
        and even_mn
        and out_tensor.stride(1) == 1
        and out_tensor.stride(0) >= N
    )

    total_tiles = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    grid = (min(total_tiles, num_aic),)
    with torch_device_fn.device(self.device):
        _addmm_inplace_cube_tle_kernel[grid](
            mat1,
            mat2,
            out_tensor,
            alpha_f,
            beta_f,
            M,
            N,
            K,
            mat1.stride(0),
            mat1.stride(1),
            mat2.stride(0),
            mat2.stride(1),
            out_tensor.stride(0),
            out_tensor.stride(1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=group_m,
            EVEN_M_N=even_mn,
            EVEN_K=even_k,
            BETA_IS_ZERO=beta_zero,
            UNIT_SCALARS=unit_scalars,
            USE_TLE_BIAS=use_tle_bias,
            A_COL_MAJOR=a_col_major,
            B_COL_MAJOR=b_col_major,
            multibuffer=True,
            unit_flag=True,
        )

    if target is not None:
        self.copy_(target)
    return self
