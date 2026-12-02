# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Composable pure-Triton quantized Linear SME GEMM kernels (`W8A8` & `W8A16`)
for Iluvatar BI-V150 (`ivcore11`), registered with `flag_gems.utils.quant_config`.

Microarchitectural Highlights (`ivcore11` Wave64 Dual-SME):
  1. Zero-Copy `M=1 -> M=2` Dual-SME Promotion: `ivcore11` matrix instructions
     (`use_sme=3`) require 2D tiles with `M >= 2`. When `M == 1` activations carry
     2-row backing storage (allocated by `quant_precondition._alloc_q_and_s`),
     `_launch_quant_gemm_impl` creates a zero-copy `as_strided((2, K))` view,
     avoiding extra padding kernels on the single-request Decode critical path.
  2. Single-Dot Wide `[BM, 256]` Interleaved SwiGLU + FWHT-64 Epilogue (`EPILOGUE_MODE=2`):
     Exploits 128-column physical `[Gate, Up]` interleaving (`col_layout="interleaved_64"`)
     to merge two `[BM, 128]` matrix multiplications into a single `[BM, 256]` (`W=16`)
     SME `tl.dot`, dequantizes once, splits `(g, u)` in registers via `tl.split`,
     applies `silu(g) * u`, and executes 6-stage intra-wavefront `_hadamard_64` before store.
  3. Deterministic Two-Kernel Split-K: Writes FP32 partial tiles `[SPLIT_K, M_LAUNCH, N]`
     followed by `quant_splitk_reduce_kernel`, avoiding non-deterministic BF16 global
     `atomic_add` contention on the 16 MiB L2 cache.
  4. Dynamic `W8A16 -> W8A8` Promotion: Automatically promotes `W8A16` layers (e.g.,
     `LM-Head`) to `W8A8` INT8 SME (`240 TOPS` vs `120 TFLOPS`) once `M >= 32`.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_gems.utils.quant_config import (
    DTYPE_BF16,
    DTYPE_FP16,
    GemmTuningConfig,
    QuantLayerConfig,
    QuantWeightTensor,
    code_to_dtype,
    dtype_to_code,
    quant_gemm_w8a8,
    quant_gemm_w8a16,
    quantize_linear_weight,
    register_quant_gemm_w8a8,
    register_quant_gemm_w8a16,
    register_quant_layout_resolver,
    register_quant_linear,
)
from flag_gems.utils.quant_precondition import (
    fused_add_rmsnorm_quant,
    quant_input,
    rmsnorm_quant,
)

from .gemm_heuristic import (
    FastKernelLauncher,
    all_ptrs_aligned_16,
    get_interval_table,
    int_align_spec,
    lookup_gemm_tuning,
)

_cuda_get_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_cuda_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_GEMM_LAUNCHER = FastKernelLauncher()
_REDUCE_LAUNCHER = FastKernelLauncher()
_M1_PAD_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_SPLITK_WS_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _stream_key(dev: torch.device) -> tuple[int, int]:
    """Return `(device_index, raw_stream_handle)` used to isolate per-stream scratch caches."""
    idx = dev.index if dev.index is not None else _cuda_get_device()
    return idx, (_cuda_raw_stream(idx) if _cuda_raw_stream is not None else 0)


def _get_m1_dual_sme_inputs(
    x_q: torch.Tensor, x_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad `M=1` to `M_launch=2` (`[:2]` slice of zeroed `(64, K)` buffer) for CoreX `use_sme=3`."""
    k = x_q.shape[1]
    key = (*_stream_key(x_q.device), k)
    pair = _M1_PAD_CACHE.get(key)
    if pair is None:
        if torch.cuda.is_current_stream_capturing():
            pa = torch.zeros((2, k), dtype=torch.int8, device=x_q.device)
            ps = torch.zeros((2,), dtype=torch.float32, device=x_q.device)
            pa[:1].copy_(x_q)
            ps[:1].copy_(x_scale)
            return pa, ps
        pair = (
            torch.zeros((64, k), dtype=torch.int8, device=x_q.device)[:2],
            torch.zeros((64,), dtype=torch.float32, device=x_q.device)[:2],
        )
        _M1_PAD_CACHE[key] = pair
    pa2, ps2 = pair
    pa2[:1].copy_(x_q)
    ps2[:1].copy_(x_scale)
    return pa2, ps2


def _get_splitk_workspace(
    dev: torch.device, split_k: int, m_launch: int, n: int
) -> torch.Tensor:
    """Return a stream-local FP32 partial-sum buffer `[split_k, m_launch, n]` for Split-K GEMM."""
    need, s_key = split_k * m_launch * n, _stream_key(dev)
    ws = _SPLITK_WS_CACHE.get(s_key)
    if ws is None or ws.numel() < need:
        if torch.cuda.is_current_stream_capturing():
            return torch.empty((split_k, m_launch, n), dtype=torch.float32, device=dev)
        ws = torch.empty((max(need, 4 * 64 * 4096),), dtype=torch.float32, device=dev)
        _SPLITK_WS_CACHE[s_key] = ws
    return ws[:need].view(split_k, m_launch, n)


# Intra-wavefront 6-stage Sylvester Fast Walsh-Hadamard Transform (`H_64 / 8`):
# Reshapes `(OUTER, 64)` into `(OUTER, 32, 2)` and iterates 6 butterfly stages of
# `tl.split` -> `(a + b, a - b)` -> `tl.join` -> `tl.permute((0, 2, 1))`, executing
# entirely inside Wave64 VGPRs/lane-shuffles without shared memory or barriers.
@triton.jit
def _hadamard_64(x, OUTER: tl.constexpr):
    """Exact 6-stage intra-wavefront Sylvester Walsh-Hadamard `H_64 = (1/8) H_2^{x6}`."""
    v = tl.reshape(x, (OUTER, 32, 2))
    for _ in tl.static_range(6):
        a, b = tl.split(v)
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (OUTER, 32, 2))
    return tl.reshape(v, x.shape) * 0.125


# Unified W8A8 / W8A16 SME GEMM kernel:
#   - `EPILOGUE_MODE == 0`: standard contiguous `[M, N]` output.
#   - `EPILOGUE_MODE == 1`: de-interleaves 64/128-col interleaved `[Gate, Up]` back into
#     contiguous `[Gate (N/2), Up (N/2)]` halves when unfused linear output is requested.
#   - `EPILOGUE_MODE == 2`: fused `[Gate, Up] -> SwiGLU -> Hadamard-64` writing `[M, N/2]`;
#     when `BLOCK_N == 128` and `BLOCK_M >= 32`, fuses both 128-col halves into a single
#     wide `[BLOCK_M, 256]` INT8 SME `tl.dot` (`BN_FULL = 256`) and splits `(g, u)` in VGPRs.
@triton.jit
def quant_gemm_kernel(
    A,
    B,
    As,
    Bs,
    Bias,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IS_W8A8: tl.constexpr,
    EPILOGUE_MODE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    M_GT_1: tl.constexpr,
):
    """Unified W8A8/W8A16 SME GEMM kernel supporting Split-K and fused SwiGLU+FWHT64 epilogues."""
    pid, iz = tl.program_id(0), tl.program_id(1)
    N_EFF: tl.constexpr = (N // 2) if EPILOGUE_MODE == 2 else N
    grid_m, grid_n = tl.cdiv(M, BLOCK_M), tl.cdiv(N_EFF, BLOCK_N)
    if GROUP_M > 1:
        width = GROUP_M * grid_n
        group_id = pid // width
        group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m, pid_n = (
            group_id * GROUP_M + (pid % group_size),
            (pid % width) // group_size,
        )
    else:
        pid_m, pid_n = pid // grid_n, pid % grid_n

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    EVEN_K: tl.constexpr = (K % (BLOCK_K * SPLIT_K)) == 0
    k_per_split: tl.constexpr = K // SPLIT_K

    if IS_W8A8:
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
        rk = (
            (iz * k_per_split + tl.arange(0, BLOCK_K))
            if EVEN_K
            else (iz * BLOCK_K + tl.arange(0, BLOCK_K))
        )
        ap = A + ram[:, None] * K + rk[None, :]

        if EPILOGUE_MODE == 0 or EPILOGUE_MODE == 1:
            rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
            bp, acc = B + rk[:, None] + rbn[None, :] * K, tl.zeros(
                (BLOCK_M, BLOCK_N), dtype=tl.int32
            )
            if EVEN_K:
                for _ in range(0, k_per_split // BLOCK_K):
                    acc = tl.dot(tl.load(ap), tl.load(bp), acc, out_dtype=tl.int32)
                    ap += BLOCK_K
                    bp += BLOCK_K
            else:
                k_step: tl.constexpr = BLOCK_K * SPLIT_K
                for k_it in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
                    km = rk < (K - k_it * k_step)
                    acc = tl.dot(
                        tl.load(ap, mask=km[None, :], other=0),
                        tl.load(bp, mask=km[:, None], other=0),
                        acc,
                        out_dtype=tl.int32,
                    )
                    ap += k_step
                    bp += k_step

            cm, cn_src = pid_m * BLOCK_M + tl.arange(
                0, BLOCK_M
            ), pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            cn_dst = (
                (
                    (pid_n % 2) * (N // 2)
                    + (pid_n // 2) * BLOCK_N
                    + tl.arange(0, BLOCK_N)
                )
                if EPILOGUE_MODE == 1
                else cn_src
            )
            mask = (cm[:, None] < M) & (cn_src[None, :] < N)
            a_s0 = (
                tl.load(As + cm, mask=cm < M, other=0.0).to(tl.float32)[:, None]
                if M_GT_1
                else tl.load(As).to(tl.float32)
            )
            val = (
                acc.to(tl.float32)
                * a_s0
                * tl.load(Bs + cn_src, mask=cn_src < N, other=0.0).to(tl.float32)[
                    None, :
                ]
            )
            if HAS_BIAS and SPLIT_K == 1:
                val += tl.load(Bias + cn_dst, mask=cn_dst < N, other=0.0).to(
                    tl.float32
                )[None, :]
            if SPLIT_K == 1:
                tl.store(
                    C + cm[:, None] * N + cn_dst[None, :],
                    val.to(C.dtype.element_ty),
                    mask=mask,
                )
            else:
                tl.store(
                    C + iz * (M * N) + cm[:, None] * N + cn_dst[None, :], val, mask=mask
                )
        else:
            cm, cn_sub = pid_m * BLOCK_M + tl.arange(
                0, BLOCK_M
            ), pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            a_s = (
                tl.load(As + cm, mask=cm < M, other=0.0).to(tl.float32)[:, None]
                if M_GT_1
                else tl.load(As).to(tl.float32)
            )
            if (BLOCK_N == 128) and (BLOCK_M >= 32):
                BN_FULL: tl.constexpr = 2 * BLOCK_N
                rn_full = pid_n * BN_FULL + tl.arange(0, BN_FULL)
                rbn_full = tl.max_contiguous(
                    tl.multiple_of(rn_full % N, BN_FULL), BN_FULL
                )
                bp_full = B + rk[:, None] + rbn_full[None, :] * K
                acc_full = tl.zeros((BLOCK_M, BN_FULL), dtype=tl.int32)
                if EVEN_K:
                    for _ in range(0, K // BLOCK_K):
                        acc_full = tl.dot(
                            tl.load(ap), tl.load(bp_full), acc_full, out_dtype=tl.int32
                        )
                        ap += BLOCK_K
                        bp_full += BLOCK_K
                else:
                    for k_it in range(0, tl.cdiv(K, BLOCK_K)):
                        km = rk < (K - k_it * BLOCK_K)
                        acc_full = tl.dot(
                            tl.load(ap, mask=km[None, :], other=0),
                            tl.load(bp_full, mask=km[:, None], other=0),
                            acc_full,
                            out_dtype=tl.int32,
                        )
                        ap += BLOCK_K
                        bp_full += BLOCK_K
                scaled_full = (
                    acc_full.to(tl.float32)
                    * a_s
                    * tl.load(Bs + rbn_full).to(tl.float32)[None, :]
                )
                g, u = tl.split(
                    tl.permute(
                        tl.reshape(scaled_full, (BLOCK_M, 2, BLOCK_N)), (0, 2, 1)
                    )
                )
            else:
                r_sub = tl.arange(0, BLOCK_N)
                rg = tl.max_contiguous(
                    tl.multiple_of((pid_n * (2 * BLOCK_N) + r_sub) % N, BLOCK_N),
                    BLOCK_N,
                )
                ru = tl.max_contiguous(
                    tl.multiple_of(
                        (pid_n * (2 * BLOCK_N) + BLOCK_N + r_sub) % N, BLOCK_N
                    ),
                    BLOCK_N,
                )
                bp_g, bp_u = (
                    B + rk[:, None] + rg[None, :] * K,
                    B + rk[:, None] + ru[None, :] * K,
                )
                acc_g, acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32), tl.zeros(
                    (BLOCK_M, BLOCK_N), dtype=tl.int32
                )
                if EVEN_K:
                    for _ in range(0, K // BLOCK_K):
                        a = tl.load(ap)
                        acc_g += tl.dot(a, tl.load(bp_g), out_dtype=tl.int32)
                        acc_u += tl.dot(a, tl.load(bp_u), out_dtype=tl.int32)
                        ap += BLOCK_K
                        bp_g += BLOCK_K
                        bp_u += BLOCK_K
                else:
                    for k_it in range(0, tl.cdiv(K, BLOCK_K)):
                        km = rk < (K - k_it * BLOCK_K)
                        a = tl.load(ap, mask=km[None, :], other=0)
                        acc_g += tl.dot(
                            a,
                            tl.load(bp_g, mask=km[:, None], other=0),
                            out_dtype=tl.int32,
                        )
                        acc_u += tl.dot(
                            a,
                            tl.load(bp_u, mask=km[:, None], other=0),
                            out_dtype=tl.int32,
                        )
                        ap += BLOCK_K
                        bp_g += BLOCK_K
                        bp_u += BLOCK_K
                g = acc_g.to(tl.float32) * a_s * tl.load(Bs + rg)[None, :]
                u = acc_u.to(tl.float32) * a_s * tl.load(Bs + ru)[None, :]
            if HAS_BIAS:
                g += tl.load(Bias + cn_sub, mask=cn_sub < N_EFF, other=0.0).to(
                    tl.float32
                )[None, :]
                u += tl.load(Bias + N_EFF + cn_sub, mask=cn_sub < N_EFF, other=0.0).to(
                    tl.float32
                )[None, :]
            sw = (g * tl.sigmoid(g)) * u
            out_ty: tl.constexpr = C.dtype.element_ty
            rmask, c_base = cm[:, None] < M, C + cm[:, None] * N_EFF
            if BLOCK_N == 128:
                s0, s1 = tl.split(
                    tl.permute(tl.reshape(sw.to(out_ty), (BLOCK_M, 2, 64)), (0, 2, 1))
                )
                c0, c1 = (
                    pid_n * BLOCK_N + tl.arange(0, 64)[None, :],
                    pid_n * BLOCK_N + 64 + tl.arange(0, 64)[None, :],
                )
                tl.store(
                    c_base + c0,
                    _hadamard_64(s0.to(tl.float32), BLOCK_M).to(out_ty),
                    mask=rmask & (c0 < N_EFF),
                )
                tl.store(
                    c_base + c1,
                    _hadamard_64(s1.to(tl.float32), BLOCK_M).to(out_ty),
                    mask=rmask & (c1 < N_EFF),
                )
            else:
                tl.store(
                    c_base + cn_sub[None, :],
                    _hadamard_64(sw.to(out_ty).to(tl.float32), BLOCK_M).to(out_ty),
                    mask=rmask & (cn_sub[None, :] < N_EFF),
                )
    else:
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
        rk = iz * BLOCK_K + tl.arange(0, BLOCK_K)
        k_step_w16: tl.constexpr = BLOCK_K * SPLIT_K
        m_mask = rm < M
        ap, bp, acc = (
            A + rm[:, None] * K + rk[None, :],
            B + rk[:, None] + rbn[None, :] * K,
            tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32),
        )
        for k_it in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
            km = rk < (K - k_it * k_step_w16)
            a = tl.load(ap, mask=m_mask[:, None] & km[None, :], other=0.0)
            acc = tl.dot(a, tl.load(bp, mask=km[:, None], other=0).to(a.dtype), acc)
            ap += k_step_w16
            bp += k_step_w16
        cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = cn < N
        val = acc * tl.load(Bs + cn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        if HAS_BIAS and SPLIT_K == 1:
            val += tl.load(Bias + cn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        mask = m_mask[:, None] & n_mask[None, :]
        if SPLIT_K == 1:
            tl.store(
                C + rm[:, None] * N + cn[None, :], val.to(C.dtype.element_ty), mask=mask
            )
        else:
            tl.store(C + iz * (M * N) + rm[:, None] * N + cn[None, :], val, mask=mask)


# Deterministic second-stage reduction across `SPLIT_K` FP32 partial buffers `[SPLIT_K, M_LAUNCH, N]`.
@triton.jit
def quant_splitk_reduce_kernel(
    Partials,
    Bias,
    Out,
    M,
    M_LAUNCH,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """Sum `SPLIT_K` FP32 partial tiles `[SPLIT_K, M_LAUNCH, N]`, add optional bias, and store `Out`."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask, sp = idx < (M * N), tl.arange(0, SPLIT_K)
    acc = tl.sum(
        tl.load(
            Partials + sp[:, None] * (M_LAUNCH * N) + idx[None, :],
            mask=mask[None, :],
            other=0.0,
        ),
        axis=0,
    )
    if HAS_BIAS:
        acc += tl.load(Bias + (idx % N), mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + idx, acc.to(Out.dtype.element_ty), mask=mask)


def _launch_quant_gemm_impl(
    a_tensor: torch.Tensor,
    a_scale: torch.Tensor | None,
    qweight_nk: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    epilogue_mode: int,
    is_w8a8: bool,
    tuning: GemmTuningConfig,
) -> torch.Tensor:
    """Dispatch `quant_gemm_kernel` (and Split-K reduce when `split_k > 1`) via `FastKernelLauncher`."""
    m_orig, (n, k), dev = a_tensor.shape[0], qweight_nk.shape, a_tensor.device
    n_out = (n // 2) if epilogue_mode == 2 else n
    if m_orig == 0:
        return torch.empty((0, n_out), dtype=out_dtype, device=dev)
    if a_tensor.stride(1) != 1 or not a_tensor.is_contiguous():
        a_tensor = a_tensor.contiguous()
    if a_scale is not None and a_scale.ndim == 2 and a_scale.shape[0] == 1:
        a_scale = a_scale.squeeze(0)

    # CoreX `ivcore11` Dual-SME (`use_sme=3`) requires 2D tiles with `M >= 2`.
    # Reuse the 2-row physical backing storage from `_alloc_q_and_s` via zero-copy `as_strided`
    # whenever available; fall back to stream-keyed `_get_m1_dual_sme_inputs` otherwise.
    use_m1_pad = is_w8a8 and (m_orig == 1) and ((k & 63) == 0)
    if use_m1_pad:
        assert a_scale is not None
        if (a_tensor.storage_offset() + 2 * k) <= a_tensor.untyped_storage().nbytes():
            a_run, as_run, m_launch = (
                torch.as_strided(a_tensor, (2, k), (k, 1)),
                a_scale,
                2,
            )
        else:
            a_run, as_run, m_launch = *_get_m1_dual_sme_inputs(a_tensor, a_scale), 2
    else:
        a_run, as_run, m_launch = (
            a_tensor,
            (a_scale if a_scale is not None else w_scale),
            m_orig,
        )

    m_gt_1, has_bias = m_orig > 1, bias is not None
    bias_buf, split_k = (bias if has_bias else w_scale), tuning.split_k
    grid_x = triton.cdiv(m_launch, tuning.block_m) * triton.cdiv(n_out, tuning.block_n)
    c_buf = torch.empty(
        (m_launch if split_k == 1 else m_orig, n_out), dtype=out_dtype, device=dev
    )
    target_c = (
        c_buf if split_k == 1 else _get_splitk_workspace(dev, split_k, m_launch, n_out)
    )

    dev_idx = dev.index if dev.index is not None else _cuda_get_device()
    g_key = (
        (
            dev_idx,
            a_run.dtype,
            target_c.dtype,
            n,
            k,
            tuning.block_m,
            tuning.block_n,
            tuning.block_k,
            split_k,
            tuning.group_m,
            tuning.num_warps,
            tuning.num_stages,
            is_w8a8,
            epilogue_mode,
            has_bias,
            m_gt_1,
            int_align_spec(m_launch),
        )
        if all_ptrs_aligned_16(a_run, qweight_nk, as_run, w_scale, bias_buf, target_c)
        else None
    )

    if g_key is not None and (g_entry := _GEMM_LAUNCHER.get(g_key)) is not None:
        g_entry(
            grid_x,
            split_k,
            1,
            dev_idx,
            a_run,
            qweight_nk,
            as_run,
            w_scale,
            bias_buf,
            target_c,
            m_launch,
        )
    else:
        ck = quant_gemm_kernel[(grid_x, split_k)](
            a_run,
            qweight_nk,
            as_run,
            w_scale,
            bias_buf,
            target_c,
            m_launch,
            N=n,
            K=k,
            BLOCK_M=tuning.block_m,
            BLOCK_N=tuning.block_n,
            BLOCK_K=tuning.block_k,
            SPLIT_K=split_k,
            GROUP_M=tuning.group_m,
            IS_W8A8=is_w8a8,
            EPILOGUE_MODE=epilogue_mode,
            HAS_BIAS=has_bias,
            M_GT_1=m_gt_1,
            num_warps=tuning.num_warps,
            num_stages=tuning.num_stages,
        )
        if g_key is not None:
            _GEMM_LAUNCHER.bind(g_key, ck, quant_gemm_kernel)

    if split_k > 1:
        red_blk, red_warps = (512, 2) if (m_orig * n_out <= 131072) else (1024, 4)
        grid_r = (m_orig * n_out + red_blk - 1) // red_blk
        r_key = (
            dev_idx,
            c_buf.dtype,
            n_out,
            split_k,
            red_blk,
            red_warps,
            has_bias,
            int_align_spec(m_orig),
            int_align_spec(m_launch),
        )
        if (
            all_ptrs_aligned_16(target_c, bias_buf, c_buf)
            and (r_entry := _REDUCE_LAUNCHER.get(r_key)) is not None
        ):
            r_entry(grid_r, 1, 1, dev_idx, target_c, bias_buf, c_buf, m_orig, m_launch)
        else:
            ck_r = quant_splitk_reduce_kernel[(grid_r,)](
                target_c,
                bias_buf,
                c_buf,
                m_orig,
                m_launch,
                N=n_out,
                SPLIT_K=split_k,
                BLOCK=red_blk,
                HAS_BIAS=has_bias,
                num_warps=red_warps,
                num_stages=1,
            )
            if all_ptrs_aligned_16(target_c, bias_buf, c_buf):
                _REDUCE_LAUNCHER.bind(r_key, ck_r, quant_splitk_reduce_kernel)
        return c_buf
    return c_buf[:1] if use_m1_pad else c_buf


@torch.no_grad()
def prewarm_quant_layer(
    cfg: QuantLayerConfig,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Pre-compile and bind `LibFastEntry` handles across all M-intervals of `cfg`."""
    qw = torch.zeros((cfg.shape_n, cfg.shape_k), dtype=torch.int8, device=device)
    ws = torch.ones((cfg.shape_n,), dtype=torch.float32, device=device)
    bias = (
        torch.zeros((cfg.shape_n,), dtype=dtype, device=device)
        if cfg.has_bias
        else None
    )
    nw, dtype_code = torch.ones(
        (cfg.shape_k,), dtype=dtype, device=device
    ), dtype_to_code(dtype)
    seen_m: set[int] = set()
    do_had, nsg = cfg.do_hadamard, cfg.num_scale_groups

    for ep in ((1, 2) if cfg.col_layout == "interleaved_64" else (0,)):
        for m_lo, m_hi, _ in get_interval_table(cfg, ep):
            for m_sample in (m_lo, min(m_hi, 2048)):
                if m_sample > 2048:
                    continue
                x = torch.zeros((m_sample, cfg.shape_k), dtype=dtype, device=device)
                if cfg.quant_mode == "w8a16":
                    quant_gemm_w8a16(x, qw, ws, bias)
                else:
                    if m_sample not in seen_m:
                        seen_m.add(m_sample)
                        quant_input(x, do_had, nsg)
                        if do_had:
                            quant_input(x, False, nsg)
                        rmsnorm_quant(x, nw, 1e-5, do_had, nsg)
                        fused_add_rmsnorm_quant(
                            x, torch.zeros_like(x), nw, 1e-5, do_had, nsg
                        )
                    quant_gemm_w8a8(
                        torch.zeros(
                            (m_sample, cfg.shape_k), dtype=torch.int8, device=device
                        ),
                        torch.ones((m_sample,), dtype=torch.float32, device=device),
                        qw,
                        ws,
                        bias,
                        dtype_code,
                        ep,
                    )


@register_quant_layout_resolver("iluvatar")
def _iluvatar_quant_weight_layout(
    shape_n: int, shape_k: int, quant_mode: str, has_silu_mul_epilogue: bool = False
) -> str:
    """Select `interleaved_64` layout for aligned W8A8 Gate+Up projections, else `contiguous`."""
    if (
        has_silu_mul_epilogue
        and quant_mode == "w8a8"
        and shape_n >= 128
        and (shape_n % 128 == 0)
        and (shape_k % 64 == 0)
    ):
        return "interleaved_64"
    return "contiguous"


@register_quant_gemm_w8a8("iluvatar")
def _iluvatar_gemm_w8a8(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    qweight_nk: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype_code: int,
    epilogue_mode: int,
) -> torch.Tensor:
    """Execute W8A8 INT8 SME GEMM with analytical `lookup_gemm_tuning` tile selection."""
    n, k = qweight_nk.shape
    return _launch_quant_gemm_impl(
        x_q,
        x_scale,
        qweight_nk,
        w_scale,
        bias,
        code_to_dtype(out_dtype_code),
        epilogue_mode,
        True,
        lookup_gemm_tuning(x_q.shape[0], n, k, "w8a8", epilogue_mode),
    )


@register_quant_gemm_w8a16("iluvatar")
def _iluvatar_gemm_w8a16(
    x_2d: torch.Tensor,
    qweight_nk: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Execute W8A16 GEMM, dynamically promoting to W8A8 INT8 SME when `M >= 32`.

    At small Decode batch sizes (`M < 32`), `LM-Head` is HBM weight-bandwidth-bound so
    direct W8A16 avoids activation quantization launch overhead. Once `M >= 32` (Prefill,
    Mixed Chunked-Prefill, or large-batch Decode), GEMM becomes compute-bound on `ivcore11`
    and promoting to dynamic per-token W8A8 unlocks `240 INT8 TOPS` (2x BF16 `120 TFLOPS`).
    """
    m, k = x_2d.shape
    n = qweight_nk.shape[0]
    if m >= 32 and (k % 64 == 0):
        out_q, out_s = torch.ops.flag_gems.quant_input(x_2d, False, 1)
        return _launch_quant_gemm_impl(
            out_q,
            out_s,
            qweight_nk,
            w_scale,
            bias,
            x_2d.dtype,
            0,
            True,
            lookup_gemm_tuning(m, n, k, "w8a8", 0),
        )
    return _launch_quant_gemm_impl(
        x_2d,
        None,
        qweight_nk,
        w_scale,
        bias,
        x_2d.dtype,
        0,
        False,
        lookup_gemm_tuning(m, n, k, "w8a16", 0),
    )


@register_quant_linear("iluvatar")
def iluvatar_quant_linear(
    x: torch.Tensor,
    weight: QuantWeightTensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute quantized linear projection on Iluvatar BI-V150 (`ivcore11`)."""
    cfg = weight.cfg
    orig_shape = x.shape
    single_1d = len(orig_shape) == 1
    if single_1d:
        x_2d = x.unsqueeze(0)
    elif len(orig_shape) == 2:
        x_2d = x
    else:
        x_2d = x.reshape(-1, orig_shape[-1])
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()

    if cfg.quant_mode == "w8a8":
        ep_mode = 1 if cfg.col_layout == "interleaved_64" else 0
        x_q, x_s = torch.ops.flag_gems.quant_input(x_2d, cfg.do_hadamard, 1)
        out_2d = torch.ops.flag_gems.quant_gemm_w8a8(
            x_q,
            x_s,
            weight.qweight_nk,
            weight.w_scale,
            bias,
            dtype_to_code(x_2d.dtype),
            ep_mode,
        )
    elif cfg.quant_mode == "w8a16":
        out_2d = torch.ops.flag_gems.quant_gemm_w8a16(
            x_2d, weight.qweight_nk, weight.w_scale, bias
        )
    else:
        raise ValueError(
            f"Unsupported QuantWeightTensor quant_mode: {cfg.quant_mode!r}"
        )

    if single_1d:
        return out_2d.squeeze(0)
    if len(orig_shape) == 2:
        return out_2d
    return out_2d.reshape(*orig_shape[:-1], out_2d.shape[-1])


__all__ = [
    "DTYPE_BF16",
    "DTYPE_FP16",
    "code_to_dtype",
    "dtype_to_code",
    "iluvatar_quant_linear",
    "prewarm_quant_layer",
    "quant_gemm_kernel",
    "quant_gemm_w8a16",
    "quant_gemm_w8a8",
    "quant_splitk_reduce_kernel",
    "quantize_linear_weight",
]
