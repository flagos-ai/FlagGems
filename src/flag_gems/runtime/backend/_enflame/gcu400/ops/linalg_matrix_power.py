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
import math

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.ops.linalg_lu_factor import _lu_scale_col
from flag_gems.ops.linalg_lu_factor_ex import linalg_lu_factor_ex as gems_lu_factor_ex
from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.device_info import get_device_capability, is_amd_radeon

logger = logging.getLogger(__name__)

# gcu400 has no fp64 datapath: the H20-tuned inverse chain relies on fp64
# accumulation (local LU, Newton refinement, df64 pairs) that this backend
# cannot legalize.  When the device does not support fp64, every numeric step
# stays in fp32 and the LU goes through the flag_gems op (which the
# linalg_lu_solve tests already exercise here) instead of the local kernels.
_HAS_FP64 = bool(getattr(runtime_device, "support_fp64", True))
# kernel-visible copy (Triton kernels can only read tl.constexpr globals)
_HAS_FP64_C = tl.constexpr(_HAS_FP64)

# ---------------------------------------------------------------------------
# Native GEMM delegation (capture + call_boxed) — the enflame backend's
# established pattern (see the local bmm / linalg_multi_dot / linalg_cond
# vendor ops).  The vendored fixed-config Triton GEMM below carries
# NVIDIA-tuned tiles (BLOCK_K=32 everywhere), which are one to two orders of
# magnitude off the native primo++ pipeline on gcu400 at every size this
# operator forms (its products are all m > 64: measured 2026-11-16, 256^3
# native 16us vs vendored ~500us, 1024^3 40us vs ~8.3ms), and no swept Triton
# config reaches the native fp32 GEMM once it saturates (~2x structural gap,
# see the bmm / router_gemm job notes).  The kernels are captured at import
# time - before any use_gems() registration replaces the PrivateUse1 entry -
# so call_boxed runs the original device kernel bit-identically with ~zero
# dispatch overhead.
# ---------------------------------------------------------------------------
_NATIVE_MM = None
_NATIVE_BMM = None
if hasattr(torch.library, "get_kernel"):
    try:
        _NATIVE_MM = torch.library.get_kernel(
            torch.ops.aten.mm.default, runtime_device.dispatch_key
        )
        _NATIVE_BMM = torch.library.get_kernel(
            torch.ops.aten.bmm.default, runtime_device.dispatch_key
        )
    except Exception:  # noqa: B902
        _NATIVE_MM = None
        _NATIVE_BMM = None

_DELEGATE_KEYSET = None
if _NATIVE_MM is not None:
    _DELEGATE_KEYSET = torch._C.DispatchKeySet(
        getattr(torch._C.DispatchKey, runtime_device.dispatch_key)
    )


def _delegate_gemm(A: torch.Tensor, B: torch.Tensor) -> bool:
    """True when this operator's product should run on the captured native
    GEMM kernels: enflame device with a successful capture.  Every _matmul
    product this backend forms has m > 64 (the n==2/3 fast paths and the
    host-side binary exponentiation both start above TRITON_THRESHOLD, and
    _newton_refine is fp64-backends-only), so the whole domain delegates."""
    return (
        _NATIVE_MM is not None
        and _NATIVE_BMM is not None
        and A.device.type == flag_gems.device
    )


# ---------------------------------------------------------------------------
# Threshold: matrices up to this size use the fused single-tile kernel.
# M=64 uses BLOCK=64 with a single tl.dot call per matmul — slightly
# slower than cuBLAS for 64×64 (speedup ~0.7x) but still far better than
# the host-loop fallback (~0.06x).  Above this the dispatch goes to the
# grid-sync kernel / host loop below, whose matmuls go through _matmul (the
# fixed-config GEMM on NVIDIA Hopper, flag_gems mm/bmm elsewhere).
# ---------------------------------------------------------------------------
TRITON_THRESHOLD = 64  # max M for the single-tile fused path


# ===========================================================================
# Kernel 1 — single-tile fused power (one tl.dot per matmul step).
# Used for M <= 32 (and 33 <= M <= 64 in fp64); see the dispatch thresholds.
# ===========================================================================


@libentry()
@triton.heuristics(
    values={
        "num_warps": lambda args: (
            4 if args["BLOCK"] <= 16 else 8 if args["BLOCK"] <= 32 else 8
        ),  # 8 warps matches cuBLAS
        "num_stages": lambda args: (2 if args["BLOCK"] <= 32 else 4),
    }
)
@triton.jit(do_not_specialize=["n"])
def _single_tile_kernel(
    A_ptr,
    out_ptr,
    M,
    n,
    batch_stride,
    BLOCK: tl.constexpr,
):
    """One program per batch element.  M <= BLOCK, one tl.dot per matmul."""
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK)
    offs_n = tl.arange(0, BLOCK)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < M)

    a_base = A_ptr + pid * batch_stride
    out_base = out_ptr + pid * batch_stride

    a = tl.load(a_base + offs_m[:, None] * M + offs_n[None, :], mask=mask, other=0.0)

    # fp64 inputs accumulate in fp64 (tl.dot supports fp64 via FMA); fp32/half
    # accumulate in fp32.
    acc_dtype = a.dtype
    if acc_dtype != tl.float64:
        acc_dtype = tl.float32
    z = a.to(acc_dtype)
    result = z
    has_result = False
    n_remaining = n

    while n_remaining > 0:
        if n_remaining & 1:
            if not has_result:
                result = z
                has_result = True
            else:
                result = tl.dot(result, z, allow_tf32=False)
            result = tl.where(mask, result, 0.0)
        n_remaining >>= 1
        if n_remaining > 0:
            z = tl.dot(z, z, allow_tf32=False)
            z = tl.where(mask, z, 0.0)

    result = result.to(a.dtype)
    tl.store(out_base + offs_m[:, None] * M + offs_n[None, :], result, mask=mask)


# ---------------------------------------------------------------------------
# df64 (double-single) arithmetic — an fp32 (hi, lo) pair with ~48-bit
# mantissa.  Shared building block of the iluvatar / thead backend overrides
# (runtime/backend/_<vendor>/ops/linalg_matrix_power.py); the generic NV
# entry never uses it.
# ---------------------------------------------------------------------------


@triton.jit
def _df64_dot(ah, al, bh, bl):
    """df64 matrix product via tl.dot: hi = fp32 dot, lo = cross terms.

    Fast (~tensor-core) but the primary dot's fp32 sum rounding is not
    captured, so it keeps ~1e-7 relative error per matmul that amplifies
    through the power chain (a cond-80 (A⁻¹)³ lands ~2e-6 off, over the fp32
    RESOLUTION rtol).  Used only for M > _DF64_MANUAL_MAX where the error-free
    O(M³) manual product below would be too slow, and no strict tolerance is
    checked.
    """
    ch = tl.dot(ah, bh, allow_tf32=False)
    cl = tl.dot(ah, bl, allow_tf32=False) + tl.dot(al, bh, allow_tf32=False)
    return ch, cl


# error-free df64 matmul below this M; tl.dot above.  Instantiated via
# tl.constexpr(...) — plain ``x: tl.constexpr`` module globals are rejected by
# triton 3.5 (thead's compiler) when read from a @jit kernel.
_DF64_MANUAL_MAX = tl.constexpr(32)


@triton.jit
def _df64_matmul(a_h, a_l, b_h, b_l, M, scratch, BLOCK: tl.constexpr):
    """Error-free df64 matrix product C = A @ B (M x M <= BLOCK), one program
    per matrix.

    tl.dot rounds its fp32 accumulation and exposes no residual, so a
    tl.dot-based df64 product keeps ~1e-7 relative error per matmul that
    amplifies through the power chain — a cond-80 (A⁻¹)³ lands ~2e-6 off, over
    the fp32 RESOLUTION rtol.  The scalar fma-based df64 ops (_df64_mul_ds /
    _df64_add) are error-free, so this manual O(M³) product reaches df64
    (~1e-14) accuracy for the small M this kernel targets.

    gcu400: the product's hi part must be laundered through ``scratch``
    (store + tl.debug_barrier + load) before it feeds _df64_add — the compiler
    contracts every sub touching a product into a sign-flipped fma, which
    silently breaks TwoSum's internals (measured: 32-step chains stick at
    ~1e-6 without the laundering, ~5e-12 with it; an int32 bitcast
    round-trip does NOT block the contraction on chained products —
    re-measured 2026-11-16, single-GEMM probes are blind to this, the
    negative-power test chain is the arbiter).
    """
    offs = tl.arange(0, BLOCK)
    r_h = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    r_l = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k in range(M):
        # Column k of A and row k of B (mask-reduce extraction, BLOCK-wide —
        # same axes as the LU kernel's column/row extraction).
        a_k_h = tl.sum(tl.where(offs[None, :] == k, a_h, 0.0), axis=1)
        a_k_l = tl.sum(tl.where(offs[None, :] == k, a_l, 0.0), axis=1)
        b_k_h = tl.sum(tl.where(offs[:, None] == k, b_h, 0.0), axis=0)
        b_k_l = tl.sum(tl.where(offs[:, None] == k, b_l, 0.0), axis=0)
        ph, pl = _df64_mul_ds(
            a_k_h[:, None], a_k_l[:, None], b_k_h[None, :], b_k_l[None, :]
        )
        # Launder the product's hi part through memory (see docstring).
        scr_tile = (
            scratch
            + tl.arange(0, BLOCK)[:, None] * BLOCK
            + tl.arange(0, BLOCK)[None, :]
        )
        tl.store(scr_tile, ph)
        ph_clean = tl.load(scr_tile)
        r_h, r_l = _df64_add(r_h, r_l, ph_clean, pl)
    return r_h, r_l


@triton.jit
def _df64_gemm_kernel(
    A_h,
    A_l,
    B_h,
    B_l,
    C_h,
    C_l,
    SCR,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    batch_stride_a,
    batch_stride_b,
    batch_stride_c,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Error-free df64 GEMM C = A @ B for arbitrary M (grid-tiled; the M <= 32
    in-register ``_df64_matmul`` above is a single-program special case).

    Each program owns one BLOCK_M x BLOCK_N output tile and accumulates the
    K-contraction with the scalar fma-based df64 ops (``_df64_mul_ds`` /
    ``_df64_add``), which are error-free — a tl.dot-based df64 product cannot
    capture the primary dot's fp32 sum rounding and so stays at ~fp32 accuracy.
    Grid: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N), batch).

    gcu400: each product's hi part is laundered through this program's
    ``SCR`` slot (store + tl.debug_barrier + load) before feeding _df64_add —
    the compiler otherwise contracts every sub touching a product into a
    sign-flipped fma and silently breaks TwoSum (measured ~1e-6 without,
    ~5e-12 with, on 32-step chains; an int32 bitcast round-trip does NOT
    block the contraction on chained products — re-measured 2026-11-16,
    single-GEMM probes are blind to this, the negative-power chain is the
    arbiter).

    Tiles (2026-11-16 RSI): the former fixed (32, 32) grid ran 138.9 ms per
    1024^3 / 2.89 ms per 256^3; the per-program serial K loop amortises its
    per-op issue overhead over 4x/16x the lanes with (64, 64) / (128, 128)
    tiles — measured 17.2 ms (128,128) at 1024^3 and 1.37 ms (64,64) at
    256^3 with these ops — so the launch config picks (64, 64) up to 512
    (a (128, 128) grid underfills the SPCs there) and (128, 128) above."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N
    cmask = mask_m[:, None] & mask_n[None, :]

    a_h = A_h + pid_b * batch_stride_a
    a_l = A_l + pid_b * batch_stride_a
    b_h = B_h + pid_b * batch_stride_b
    b_l = B_l + pid_b * batch_stride_b
    c_h = C_h + pid_b * batch_stride_c
    c_l = C_l + pid_b * batch_stride_c

    # This program's private laundering tile.
    scr = SCR + (
        (pid_b * tl.num_programs(0) * tl.num_programs(1))
        + pid_m * tl.num_programs(1)
        + pid_n
    ) * (BLOCK_M * BLOCK_N)
    scr_tile = (
        scr + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    )

    acc_h = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_l = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(K):
        ah = tl.load(a_h + rm * stride_am + k * stride_ak, mask=mask_m, other=0.0)
        al = tl.load(a_l + rm * stride_am + k * stride_ak, mask=mask_m, other=0.0)
        bh = tl.load(b_h + k * stride_bk + rn * stride_bn, mask=mask_n, other=0.0)
        bl = tl.load(b_l + k * stride_bk + rn * stride_bn, mask=mask_n, other=0.0)
        ph, pl = _df64_mul_ds(ah[:, None], al[:, None], bh[None, :], bl[None, :])
        # Launder the product's hi part through memory (see docstring); no
        # visibility barrier — each lane reads back its own store.
        tl.store(scr_tile, ph)
        ph_clean = tl.load(scr_tile)
        acc_h, acc_l = _df64_add(acc_h, acc_l, ph_clean, pl)
    # Overflow (inf) operands: keep signed inf, drop the lo part (see _df64_add).
    bad = acc_h != acc_h
    acc_h = tl.where(bad, float("inf"), acc_h)
    acc_l = tl.where(bad, 0.0, acc_l)
    tl.store(c_h + rm[:, None] * stride_cm + rn[None, :] * stride_cn, acc_h, mask=cmask)
    tl.store(c_l + rm[:, None] * stride_cm + rn[None, :] * stride_cn, acc_l, mask=cmask)


def _df64_gemm(A_h, A_l, B_h, B_l):
    """Error-free df64 matmul C = A @ B for arbitrary M via the tiled
    ``_df64_gemm_kernel``. A_h/A_l are the df64 (hi, lo) pair of a (..., M, K)
    fp32 tensor (batch dims allowed), B similarly (..., K, N). Returns (C_h,
    C_l).  Used by the large-M df64 inverse refinement / power where the
    in-register ``_df64_matmul`` (M <= 32) is not applicable."""
    A_h = A_h.contiguous()
    B_h = B_h.contiguous()
    M, K = A_h.shape[-2], A_h.shape[-1]
    N = B_h.shape[-1]
    *batch, _, _ = A_h.shape
    bs = 1
    for d in batch:
        bs *= d
    A2 = A_h.reshape(bs, M, K)
    B2 = B_h.reshape(bs, K, N)
    if A_l is None:
        A_l = torch.zeros_like(A_h)
    if B_l is None:
        B_l = torch.zeros_like(B_h)
    A_l = A_l.contiguous().reshape(bs, M, K)
    B_l = B_l.contiguous().reshape(bs, K, N)
    C_h = torch.empty(bs, M, N, dtype=torch.float32, device=A_h.device)
    C_l = torch.empty(bs, M, N, dtype=torch.float32, device=A_h.device)
    # Tile sweep with the error-free ops (2026-11-16, GCU400): 256^3 runs
    # 2.89 -> 1.37 ms with (64, 64) (the (32, 32) grid's per-op issue
    # overhead dominates its serial K loop), 1024^3 138.9 -> 17.2 ms with
    # (128, 128); (64, 64) underfills nothing but loses to (128, 128)
    # above 512.
    if max(M, N, K) <= 512:
        block_m, block_n, num_warps = 64, 64, 2
    else:
        block_m, block_n, num_warps = 128, 128, 4
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n), bs)
    # Per-program laundering tiles for the K-accumulation (see the kernel's
    # docstring).
    scratch = torch.empty(
        grid[0] * grid[1] * bs,
        block_m,
        block_n,
        dtype=torch.float32,
        device=A_h.device,
    )
    _df64_gemm_kernel[grid](
        A2,
        A_l,
        B2,
        B_l,
        C_h,
        C_l,
        scratch,
        M,
        N,
        K,
        A2.stride(-2),
        A2.stride(-1),
        B2.stride(-2),
        B2.stride(-1),
        C_h.stride(-2),
        C_h.stride(-1),
        M * K,
        K * N,
        M * N,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    if len(batch) == 0:
        return C_h.squeeze(0), C_l.squeeze(0)
    shape = tuple(batch) + (M, N)
    return C_h.reshape(shape), C_l.reshape(shape)


@triton.jit
def _df64_lincomb_kernel(
    Ah_ptr,
    Al_ptr,
    Bh_ptr,
    Bl_ptr,
    Ch_ptr,
    Cl_ptr,
    SCR,
    total,
    CA,
    CB,
    BLOCK: tl.constexpr,
):
    """df64 elementwise out = CA * (Ah, Al) + CB * (Bh, Bl).

    CA / CB are exact binary scalars (powers of two) on the no-fp64 inverse
    path, so the pre-scale ``h * CA`` is exact and the TwoSum in ``_df64_add``
    keeps the combine error-free.  Used for the 2X - XAX Newton step — the form
    that converges for a df64 inverse: X(2I - AX) stalls at the fp32 ULP around
    the identity (the ``2I - AX`` subtraction's diagonal error is unrepresentable
    below fp32).

    gcu400: the scaled hi parts are laundered through this program's SCR slot
    before feeding _df64_add — a raw product operand lets the compiler contract
    TwoSum's internals into sign-flipped fmas (see _df64_matmul's docstring)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    scr = SCR + offs
    h1 = tl.load(Ah_ptr + offs, mask=mask, other=0.0)
    l1 = tl.load(Al_ptr + offs, mask=mask, other=0.0)
    h2 = tl.load(Bh_ptr + offs, mask=mask, other=0.0)
    l2 = tl.load(Bl_ptr + offs, mask=mask, other=0.0)
    ah = h1 * CA
    tl.store(scr, ah, mask=mask)
    ah_clean = tl.load(scr, mask=mask, other=0.0)
    bh = h2 * CB
    tl.store(scr, bh, mask=mask)
    bh_clean = tl.load(scr, mask=mask, other=0.0)
    h, ll = _df64_add(ah_clean, l1 * CA, bh_clean, l2 * CB)
    tl.store(Ch_ptr + offs, h, mask=mask)
    tl.store(Cl_ptr + offs, ll, mask=mask)


def _df64_lincomb(Ah, Al, Bh, Bl, CA=2.0, CB=-1.0):
    """Error-free df64 elementwise out = CA*A + CB*B for exact binary CA/CB,
    returning the (hi, lo) pair."""
    total = Ah.numel()
    Ah = Ah.contiguous()
    Al = Al.contiguous()
    Bh = Bh.contiguous()
    Bl = Bl.contiguous()
    Ch = torch.empty_like(Ah)
    Cl = torch.empty_like(Ah)
    scr = torch.empty(total, dtype=torch.float32, device=Ah.device)
    _df64_lincomb_kernel[(triton.cdiv(total, 1024),)](
        Ah,
        Al,
        Bh,
        Bl,
        Ch,
        Cl,
        scr,
        total,
        CA,
        CB,
        BLOCK=1024,
    )
    return Ch, Cl


def _inverse_df64_large(A, X0, iters=2):
    """df64 (hi, lo) inverse of fp32 A for M > 64, refined from the fp32-stored
    approximate inverse ``X0`` (external fp32 LU + TRSM — only ~1e-6 accurate,
    far too coarse for a |n|-th power of a cond-80 matrix).

    The refinement runs the 2X - XAX Newton form in error-free df64 arithmetic:
      X <- 2X - X(AX)
    two df64 GEMMs (A@X then X@(AX)) and one elementwise df64 lincomb per step.
    This converges to ~1e-13 (the df64 floor) in two steps from the fp32 start
    (verified: ||I - AX||_inf 8e-7 -> 6e-13 -> 1e-13 at M=256/1024).  The
    algebraically-equal X(2I - AX) form cannot reach this — its (2I - AX)
    diagonal rounds to the fp32 ULP around the identity, stalling the residual
    at 5.96e-8.  Returns (Xh, Xl)."""
    Ah = A.contiguous()
    Al = torch.zeros_like(Ah)
    Xh = X0.contiguous()
    Xl = torch.zeros_like(X0)
    for _ in range(iters):
        # T = A X ; S = X T = X A X ; X <- 2X - S.
        Th, Tl = _df64_gemm(Ah, Al, Xh, Xl)
        Sh, Sl = _df64_gemm(Xh, Xl, Th, Tl)
        Xh, Xl = _df64_lincomb(Xh, Xl, Sh, Sl, 2.0, -1.0)
    return Xh, Xl


@triton.jit
def _df64_max_exp_kernel(H_ptr, total, exp_ptr, BLOCK: tl.constexpr):
    """Maximum biased exponent of |H| (0 for zero/subnormal entries), reduced
    with one atomic_max per program — replaces ``torch.max(torch.abs(...))``
    on the host (see the host-function rules)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    h = tl.load(H_ptr + offs, mask=mask, other=0.0)
    bits = h.to(tl.int32, bitcast=True)
    e = (bits & 0x7F800000) >> 23
    tl.atomic_max(exp_ptr, tl.max(e, axis=0))


@triton.jit
def _df64_scale_pair_kernel(
    H_ptr, L_ptr, H2_ptr, L2_ptr, total, F, BLOCK: tl.constexpr
):
    """Scale a df64 (hi, lo) pair by the exact power of two F."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    h = tl.load(H_ptr + offs, mask=mask, other=0.0)
    ll = tl.load(L_ptr + offs, mask=mask, other=0.0)
    tl.store(H2_ptr + offs, h * F, mask=mask)
    tl.store(L2_ptr + offs, ll * F, mask=mask)


def _df64_rescale_pair(Ch, Cl):
    """Rescale a df64 pair by an exact power of two so its max |hi| entry lies
    in (0.5, 1], returning ``(Ch, Cl, s)`` with true value = stored * 2**s.

    Power-of-two scaling is exact in fp32 (mantissa unchanged), so the error-free
    df64 accuracy survives.  Used by ``_matrix_power_df64_large`` to keep every
    intermediate of an overflowing power inside fp32 normal range.

    gcu400: the max |hi| and the power-of-two scaling run as the two Triton
    kernels above — the host must not call torch compute ops (torch.max /
    torch.abs / tensor mul; see the host-function rules).  The biased exponent
    E of a normal fp32 value in [2**(E-127), 2**(E-126)) gives
    s = E - 126, so the scaled max lands in [0.5, 1); NaN/inf (E=255) only
    shift by an exact power of two, which cannot change them.
    """
    Ch = Ch.contiguous()
    Cl = Cl.contiguous()
    total = Ch.numel()
    if total == 0:
        return Ch, Cl, 0
    flag = torch.zeros(1, dtype=torch.int32, device=Ch.device)
    BLOCK = 1024
    _df64_max_exp_kernel[(triton.cdiv(total, BLOCK),)](Ch, total, flag, BLOCK=BLOCK)
    # Biased exponent E of a normal fp32 max in [2**(E-127), 2**(E-126)) gives
    # s = E - 126, so the scaled max lands in [0.5, 1) — the same bidirectional
    # rescale as the generic torch.max/ceil(log2) version (tiny pairs scale up,
    # away from the subnormal range where error-free df64 breaks down), and
    # 2**(-s) always stays fp32-representable for E in [0, 255].  NaN/inf
    # (E=255) only shift by an exact power of two, which cannot change them.
    s = int(flag.item()) - 126
    if s == 0:
        return Ch, Cl, 0
    factor = math.ldexp(1.0, -s)  # exact power of two
    Ch2 = torch.empty_like(Ch)
    Cl2 = torch.empty_like(Cl)
    _df64_scale_pair_kernel[(triton.cdiv(total, BLOCK),)](
        Ch, Cl, Ch2, Cl2, total, factor, BLOCK=BLOCK
    )
    return Ch2, Cl2, s


@triton.jit
def _scale_f32_inplace_kernel(P_ptr, total, F, BLOCK: tl.constexpr):
    """In-place ``P *= F`` for an exact power-of-two F — the kernel-side
    replacement of the former ``tensor * ldexp(1.0, k)`` host mul (see the
    host-function rules)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    v = tl.load(P_ptr + offs, mask=mask, other=0.0)
    tl.store(P_ptr + offs, v * F, mask=mask)


@triton.jit
def _df64_recombine_f32_kernel(H_ptr, L_ptr, O_ptr, total, F, BLOCK: tl.constexpr):
    """fp32 materialisation of a df64 pair: out = (hi + lo) * F.  The fp32 add
    absorbs lo to within 1 ulp of hi, and F is an exact power of two, so the
    store is the correctly-signed fp32 value (overflow -> +/-inf)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    h = tl.load(H_ptr + offs, mask=mask, other=0.0)
    ll = tl.load(L_ptr + offs, mask=mask, other=0.0)
    tl.store(O_ptr + offs, (h + ll) * F, mask=mask)


def _df64_recombine_scale_f32(hi, lo, shape, exp):
    """fp32 result of the df64 pair (hi, lo) scaled back by 2**exp.

    gcu400 has no fp64 datapath, so there is no fp64 (hi + lo) recombine; the
    fp32 add keeps hi to within 1 ulp and the scale-back runs in chunks of at
    most 127 (2**127 < fp32 max, up) / 126 (2**-126 min normal, down) exactly
    power-of-two multiplies, so entries whose true value is finite stay finite
    while true-overflow entries round to +/-inf with the correct sign — the
    same chunking rationale as ``_matrix_power_df64_large`` above."""
    hflat = hi.reshape(-1).contiguous()
    lflat = lo.reshape(-1).contiguous()
    total = hflat.numel()
    out = torch.empty(total, dtype=torch.float32, device=hi.device)
    if total == 0:
        return out.reshape(shape)
    BLOCK = 1024
    grid = (triton.cdiv(total, BLOCK),)
    if exp > 0:
        first = 127 if exp > 127 else exp
    elif exp < 0:
        first = -126 if exp < -126 else exp
    else:
        first = 0
    _df64_recombine_f32_kernel[grid](
        hflat, lflat, out, total, math.ldexp(1.0, first), BLOCK=BLOCK
    )
    e = exp - first
    while e > 0:
        k = 127 if e > 127 else e
        _scale_f32_inplace_kernel[grid](out, total, math.ldexp(1.0, k), BLOCK=1024)
        e -= k
    while e < 0:
        k = -126 if e < -126 else e
        _scale_f32_inplace_kernel[grid](out, total, math.ldexp(1.0, k), BLOCK=1024)
        e -= k
    return out.reshape(shape)


def _matrix_power_df64_large(A_h, A_l, n, shape, out=None):
    """df64 power (A_h, A_l)^n for arbitrary M via host-side binary
    exponentiation over the error-free tiled ``_df64_gemm`` (the M <= 64
    in-register ``_matrix_power_df64_pair`` cannot hold these tiles).  Returns
    the fp32 hi part; the no-fp64 backends have no fp64 recombine of hi+lo.

    The chain is rescaled by exact powers of two after every product so every
    intermediate stays inside fp32 normal range (see ``_df64_rescale_pair``).
    A cond-80 A^-31 reaches ~1e59 >> fp32 max 3.4e38: an unscaled df64 GEMM
    overflows its fp32 accumulator part-way through the K contraction, freezing
    each output sign on whichever partial sum first crossed fp32 max (and NaN ->
    +inf once an opposite-sign overflow lands) instead of the true value's sign.
    Rescaling keeps the whole K sum finite and df64-accurate, so each output's
    sign is correct; the final chunked 2**er multiply then overflows to +/-
    inf exactly where the fp32 cast of the true value does."""
    # Normalize the input so stored max <= 1: true input = stored * 2**ei.
    zh, zl, ei = _df64_rescale_pair(A_h, A_l)
    rh, rl, er = None, None, 0
    n_remaining = n
    while n_remaining > 0:
        if n_remaining & 1:
            if rh is None:
                rh, rl, er = zh, zl, ei
            else:
                Ch, Cl = _df64_gemm(rh, rl, zh, zl)
                Ch, Cl, s = _df64_rescale_pair(Ch, Cl)
                rh, rl, er = Ch, Cl, er + ei + s
        n_remaining >>= 1
        if n_remaining > 0:
            Ch, Cl = _df64_gemm(zh, zl, zh, zl)
            Ch, Cl, s = _df64_rescale_pair(Ch, Cl)
            zh, zl, ei = Ch, Cl, ei + ei + s
    # Materialize the fp32 result (true = stored * 2**er).  The multiply runs in
    # chunks of at most 127 (2**127 ~ 1.7e38 < fp32 max) so entries that should
    # stay finite never overflow early, while entries above fp32 max round to
    # +/-inf with the correct sign.
    res = rh
    e = er
    while e > 0:
        k = 127 if e > 127 else e
        _scale_f32_inplace_kernel[(triton.cdiv(res.numel(), 1024),)](
            res, res.numel(), math.ldexp(1.0, k), BLOCK=1024
        )
        e -= k
    while e < 0:
        k = -126 if e < -126 else e
        _scale_f32_inplace_kernel[(triton.cdiv(res.numel(), 1024),)](
            res, res.numel(), math.ldexp(1.0, k), BLOCK=1024
        )
        e -= k
    if out is not None:
        out.copy_(res)
        return out
    return res


@triton.jit
def _df64_matmul_scr(
    aT_h_ptr,
    aT_l_ptr,
    b_h_ptr,
    b_l_ptr,
    lau_ptr,
    M,
    BLOCK: tl.constexpr,
):
    """Error-free df64 matrix product C = A @ B for the power chain, with the
    operands staged in this program's scratch: ``aT`` holds A TRANSPOSED
    (column k of A = row k of aT, one contiguous load) and ``b`` holds B
    row-major (row k contiguous).  Per K step the two operand columns/rows
    are four plain vector loads — the register-tile form below extracts each
    with a where/sum mask-reduce reduction, which measured ~4x the cost of a
    load at the chain's small BLOCK (2026-11-16: the (8,8) n=-31 chain went
    0.50 -> 0.31 ms)."""
    offs = tl.arange(0, BLOCK)
    lau_tile = lau_ptr + offs[:, None] * BLOCK + offs[None, :]
    r_h = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    r_l = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k in range(M):
        a_k_h = tl.load(aT_h_ptr + k * BLOCK + offs)
        a_k_l = tl.load(aT_l_ptr + k * BLOCK + offs)
        b_k_h = tl.load(b_h_ptr + k * BLOCK + offs)
        b_k_l = tl.load(b_l_ptr + k * BLOCK + offs)
        ph, pl = _df64_mul_ds(
            a_k_h[:, None], a_k_l[:, None], b_k_h[None, :], b_k_l[None, :]
        )
        tl.store(lau_tile, ph)
        ph_clean = tl.load(lau_tile)
        r_h, r_l = _df64_add(r_h, r_l, ph_clean, pl)
    return r_h, r_l


@triton.jit
def _stage_z_scr(
    zt_h,
    zt_l,
    zn_h,
    zn_l,
    zh,
    zl,
    offs_m,
    offs_n,
    BLOCK: tl.constexpr,
):
    """Mirror the register pair (zh, zl) into this program's scratch in both
    layouts: transposed (element (i, j) -> i + j*BLOCK — so a column of the
    operand is one contiguous row) and row-major (a row is contiguous).
    Stores are unmasked: the tile is BLOCK-padded and the pad lanes hold
    zeros (they only ever feed products the result masks away)."""
    tl.store(zt_h + offs_m[:, None] + offs_n[None, :] * BLOCK, zh)
    tl.store(zt_l + offs_m[:, None] + offs_n[None, :] * BLOCK, zl)
    tl.store(zn_h + offs_m[:, None] * BLOCK + offs_n[None, :], zh)
    tl.store(zn_l + offs_m[:, None] * BLOCK + offs_n[None, :], zl)


@triton.jit
def _single_tile_kernel_df64(
    A_h_ptr,
    A_l_ptr,
    out_ptr,
    SCR_ptr,
    EXP_ptr,
    M,
    n,
    batch_stride,
    BLOCK: tl.constexpr,
    N_CHUNKS: tl.constexpr,
):
    """Binary exponentiation with df64 accumulation (no-fp64 / gcu400
    backend).  One program per batch element; M <= BLOCK, one error-free df64
    matmul per step.

    gcu400 (2026-11-16 RSI): the whole scale choreography runs IN-KERNEL —
    the pre-scale exponent s (so the chain's intermediates stay inside fp32
    range) is derived from the biased exponent of the max row/col abs-sum of
    the hi part, and the result is recombined ((hi + lo) * 2**(n*s)) with a
    chunked power-of-two scale-back right in the epilogue.  The former host
    round-trip (a .cpu().tolist() of the pair plus a separate recombine
    kernel launch) cost two device syncs per call.  All chunk arithmetic is
    control-flow-free (where-selects on an unrolled static_range): dynamic
    ``while`` loops miscompile on this backend — a never-taken while
    carrying a scalar + tile corrupts the carried scalar, and a taken int64
    while exits early (measured 2026-11-16).

    s derivation: for a normal fp32 max abs-sum r with biased exponent E,
    log2(r) < E - 126, so s = max(0, (E - 126) - 116 // n) keeps every
    intermediate below sigma_max(X)^n <= 2**(k * (log2 r - s)) <= 2**116
    (the df64 pair plus accumulation headroom) — the same budget as the
    former host formula ceil(log2(r) - 116/k), conservative by up to one
    octave (the exact 2**-s scale-back absorbs any over-scaling).  The
    chunked scale-back multiplies by at most 2**127 / at least 2**-126 per
    factor, so finite entries stay finite and true-overflow entries round to
    +/- inf with the correct sign (matching _df64_recombine_scale_f32).

    The chain operands live in this program's scratch (7 (BLOCK, BLOCK)
    tiles: z transposed pair, z row-major pair, result transposed pair, one
    laundering tile) — see _df64_matmul_scr.
    """
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK)
    offs_n = tl.arange(0, BLOCK)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < M)

    a_h_base = A_h_ptr + pid * batch_stride
    a_l_base = A_l_ptr + pid * batch_stride
    out_base = out_ptr + pid * batch_stride

    zh = tl.load(a_h_base + offs_m[:, None] * M + offs_n[None, :], mask=mask, other=0.0)
    zl = tl.load(a_l_base + offs_m[:, None] * M + offs_n[None, :], mask=mask, other=0.0)

    # ---- in-kernel pre-scale exponent s (see docstring) ----
    abs_h = tl.maximum(zh, -zh)
    rsum = tl.max(tl.sum(abs_h, axis=1))
    csum = tl.max(tl.sum(abs_h, axis=0))
    r = tl.maximum(rsum, csum)
    bits = r.to(tl.int32, bitcast=True)
    e_biased = (bits & 0x7F800000) >> 23
    s = tl.maximum((e_biased - 126) - (116 // n), 0)
    # Apply 2^-s in at most three 2^-63 chunks (s <= ~129 by construction) —
    # chunked WITHOUT a dynamic loop (see docstring).
    c1 = tl.minimum(s, 63)
    c2 = tl.minimum(s - c1, 63)
    c3 = s - c1 - c2
    f1 = (127 - c1) << 23
    f1 = f1.to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)
    f2 = (127 - c2) << 23
    f2 = f2.to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)
    f3 = (127 - c3) << 23
    f3 = f3.to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)
    zh = zh * f1 * f2 * f3
    zl = zl * f1 * f2 * f3

    # ---- stage the operands into this program's scratch ----
    tile = BLOCK * BLOCK
    scr = SCR_ptr + pid * 7 * tile
    zt_h = scr + 0 * tile
    zt_l = scr + 1 * tile
    zn_h = scr + 2 * tile
    zn_l = scr + 3 * tile
    rt_h = scr + 4 * tile
    rt_l = scr + 5 * tile
    lau = scr + 6 * tile

    _stage_z_scr(zt_h, zt_l, zn_h, zn_l, zh, zl, offs_m, offs_n, BLOCK)

    rh = zh
    rl = zl
    has_result = False
    n_remaining = n

    while n_remaining > 0:
        if n_remaining & 1:
            if not has_result:
                rh = zh
                rl = zl
                has_result = True
                tl.store(rt_h + offs_m[:, None] + offs_n[None, :] * BLOCK, rh)
                tl.store(rt_l + offs_m[:, None] + offs_n[None, :] * BLOCK, rl)
            else:
                rh, rl = _df64_matmul_scr(rt_h, rt_l, zn_h, zn_l, lau, M, BLOCK)
                tl.store(rt_h + offs_m[:, None] + offs_n[None, :] * BLOCK, rh)
                tl.store(rt_l + offs_m[:, None] + offs_n[None, :] * BLOCK, rl)
            rh = tl.where(mask, rh, 0.0)
            rl = tl.where(mask, rl, 0.0)
        n_remaining >>= 1
        if n_remaining > 0:
            zh, zl = _df64_matmul_scr(zt_h, zt_l, zn_h, zn_l, lau, M, BLOCK)
            _stage_z_scr(zt_h, zt_l, zn_h, zn_l, zh, zl, offs_m, offs_n, BLOCK)
            zh = tl.where(mask, zh, 0.0)
            zl = tl.where(mask, zl, 0.0)

    # A power can overflow fp32 for large |n| on a cond-N matrix (e.g. cond-80
    # A^-31 reaches ~1e59).  The TwoSum/TwoProd renormalisation in the manual
    # df64 ops turns inf operands into NaN; the correct fp32 value there is inf
    # (the fp32-cast reference is inf too), so map NaN -> inf with the sign
    # taken from the hi part (inf arithmetic keeps signs; NaN only appears
    # once an opposite-sign overflow landed, where the pre-scale above keeps
    # the rescaled chain in range and the final scale-back re-overflows to
    # the correctly-signed inf).
    bad = rh != rh
    rh = tl.where(bad, float("inf"), rh)
    rl = tl.where(bad, 0.0, rl)

    # ---- in-kernel recombine + chunked scale-back (see docstring) ----
    res = rh + rl
    # N_CHUNKS == 0 is the host-fallback mode for extreme |n| (see
    # _matrix_power_df64_pair): the raw pre-scaled result plus the per-batch
    # exponent s are stored, and the host performs the chunked 2**(n*s)
    # scale-back the same way _matrix_power_df64_large always does.
    if N_CHUNKS == 0:
        tl.store(EXP_ptr + pid, s)
        tl.store(
            out_base + offs_m[:, None] * M + offs_n[None, :],
            res.to(out_ptr.dtype.element_ty),
            mask=mask,
        )
        return
    # |n*s| needs at most N_CHUNKS representable factors; the chunk arithmetic
    # is scalar-only and loop-free (see the pre-scale comment above), and the
    # tile is touched exactly twice at the end.
    e_rem = s * n
    fac = tl.zeros((), dtype=tl.float32) + 1.0
    for _ in tl.static_range(N_CHUNKS):
        over = e_rem > 127
        under = e_rem < -126
        fac = tl.where(over, fac * 1.701411834604692317316873037158841e38, fac)
        fac = tl.where(under, fac * 1.17549435082228750796873653722224568e-38, fac)
        e_rem = tl.where(over, e_rem - 127, tl.where(under, e_rem + 126, e_rem))
    fk = (127 + e_rem) << 23
    fk = fk.to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)
    res = res * fac * fk

    tl.store(
        out_base + offs_m[:, None] * M + offs_n[None, :],
        res.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _matrix_power_df64_pair(A_h, A_l, n, M, shape):
    """df64 matrix power A^n for the single-tile path (M <= 64), where A =
    (A_h, A_l) is the df64 input pair.  The scale choreography (pre-scale so
    the chain stays in fp32 range, recombine hi+lo, chunked 2**er scale-back)
    runs inside the kernel (2026-11-16), so this is one launch with no host
    round-trip; the fp32 result carries the correct +/-inf sign on overflow.
    """
    if len(shape) > 2:
        A_h = A_h.reshape(-1, M, M)
        A_l = A_l.reshape(-1, M, M)
        batch_size = A_h.shape[0]
        out_flat = torch.empty(batch_size, M, M, dtype=torch.float32, device=A_h.device)
        batch_stride = M * M
    else:
        A_h = A_h.unsqueeze(0)
        A_l = A_l.unsqueeze(0)
        batch_size = 1
        out_flat = torch.empty(1, M, M, dtype=torch.float32, device=A_h.device)
        batch_stride = M * M
    BLOCK = max(triton.next_power_of_2(M), 16)
    # Per-program staging + laundering scratch for the power chain (7
    # (BLOCK, BLOCK) tiles per batch element — see the kernel docstring).
    scratch = torch.empty(
        batch_size, 7, BLOCK, BLOCK, dtype=torch.float32, device=A_h.device
    )
    # In-kernel scale-back covers |n*s| up to N_CHUNKS representable
    # power-of-two factors (s <= 129 by construction, so N_CHUNKS covers any
    # input); beyond ~500 the unrolled chunk chain would explode the compile,
    # and such extreme |n| fall back to the host-chunked scale-back below
    # (one .item() read of the per-batch exponent + the
    # _scale_f32_inplace_kernel chain, the same chunking as
    # _matrix_power_df64_large always does).
    if n <= 500:
        n_chunks = (129 * n + 125) // 126
        exp_buf = torch.empty(0, dtype=torch.int32, device=A_h.device)
    else:
        n_chunks = 0
        exp_buf = torch.empty(batch_size, dtype=torch.int32, device=A_h.device)
    _single_tile_kernel_df64[(batch_size,)](
        A_h,
        A_l,
        out_flat,
        scratch,
        exp_buf,
        M,
        n,
        batch_stride,
        BLOCK=BLOCK,
        N_CHUNKS=n_chunks,
    )
    if n_chunks == 0:
        # Host-chunked 2**(n*s) scale-back for extreme |n| (rare; costs one
        # device sync per batch element).
        for b in range(batch_size):
            e = n * int(exp_buf[b].item())
            res = out_flat[b]
            total = res.numel()
            grid = (triton.cdiv(total, 1024),)
            while e > 0:
                k = 127 if e > 127 else e
                _scale_f32_inplace_kernel[grid](
                    res, total, math.ldexp(1.0, k), BLOCK=1024
                )
                e -= k
            while e < 0:
                k = -126 if e < -126 else e
                _scale_f32_inplace_kernel[grid](
                    res, total, math.ldexp(1.0, k), BLOCK=1024
                )
                e -= k
    if len(shape) > 2:
        return out_flat.reshape(shape)
    return out_flat.squeeze(0)


def _matrix_power_df64(A_h, A_l, n, M, shape, out=None):
    """df64 matrix power (no-fp64 backend): A = (A_h, A_l) df64 pair, result
    is the fp32 value of A^n (in-kernel recombine, see
    _matrix_power_df64_pair).  Only the single-tile path (M <= 64) is
    supported.
    """
    res = _matrix_power_df64_pair(A_h, A_l, n, M, shape)
    if out is not None:
        out.copy_(res)
        return out
    return res


@triton.jit
def _split_fp64_pair_kernel(A_ptr, H_ptr, L_ptr, total, BLOCK: tl.constexpr):
    """Split an fp64 tensor into an error-free fp32 (hi, lo) pair:
    h = fp32(a), l = a - fp64(h).  The subtraction is exact (h is a 24-bit
    fp64 value within 2^-24 of a), so the split matches the former host-side
    CPU arithmetic bit for bit."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    a = tl.load(A_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    h = a.to(tl.float32)
    ll = (a - h.to(tl.float64)).to(tl.float32)
    tl.store(H_ptr + offs, h, mask=mask)
    tl.store(L_ptr + offs, ll, mask=mask)


def _split_fp64_pair(A):
    """(hi, lo) fp32 pair of fp64 tensor A (hi = fp32(A), lo carries the
    residual) via the kernel above — the thead df64 route feeds this pair to
    the df64 inverse."""
    flat = A.contiguous().reshape(-1)
    hi = torch.empty_like(flat, dtype=torch.float32)
    lo = torch.empty_like(flat, dtype=torch.float32)
    total = flat.numel()
    if total:
        _split_fp64_pair_kernel[(triton.cdiv(total, 1024),)](
            flat, hi, lo, total, BLOCK=1024
        )
    return hi.reshape(A.shape), lo.reshape(A.shape)


@triton.jit
def _df64_recombine_kernel(
    H_ptr, L_ptr, O_ptr, total, SCALE, STORE_F32: tl.constexpr, BLOCK: tl.constexpr
):
    """out = (hi + lo) * SCALE, all in fp64, storing fp64 or fp32.

    Replaces the former torch add / mul / pow on the thead df64 route.
    SCALE is an exact power of two (inf once past fp64 range), so the fp64
    recombine and scale-back are both exact; the optional fp32 store is the
    single final cast of the old host code."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    h = tl.load(H_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    ll = tl.load(L_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    v = (h + ll) * SCALE
    if STORE_F32:
        v = v.to(tl.float32)
    tl.store(O_ptr + offs, v, mask=mask)


def _df64_recombine(hi, lo, shape, dtype, exp):
    """fp64 recombine of the df64 pair (hi, lo) with an exact power-of-two
    scale-back 2**exp (exp == 0 scales by 1).  Result dtype is fp64, or fp32
    when ``dtype`` is fp32 (the old host code cast after the recombine)."""
    hflat = hi.reshape(-1)
    lflat = lo.reshape(-1)
    out = torch.empty(hflat.shape, dtype=dtype, device=hi.device)
    try:
        scale = math.ldexp(1.0, exp)
    except OverflowError:
        scale = float("inf")
    total = hflat.numel()
    if total:
        _df64_recombine_kernel[(triton.cdiv(total, 1024),)](
            hflat,
            lflat,
            out,
            total,
            scale,
            STORE_F32=dtype == torch.float32,
            BLOCK=1024,
        )
    return out.reshape(shape)


# ===========================================================================
# Kernel 2 — Grid-level sync fused  (M > 32, single kernel, multi-SM)
# ===========================================================================

TILE = 32


@libentry()
@triton.jit(do_not_specialize=["n"])
def _grid_sync_kernel(
    A_ptr,
    out_ptr,
    scratch_ptr,
    barrier_ptr,
    M,
    n,
    batch_stride,
    TILE_BLOCK: tl.constexpr,
    TILES: tl.constexpr,
):
    """Single-kernel binary exponentiation with grid-level sync.

    Grid: ``(batch_size, TILES, TILES)``.
    Each program owns one TILE×TILE output tile and runs the entire
    binary-exponentiation loop.  Between matmul steps all programs
    synchronise via an atomic barrier in global memory, giving
    multi-SM parallelism while keeping everything in one kernel launch.
    """
    pid_batch = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    offs_m = tl.arange(0, TILE_BLOCK)
    offs_k = tl.arange(0, TILE_BLOCK)
    offs_n = tl.arange(0, TILE_BLOCK)

    # Row / col range for this program's tile.
    rm = pid_i * TILE_BLOCK + offs_m
    rn = pid_j * TILE_BLOCK + offs_n
    mask = (rm[:, None] < M) & (rn[None, :] < M)

    # Base pointers for this batch element.
    a_base = A_ptr + pid_batch * batch_stride
    out_base = out_ptr + pid_batch * batch_stride
    scratch_stride = M * M
    # Each batch element gets its own 4 scratch slots (scratch: (4*batch, M, M)).
    scratch_base = scratch_ptr + pid_batch * 4 * scratch_stride
    barrier_base = barrier_ptr + pid_batch * 64

    # total_progs = total programs per batch element = TILES * TILES.
    # Each batch element has its own barrier slot (barrier_ptr + pid_batch * 64).
    n_total = TILES * TILES

    # -----------------------------------------------------------------
    # Step 0 — copy input A tiles to scratch[0] (z) and scratch[2] (result)
    # -----------------------------------------------------------------
    a_tile = tl.load(
        a_base + rm[:, None] * M + rn[None, :],
        mask=mask,
        other=0.0,
    )
    tl.store(
        scratch_base + 0 * scratch_stride + rm[:, None] * M + rn[None, :],
        a_tile,
        mask=mask,
    )
    tl.store(
        scratch_base + 2 * scratch_stride + rm[:, None] * M + rn[None, :],
        a_tile,
        mask=mask,
    )

    # ---- Grid barrier: every program must finish writing its scratch[0]/[2]
    # tile before the first matmul reads tiles owned by other programs. ----
    my_count = tl.atomic_add(barrier_base, 1, sem="release")
    barrier_round = (my_count // n_total) + 1
    target = barrier_round * n_total
    while tl.atomic_add(barrier_base, 0, sem="acquire") < target:
        pass

    # Ping-pong indices for the scratch buffer (4 slots per batch).
    #   z_buf:   0 or 1   — current power of two
    #   r_buf:   2 or 3   — current result
    z_buf = 0
    r_buf = 2
    has_result = False
    n_remaining = n

    while n_remaining > 0:
        if n_remaining & 1:
            if not has_result:
                # result = current z (scratch[z_buf]).  z may have advanced past
                # the input A (even n), so scratch[2]'s Step-0 copy of A is not
                # the right starting value; copy this program's z tile instead.
                has_result = True
                zval = tl.load(
                    scratch_base
                    + z_buf * scratch_stride
                    + rm[:, None] * M
                    + rn[None, :],
                    mask=mask,
                    other=0.0,
                )
                tl.store(
                    scratch_base + 2 * scratch_stride + rm[:, None] * M + rn[None, :],
                    zval,
                    mask=mask,
                )
                r_buf = 2
            else:
                dst_r = 5 - r_buf
                _compute_tiled_matmul(
                    scratch_base + r_buf * scratch_stride,
                    scratch_base + z_buf * scratch_stride,
                    scratch_base + dst_r * scratch_stride,
                    M,
                    rm,
                    rn,
                    offs_k,
                    mask,
                    TILE_BLOCK,
                    TILES,
                )
                r_buf = dst_r
        n_remaining >>= 1
        if n_remaining > 0:
            dst_z = 1 - z_buf
            _compute_tiled_matmul(
                scratch_base + z_buf * scratch_stride,
                scratch_base + z_buf * scratch_stride,
                scratch_base + dst_z * scratch_stride,
                M,
                rm,
                rn,
                offs_k,
                mask,
                TILE_BLOCK,
                TILES,
            )
            z_buf = dst_z

        # ---- Grid-level barrier (release/acquire semantics) ----
        my_count = tl.atomic_add(barrier_base, 1, sem="release")
        barrier_round = (my_count // n_total) + 1
        target = barrier_round * n_total
        # Spin with acquire semantics for faster visibility
        while tl.atomic_add(barrier_base, 0, sem="acquire") < target:
            pass

    # ---- Store final result ----
    tl.store(
        out_base + rm[:, None] * M + rn[None, :],
        tl.load(
            scratch_base + r_buf * scratch_stride + rm[:, None] * M + rn[None, :],
            mask=mask,
            other=0.0,
        ),
        mask=mask,
    )


@triton.jit
def _compute_tiled_matmul(
    A_base,
    B_base,
    C_base,
    M,
    rm,
    rn,
    offs_k,
    mask_c,
    TILE_BLOCK: tl.constexpr,
    TILES: tl.constexpr,
):
    """Compute one tile of C = A @ B, storing result to C_base."""
    acc_dtype = A_base.type.element_ty
    if acc_dtype != tl.float64:
        acc_dtype = tl.float32
    acc = tl.zeros((TILE_BLOCK, TILE_BLOCK), dtype=acc_dtype)
    for tk in range(TILES):
        rk = tk * TILE_BLOCK + offs_k
        mask_a = (rm[:, None] < M) & (rk[None, :] < M)
        mask_b = (rk[:, None] < M) & (rn[None, :] < M)
        a_tile = tl.load(
            A_base + rm[:, None] * M + rk[None, :],
            mask=mask_a,
            other=0.0,
        )
        b_tile = tl.load(
            B_base + rk[:, None] * M + rn[None, :],
            mask=mask_b,
            other=0.0,
        )
        acc += tl.dot(a_tile.to(acc_dtype), b_tile.to(acc_dtype), allow_tf32=False)
    acc = tl.where(mask_c, acc, 0.0)
    tl.store(C_base + rm[:, None] * M + rn[None, :], acc, mask=mask_c)


# ===========================================================================
# Thresholds for dispatch
# ===========================================================================

SINGLE_TILE_MAX = 32  # single-program fused kernel (fastest for M <= 32)
TILED_MAX = 64  # multi-program tiled kernel  (33 <= M <= 64)
# Upper bound of the grid-sync fused kernel (65 <= M <= GRID_SYNC_MAX).  That
# kernel publishes its scratch tiles through a spin barrier on a global atomic,
# which needs the backend to honour release/acquire ordering across CTAs.  A
# backend whose atomics can return a stale value must lower this to TILED_MAX so
# the range falls through to the host-driven binary exponentiation instead.
# gcu400: the grid-sync kernel synchronises CTAs with an atomic spin barrier,
# which deadlocks when they are not all resident (256x256 hung).  Keep the tier
# disabled here so 65 <= M uses the barrier-free host binary exponentiation.
GRID_SYNC_MAX = 64 if not _HAS_FP64 else 256


# ===========================================================================
# Local LU factorization (self-contained copy from flag_gems.ops.linalg_lu_factor_ex).
# The external LU op computes fp64 in fp32 (fp32-precision LU); this local copy
# keeps the working matrix in the input dtype so fp64 negatives meet the
# strict pytorch tolerances.  Only small matrices (<= _LU_FACTOR_MAX) use the
# fast in-register kernel; larger ones fall back to the external op.
#
# On backends without fp64 (e.g. ascend, iluvatar) the fp64 path is unavailable,
# so the LU / triangular-solve accumulation uses df64 (double-single, ~48-bit
# mantissa) — two fp32 values — to reach fp32-standard precision.  The df64
# primitives are borrowed from the flag_gems gpu_matrix_rank branch.
# ===========================================================================

_LU_FACTOR_MAX = 64


# ---------------------------------------------------------------------------
# df64 (double-single) arithmetic — a value is an (hi, lo) fp32 pair.  Borrowed
# from the flag_gems gpu_matrix_rank branch (linalg_matrix_rank.py).
# ---------------------------------------------------------------------------


@triton.jit
def _df64_add(h1, l1, h2, l2):
    # Error-free addition of two double-single numbers (Knuth TwoSum on the
    # hi parts, lo parts gathered afterwards, then one renormalization).
    # If the hi sum overflows to +/-inf, the renormalization would turn it
    # into NaN (inf - inf); the correct fp32 value is the inf itself, which
    # preserves the overflow sign.  Powers of a cond-N matrix overflow fp32
    # for large |n| (e.g. cond-80 A^-31 reaches ~1e59), and the fp32-cast
    # reference is +/-inf there too.
    s = h1 + h2
    z = s - h1
    e = (h1 - (s - z)) + (h2 - z)
    lo = l1 + l2 + e
    h = s + lo
    e2 = lo - (h - s)
    is_inf = (s == float("inf")) | (s == float("-inf"))
    h = tl.where(is_inf, s, h)
    e2 = tl.where(is_inf, 0.0, e2)
    return h, e2


@triton.jit
def _df64_split_f32(a):
    # Veltkamp split (Dekker's 4097 = 2**12 + 1): h + l == a exactly, each with
    # at most 12 significant bits, so h*h products are exact in fp32.
    # NB: gcu400's compiler folds this float pattern away (c - (c - a) -> a,
    # measured 2026-11-12), so it is kept only for reference — the df64
    # primitives below ride the compiler's own fma contraction instead (see
    # _df64_mul_ds).
    c = a * 4097.0
    h = c - (c - a)
    return h, a - h


@triton.jit
def _df64_mul_ds(a_h, a_l, b_h, b_l):
    # Double-single product: TwoProd on the hi parts plus the cross terms.
    # gcu400 (measured 2026-11-12): the compiler's fast-math reassociation
    # destroys every textbook error-free form — the Veltkamp split collapses
    # (c - (c - a) -> a), every x*y - z sub contracts into a sign-flipped fma
    # computing z - x*y, a tl.fma residual feeding a plain add folds away
    # (p + fma(a,b,-p) -> p), and the canonical renormalisation folds to zero
    # ((p+e) - p -> e, so ll = e - (h - p) == 0).  What survives:
    # (1) the negated flipped contraction -(a*b - p) behind an int32 bitcast
    #   round-trip (blocks the re-fold) gives the exact TwoProd residual
    #   (measured ratio 0.0); the cross terms are pure adds (no sign quirk);
    # (2) NO renormalisation: return the non-canonical pair (p, e), which keeps
    #   hi + lo equal to the true product to ~2**-48.  Every consumer
    #   (_df64_add accumulation, the final hi+lo materialisation) only needs
    #   hi + lo semantics, not |lo| <= ulp(hi)/2.
    # Overflow guard: a product that overflows to +/-inf keeps its sign (the
    # lo part is meaningless there); without this the pair would carry NaNs.
    p = a_h * b_h
    ep = -(a_h * b_h - p)
    ep = ep.to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)
    e = ep + a_h * b_l + a_l * b_h
    is_inf = (p == float("inf")) | (p == float("-inf"))
    ll = tl.where(is_inf, 0.0, e)
    return p, ll


@triton.jit
def _df64_div_ds(a_h, a_l, b_h, b_l):
    # Double-single division: fp32 quotient plus one df64 correction step.
    # gcu400: the sub-with-product contraction computes (other operand) -
    # exact(product) — the sign-flipped fma (see _df64_mul_ds) — which is used
    # here directly as the feature it is: `a_h - q1 * b_h` evaluates to
    # fl(a_h - exact(q1*b_h)) and `a_l - q1 * b_l` to fl(a_l - exact(q1*b_l)),
    # so the Newton-style residual r = a - q1*b is available to ~2**-48 of a
    # with no barrier games.
    # The pair is returned non-renormalised as (q1, q2): the canonical low part
    # q2 - ((q1+q2) - q1) folds to zero here (the (x+y)-x fast-math fold, same
    # one that breaks _df64_mul_ds's renormalisation), and (q1, q2) already
    # reconstructs the 48-bit quotient — every consumer only needs hi + lo
    # semantics.
    q1 = a_h / b_h
    r = (a_h - q1 * b_h) + (a_l - q1 * b_l)
    q2 = r / b_h
    return q1, q2


@libentry()
@triton.jit
def _lu_factor_kernel(
    A,
    LU,
    PIVOTS,
    INFO,
    PERM,
    SCR,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PIVOT: tl.constexpr,
):
    """In-register LU factorization with partial pivoting, one program per
    matrix.  Tracks the first zero/NaN pivot in INFO.  Copied from the
    flag_gems linalg_lu_factor_ex fast kernel; `work` keeps the input dtype
    (no fp32 downcast) so fp64 factorization is fp64-accurate."""
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)

    offsets = pid * M * N + rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    work = tl.load(A + offsets, mask=mask, other=0.0)
    # Accumulate the elimination in fp64 regardless of input dtype — the
    # rank-1 updates are the dominant rounding source in the inverse chain.
    # gcu400 has no fp64 datapath: keep the fp32 operands as they are.
    if _HAS_FP64_C:
        work = work.to(tl.float64)
    # Row-permutation index vector, swapped alongside the rows so the final
    # permutation can be applied on GPU (no device→host copy in the solve).
    perm = tl.arange(0, BLOCK_M)

    info_val = 0

    for j_ind in tl.range(0, K):
        if PIVOT:
            # Extract column j_ind for pivot search.
            col_vals = tl.sum(tl.where(cols[None, :] == j_ind, work, 0.0), axis=1)
            # tl.abs lowers to math.absf, which fails to legalize here
            abs_col = tl.maximum(col_vals, -col_vals)
            abs_col = tl.where(rows < j_ind, -1.0, abs_col)
            abs_col = tl.where(rows < M, abs_col, -1.0)
            pivot_val = tl.max(abs_col, axis=0)
            pivot_row = tl.min(tl.where(abs_col == pivot_val, rows, BLOCK_M), axis=0)

            # Swap rows j_ind and pivot_row in work, tracking the permutation.
            row_j = tl.sum(tl.where(rows[:, None] == j_ind, work, 0.0), axis=0)
            row_p = tl.sum(tl.where(rows[:, None] == pivot_row, work, 0.0), axis=0)
            col_mask = cols[None, :] < N
            work = tl.where((rows[:, None] == j_ind) & col_mask, row_p, work)
            work = tl.where((rows[:, None] == pivot_row) & col_mask, row_j, work)
            pj = tl.sum(tl.where(rows == j_ind, perm, 0), axis=0)
            pp = tl.sum(tl.where(rows == pivot_row, perm, 0), axis=0)
            perm = tl.where(rows == j_ind, pp, perm)
            perm = tl.where(rows == pivot_row, pj, perm)
            tl.store(PIVOTS + pid * K + j_ind, pivot_row + 1)

            # After swap, row j_ind == row_p (already extracted) — reuse.
            u_row = row_p

            # Update col_vals in-place: swap elements at j_ind and pivot_row.
            old_j = tl.sum(tl.where(rows == j_ind, col_vals, 0.0), axis=0)
            old_p = tl.sum(tl.where(rows == pivot_row, col_vals, 0.0), axis=0)
            col_vals = tl.where(rows == j_ind, old_p, col_vals)
            col_vals = tl.where(rows == pivot_row, old_j, col_vals)
        else:
            tl.store(PIVOTS + pid * K + j_ind, j_ind + 1)
            col_vals = tl.sum(tl.where(cols[None, :] == j_ind, work, 0.0), axis=1)
            u_row = tl.sum(tl.where(rows[:, None] == j_ind, work, 0.0), axis=0)

        # Pivot is the diagonal element — index into the column vector.
        pivot = tl.sum(tl.where(rows == j_ind, col_vals, 0.0), axis=0)

        # Track first zero/NaN pivot.
        if info_val == 0:
            if pivot == 0.0 or pivot != pivot:
                info_val = j_ind + 1

        # Scale column below diagonal (L factors) and write back.
        scaled_col = _lu_scale_col(col_vals, pivot, rows > j_ind)
        work = tl.where(
            (rows[:, None] > j_ind) & (cols[None, :] == j_ind),
            scaled_col[:, None],
            work,
        )

        # Rank-1 trailing update: work[j+1:, j+1:] -= scaled_col * u_row.
        update_mask = (rows[:, None] > j_ind) & (cols[None, :] > j_ind)
        work = tl.where(update_mask, work - scaled_col[:, None] * u_row[None, :], work)

    tl.store(LU + offsets, work.to(LU.dtype.element_ty), mask=mask)
    tl.store(PERM + pid * BLOCK_M + rows, perm, mask=rows < M)
    tl.store(INFO + pid, info_val)


@libentry()
@triton.jit
def _lu_factor_kernel_df64(
    A,
    A_L,
    LU,
    LU_L,
    PIVOTS,
    INFO,
    PERM,
    SCR,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PIVOT: tl.constexpr,
):
    """In-register LU factorization with partial pivoting using df64
    (double-single) arithmetic — for backends without fp64.  The working
    matrix is a (hi, lo) fp32 pair loaded from ``A`` / ``A_L`` (fp64 inputs are
    split into the pair before the call so the factorization is df64-accurate
    for the true fp64 input; fp32 inputs pass zeros as the low part); the
    rank-1 elimination updates accumulate in df64 (~48-bit mantissa) so the LU
    factors reach fp32-standard precision.
    """
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)

    offsets = pid * M * N + rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    a = tl.load(A + offsets, mask=mask, other=0.0)
    al = tl.load(A_L + offsets, mask=mask, other=0.0)
    work_h = a
    work_l = al
    perm = tl.arange(0, BLOCK_M)
    info_val = 0

    for j_ind in tl.range(0, K):
        if PIVOT:
            # Extract column j_ind (df64) — the sum selects the one element.
            col_h = tl.sum(tl.where(cols[None, :] == j_ind, work_h, 0.0), axis=1)
            col_l = tl.sum(tl.where(cols[None, :] == j_ind, work_l, 0.0), axis=1)
            # tl.abs lowers to math.absf, which fails to legalize here
            # (same fix as the fp32 _lu_factor_kernel above).
            abs_col = tl.maximum(col_h, -col_h)
            abs_col = tl.where(rows < j_ind, -1.0, abs_col)
            abs_col = tl.where(rows < M, abs_col, -1.0)
            pivot_val = tl.max(abs_col, axis=0)
            pivot_row = tl.min(tl.where(abs_col == pivot_val, rows, BLOCK_M), axis=0)

            # Swap rows j_ind and pivot_row (hi + lo), tracking the perm.
            row_j_h = tl.sum(tl.where(rows[:, None] == j_ind, work_h, 0.0), axis=0)
            row_p_h = tl.sum(tl.where(rows[:, None] == pivot_row, work_h, 0.0), axis=0)
            row_j_l = tl.sum(tl.where(rows[:, None] == j_ind, work_l, 0.0), axis=0)
            row_p_l = tl.sum(tl.where(rows[:, None] == pivot_row, work_l, 0.0), axis=0)
            col_mask = cols[None, :] < N
            work_h = tl.where(
                (rows[:, None] == j_ind) & col_mask, row_p_h[None, :], work_h
            )
            work_h = tl.where(
                (rows[:, None] == pivot_row) & col_mask, row_j_h[None, :], work_h
            )
            work_l = tl.where(
                (rows[:, None] == j_ind) & col_mask, row_p_l[None, :], work_l
            )
            work_l = tl.where(
                (rows[:, None] == pivot_row) & col_mask, row_j_l[None, :], work_l
            )
            pj = tl.sum(tl.where(rows == j_ind, perm, 0), axis=0)
            pp = tl.sum(tl.where(rows == pivot_row, perm, 0), axis=0)
            perm = tl.where(rows == j_ind, pp, perm)
            perm = tl.where(rows == pivot_row, pj, perm)
            tl.store(PIVOTS + pid * K + j_ind, pivot_row + 1)

            # After swap, row j_ind == row_p (already extracted) — reuse.
            u_row_h = row_p_h
            u_row_l = row_p_l

            # Update col_vals in-place: swap elements at j_ind and pivot_row.
            old_j_h = tl.sum(tl.where(rows == j_ind, col_h, 0.0), axis=0)
            old_p_h = tl.sum(tl.where(rows == pivot_row, col_h, 0.0), axis=0)
            old_j_l = tl.sum(tl.where(rows == j_ind, col_l, 0.0), axis=0)
            old_p_l = tl.sum(tl.where(rows == pivot_row, col_l, 0.0), axis=0)
            col_h = tl.where(rows == j_ind, old_p_h, col_h)
            col_h = tl.where(rows == pivot_row, old_j_h, col_h)
            col_l = tl.where(rows == j_ind, old_p_l, col_l)
            col_l = tl.where(rows == pivot_row, old_j_l, col_l)
        else:
            tl.store(PIVOTS + pid * K + j_ind, j_ind + 1)
            col_h = tl.sum(tl.where(cols[None, :] == j_ind, work_h, 0.0), axis=1)
            col_l = tl.sum(tl.where(cols[None, :] == j_ind, work_l, 0.0), axis=1)
            u_row_h = tl.sum(tl.where(rows[:, None] == j_ind, work_h, 0.0), axis=0)
            u_row_l = tl.sum(tl.where(rows[:, None] == j_ind, work_l, 0.0), axis=0)

        # Pivot is the diagonal element (df64).
        pivot_h = tl.sum(tl.where(rows == j_ind, col_h, 0.0), axis=0)
        pivot_l = tl.sum(tl.where(rows == j_ind, col_l, 0.0), axis=0)

        # Track first zero/NaN pivot.
        if info_val == 0:
            if pivot_h == 0.0 or pivot_h != pivot_h:
                info_val = j_ind + 1

        # Scale column below diagonal (L factors) — df64 division.
        sh, sl = _df64_div_ds(col_h, col_l, pivot_h, pivot_l)
        scaled_h = tl.where(rows > j_ind, sh, col_h)
        scaled_l = tl.where(rows > j_ind, sl, col_l)
        work_h = tl.where(
            (rows[:, None] > j_ind) & (cols[None, :] == j_ind),
            scaled_h[:, None],
            work_h,
        )
        work_l = tl.where(
            (rows[:, None] > j_ind) & (cols[None, :] == j_ind),
            scaled_l[:, None],
            work_l,
        )

        # Rank-1 trailing update: work -= scaled_col * u_row (df64).
        update_mask = (rows[:, None] > j_ind) & (cols[None, :] > j_ind)
        mh, ml = _df64_mul_ds(
            scaled_h[:, None], scaled_l[:, None], u_row_h[None, :], u_row_l[None, :]
        )
        # gcu400: launder the product's hi part through this program's SCR
        # tile before the df64 subtract — a raw product feeding _df64_add
        # gets its TwoSum internals contracted into sign-flipped fmas (see
        # _df64_matmul's docstring).
        scr_base = SCR + pid * BLOCK_M * BLOCK_N
        scr_tile = scr_base + rows[:, None] * BLOCK_N + cols[None, :]
        tl.store(scr_tile, mh)
        mh_clean = tl.load(scr_tile)
        nh, nl = _df64_add(work_h, work_l, -mh_clean, -ml)
        work_h = tl.where(update_mask, nh, work_h)
        work_l = tl.where(update_mask, nl, work_l)

    tl.store(LU + offsets, work_h, mask=mask)
    tl.store(LU_L + offsets, work_l, mask=mask)
    tl.store(PERM + pid * BLOCK_M + rows, perm, mask=rows < M)
    tl.store(INFO + pid, info_val)


@triton.jit
def _ipiv_to_perm_kernel(pivots_ptr, perm_ptr, n, BLOCK: tl.constexpr):
    """Convert LAPACK IPIV pivots to a row-permutation index vector, on device.

    ``perm`` starts as the identity [0, 1, ..., n-1]; for each step ``i`` the
    two entries ``perm[i]`` and ``perm[pivots[i]-1]`` are swapped (IPIV is
    1-based).  Semantics match LAPACK's getrs row-swap sequence and the CPU
    reference ``_pivots_to_perm_gpu``: the solve then uses
    ``P_B[b, i] = B[b, perm[b, i]]``.

    The pivot sequence is inherently sequential (n steps), but the work is tiny
    (two index loads/stores per step) and each batch element is handled by one
    program, so the whole conversion is a single fast kernel with no
    device->host copy.
    """
    pid = tl.program_id(0)
    # Pivots are laid out (bs, n); the perm buffer is (bs, BLOCK) — the two
    # per-program base offsets coincide only when n is a power of two.
    pbase = pid * n
    obase = pid * BLOCK
    rows = tl.arange(0, BLOCK)
    tl.store(perm_ptr + obase + rows, rows, mask=rows < n)
    for i in range(n):
        p = tl.load(pivots_ptr + pbase + i).to(tl.int32) - 1
        vi = tl.load(perm_ptr + obase + i)
        vp = tl.load(perm_ptr + obase + p)
        tl.store(perm_ptr + obase + i, vp)
        tl.store(perm_ptr + obase + p, vi)


def _pivots_to_perm_gpu(pivots, n):
    """Row-permutation index (B[perm] = Pᵀ B) from LAPACK IPIV pivots, on GPU.

    The old implementation copied the pivots to the host and ran a Python
    permutation loop (a device->host sync + ~n CPU tensor ops, ~10 ms for
    n=1024); the kernel above does the same swaps on device in one launch.
    """
    pv = pivots.reshape(-1, n).contiguous()
    bs = pv.shape[0]
    BLOCK = triton.next_power_of_2(n)
    perm = torch.empty(bs, BLOCK, dtype=torch.int32, device=pivots.device)
    _ipiv_to_perm_kernel[(bs,)](pv, perm, n, BLOCK=BLOCK)
    # The kernel swaps int32 indices; callers use them as index tensors, where
    # torch.gather requires int64 (the old CPU path returned int64 too).  The
    # cast is a cheap on-device copy.
    return perm[:, :n].to(torch.int64).contiguous()


@triton.jit
def _two_I_minus_kernel(in_ptr, out_ptr, total, M, BLOCK: tl.constexpr):
    """out = 2I - in, flat elementwise over (batch, M, M).  Used by the Newton
    inverse refinement step X <- X(2I - A X)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    v = tl.load(in_ptr + offs, mask=mask, other=0.0)
    # Row/column within the M×M matrix the flat index belongs to — mod M²
    # drops the batch offset, so the identity diagonal is per-matrix.
    i = (offs // M) % M
    j = offs % M
    eye2 = tl.where(i == j, 2.0, 0.0)
    tl.store(out_ptr + offs, eye2 - v, mask=mask)


def _two_I_minus(T):
    """out = 2I - T over the trailing square matrices (broadcast identity)."""
    total = T.numel()
    out = torch.empty_like(T)
    BLOCK = 1024
    _two_I_minus_kernel[(triton.cdiv(total, BLOCK),)](
        T, out, total, T.shape[-1], BLOCK=BLOCK
    )
    return out


def _lu_factor_ex_local(A, use_df64=False, A_l=None):
    """LU factorization returning (LU, LU_L, pivots, info, perm) for
    matrix_power's inverse.  ``perm`` is the row-permutation index (computed on
    GPU by the kernel, so the solve needs no device→host copy); ``LU_L`` is the
    df64 low part (None unless use_df64).

    Small matrices (<= _LU_FACTOR_MAX) use the local kernel — fp64-accurate on
    fp64 backends, df64 (double-single) accumulation otherwise; larger ones
    fall back to the external flag_gems LU op.
    """
    m, n = A.shape[-2], A.shape[-1]
    if m > _LU_FACTOR_MAX or n > _LU_FACTOR_MAX:
        if use_df64 or not _HAS_FP64:
            # No-fp64 backends keep the external fp32 LU + df64 solve kernels.
            LU, pivots, info = gems_lu_factor_ex(A)
            return LU, None, pivots, info, _pivots_to_perm_gpu(pivots, m)
        # Parallel physical-layout LU: fp64-accurate for fp64 input (the
        # negative-power path upcasts fp32 to fp64), so the inverse needs no
        # Newton refinement.  Pivots are 0-based IPIV -> 1-based for the perm
        # conversion.
        # NB: thead never reaches this branch — its grid spin-barrier kernels
        # deadlock there, so the thead override (runtime/backend/_thead/ops/)
        # carries its own barrier-free large-M LU.
        LU, pivots, info = _lu_factor_parallel(A)
        return LU, None, pivots, info, _pivots_to_perm_gpu(pivots + 1, m)
    input_contiguous = A.contiguous()
    batch_shape = input_contiguous.shape[:-2]
    k = min(m, n)
    batch = input_contiguous.numel() // (m * n)
    block_m = triton.next_power_of_2(m)
    lu = torch.empty_like(input_contiguous)
    pivots = torch.empty((*batch_shape, k), device=A.device, dtype=torch.int32)
    info = torch.empty(batch_shape, device=A.device, dtype=torch.int32)
    perm = torch.empty((batch, block_m), device=A.device, dtype=torch.int32)
    with torch_device_fn.device(A.device):
        if use_df64:
            lu_l = torch.empty_like(input_contiguous)
            if A_l is None:
                A_l = torch.zeros_like(input_contiguous)
            # Per-program laundering tiles for the rank-1 update (see the
            # kernel's docstring).
            scr = torch.empty(
                batch,
                block_m,
                triton.next_power_of_2(n),
                dtype=torch.float32,
                device=A.device,
            )
            _lu_factor_kernel_df64[(batch,)](
                input_contiguous,
                A_l,
                lu,
                lu_l,
                pivots,
                info,
                perm,
                scr,
                m,
                n,
                k,
                block_m,
                triton.next_power_of_2(n),
                True,
                num_warps=4,
            )
            return lu, lu_l, pivots, info, perm
        _lu_factor_kernel[(batch,)](
            input_contiguous,
            lu,
            pivots,
            info,
            perm,
            m,
            n,
            k,
            block_m,
            triton.next_power_of_2(n),
            True,
            num_warps=4,
        )
    return lu, None, pivots, info, perm


# ===========================================================================
# Fixed-configuration 2-D GEMM for the operator's own matmuls.
#
# On NVIDIA Hopper ``flag_gems.mm`` is the LibTuner-tuned
# ``mm_kernel_general_host_tma`` with 340 candidate configurations.  Its first
# call on a cold tuning cache compiles and benchmarks all of them, which takes
# minutes and is what makes the accuracy suite exceed its time limit on a
# fresh CI runner.  Every 2-D product this operator forms is square and
# same-dtype, so instead of that 340-config search the kernel below (the
# generic FlagGems block GEMM, copied here so the operator is self-contained)
# is launched with one configuration chosen from the problem size: a cold run
# then compiles one kernel per dtype/size bucket.  Batched products keep using
# ``flag_gems.bmm`` (12 configurations); other vendors keep their
# backend-specialized ``flag_gems.mm``.
# ===========================================================================


@triton.jit
def _fixed_mm_prev_multiple_of(a, b):
    # the largest x<a that x%b == 0
    return tl.cdiv(a, b) * b - b


@libentry()
@triton.jit
def _fixed_mm_kernel(
    A,
    B,
    C,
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
    IS_FP64: tl.constexpr = False,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M).to(tl.int64)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N).to(tl.int64)
    rm = rm.to(tl.int64)
    rn = rn.to(tl.int64)
    prev_multiple = _fixed_mm_prev_multiple_of(K, BLOCK_K)

    if IS_FP64:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_k in range(0, prev_multiple, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int64)
        a = tl.load(A + (ram[:, None] * stride_am + rk[None, :] * stride_ak))
        b = tl.load(B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn))
        if a.dtype != b.dtype:
            a = a.to(C.dtype.element_ty)
            b = b.to(C.dtype.element_ty)
        if IS_FP64:
            acc += tl.dot(a, b, allow_tf32=False)
        else:
            acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    # loop peeling for the K tail
    rk = (prev_multiple + tl.arange(0, BLOCK_K)).to(tl.int64)
    mask_k = rk < K
    a = tl.load(
        A + (ram[:, None] * stride_am + rk[None, :] * stride_ak),
        mask=mask_k[None, :],
        other=0.0,
    )
    b = tl.load(
        B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn),
        mask=mask_k[:, None],
        other=0.0,
    )
    if a.dtype != b.dtype:
        a = a.to(C.dtype.element_ty)
        b = b.to(C.dtype.element_ty)
    if IS_FP64:
        acc += tl.dot(a, b, allow_tf32=False)
    else:
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    acc = acc.to(C.dtype.element_ty)
    # rematerialize rm and rn to save registers
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    C = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    tl.store(C, acc, mask=mask)


# (max problem size, (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages));
# the last bucket is the fallback for anything larger.  Picked from a sweep on
# sm_90 against fp64 references; the operator only forms square products, so
# the bucket is selected by max(M, N, K).
_FIXED_MM_FP32_CONFIGS = (
    (256, (32, 32, 32, 8, 4, 3)),
    (512, (32, 64, 32, 8, 4, 3)),
    (1024, (64, 64, 32, 8, 4, 3)),
    (None, (128, 128, 32, 8, 8, 3)),
)
_FIXED_MM_FP64_CONFIGS = (
    (512, (32, 32, 32, 8, 4, 3)),
    (1024, (64, 32, 32, 8, 4, 3)),
    (None, (64, 64, 32, 8, 4, 3)),
)

# None until probed; the vendored path only applies to the Hopper backend,
# where flag_gems.mm is the 340-config TMA tuner.
_FIXED_MM_HOPPER = None


def _use_fixed_mm_2d() -> bool:
    global _FIXED_MM_HOPPER
    if _FIXED_MM_HOPPER is None:
        try:
            # gcu400: flag_gems.mm is wrong for 1024x1024 fp32 (relative error
            # ~1, measured 2026-11-12; 256/512 are fine) while this vendored
            # fixed-config kernel stays at ~1e-7, and matrix_power's large-M
            # path is built on _matmul -> mm, so use it here too.
            _FIXED_MM_HOPPER = flag_gems.vendor_name == "enflame" or (
                flag_gems.vendor_name == "nvidia" and get_device_capability()[0] == 9
            )
        except Exception:
            _FIXED_MM_HOPPER = flag_gems.vendor_name == "enflame"
    return _FIXED_MM_HOPPER


def _fixed_mm_config(size: int, dtype: torch.dtype):
    table = _FIXED_MM_FP64_CONFIGS if dtype == torch.float64 else _FIXED_MM_FP32_CONFIGS
    for max_size, config in table:
        if max_size is None or size <= max_size:
            return config
    return table[-1][1]


def _fixed_mm_2d(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """C = A @ B for 2-D operands, with a shape-selected fixed tile config."""
    M, K = A.shape
    N = B.shape[1]
    out_dtype = torch.promote_types(A.dtype, B.dtype)
    C = torch.empty((M, N), device=A.device, dtype=out_dtype)
    block_m, block_n, block_k, group_m, num_warps, num_stages = _fixed_mm_config(
        max(M, N, K), out_dtype
    )
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    _fixed_mm_kernel[grid](
        A,
        B,
        C,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        C.stride(0),
        C.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=group_m,
        IS_FP64=out_dtype == torch.float64,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return C


def _matmul(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Matmul for the operator's internal products (mm for 2D, bmm for batched).

    2-D products on the NVIDIA Hopper backend use the vendored
    fixed-configuration kernel above: ``flag_gems.mm`` there runs a 340-config
    autotune on first use, whose cold compile time dominates a fresh CI run.
    Everything else uses the flag_gems kernels, looked up on the flag_gems
    namespace at call time so backend-specialized kernels are used when a
    backend overrides them (e.g. iluvatar's mm kernel accepts a SPLIT_K tune
    config that the general mm kernel does not, so the general
    ``flag_gems.ops.mm`` import would fail there with a KeyError).
    """
    # gcu400: every product this backend forms (m > 64) runs on the captured
    # native GEMM kernels — bit-identical to the torch production path with
    # ~zero dispatch overhead (measured 15-16us/call, == torch.mm, 2026-11-16;
    # see the capture block at the top of the file).  2-D products use mm:
    # the native bmm kernel selects a TF32-approximate path below 512 that
    # misses this op's fp32 tolerance (measured (1,256,256): 510/65536 over
    # rtol 1.3e-6 on well-conditioned inputs).  Batched products use bmm only
    # from 512 up; smaller batched shapes fall back to per-matrix mm calls.
    if _delegate_gemm(A, B):
        if A.dim() == 2:
            return _NATIVE_MM.call_boxed(_DELEGATE_KEYSET, A, B)
        m = A.shape[-2]
        if m >= 512:
            return _NATIVE_BMM.call_boxed(_DELEGATE_KEYSET, A, B)
        batch = A.shape[0]
        m2, k = A.shape[-2:]
        n = B.shape[-1]
        out = torch.empty((*A.shape[:-2], m2, n), dtype=A.dtype, device=A.device)
        A2 = A.reshape(batch, m2, k)
        B2 = B.reshape(batch, k, n)
        O2 = out.reshape(batch, m2, n)
        for i in range(batch):
            O2[i].copy_(_NATIVE_MM.call_boxed(_DELEGATE_KEYSET, A2[i], B2[i]))
        return out

    # gcu400 split, measured 2026-11-12: flag_gems.mm is exact for
    # 2/8/32/64/128/256/512 but wrong at 1024 (relative error ~1); the vendored
    # fixed-config kernel is exact from 64 up but returns NaN at 8/32 (its
    # masked small tiles).  Use each where it is known good.
    use_fixed = _use_fixed_mm_2d() and max(A.shape[-1], B.shape[-2], B.shape[-1]) >= 64
    if use_fixed:
        if A.dim() == 2:
            return _fixed_mm_2d(A, B)
        # batched: flag_gems.bmm shares the mm kernel, so run one fixed-config
        # 2-D product per batch item.
        batch = A.shape[:-2]
        m, k = A.shape[-2:]
        n = B.shape[-1]
        out = torch.empty((*batch, m, n), dtype=A.dtype, device=A.device)
        A2 = A.reshape(-1, m, k)
        B2 = B.reshape(-1, k, n)
        O2 = out.reshape(-1, m, n)
        for i in range(A2.shape[0]):
            O2[i].copy_(_fixed_mm_2d(A2[i], B2[i]))
        return out

    from flag_gems import bmm, mm

    if A.dim() == 2:
        return mm(A, B)
    return bmm(A, B)


# ===========================================================================
# Triangular solves.  The scalar substitution kernels below are the legacy
# (batch, n)-grid row loops kept for the df64 route (linalg_lu_solve); the
# fast path for every other backend is the blocked _trsm_kernel that follows
# (see its header for the per-block phase helpers).
# ===========================================================================


@triton.jit
def forward_substitution_kernel_df64(
    L_ptr,
    L_l_ptr,
    B_ptr,
    Y_ptr,
    Y_l_ptr,
    PERM_ptr,
    SCR,
    n,
    stride_lb,
    stride_ln,
    stride_lk,
    stride_l2b,
    stride_l2n,
    stride_l2k,
    stride_bb,
    stride_bn,
    stride_bk,
    stride_yb,
    stride_yn,
    stride_yk,
    stride_pb,
    K_SLICE: tl.constexpr,
    IDENTITY_RHS: tl.constexpr,
):
    """Forward substitution L y = b with df64 accumulation (no-fp64 backend).
    L is the (hi, lo) df64 factor pair from the LU kernel; writes the df64
    solution (Y_ptr hi, Y_l_ptr lo).  One program per K_SLICE-column group of
    the RHS.

    gcu400: (1) each product feeding the df64 accumulation is laundered through
    this program's private SCR slot (store + tl.debug_barrier + load — see
    _df64_matmul's docstring); (2) the accumulation runs on K_SLICE-wide
    vectors, not scalars — in the scalar context the compiler folds
    TwoSum's (h1 + h2) - h1 residual chain into nothing (measured ~2e-8 per
    solve), while every vector/tile context keeps it error-free. (3) with
    ``IDENTITY_RHS`` set the RHS is the row-permuted identity built on the
    fly from ``PERM_ptr`` (P_B[i, j] = (perm[i] == j), row stride
    ``stride_pb`` — the local LU kernel pads its permutation to a power of
    two) — the inverse path then needs no eye tensor and no gather kernel."""
    pid_batch = tl.program_id(0)
    pid_k = tl.program_id(1)
    col_start = pid_k * K_SLICE
    if col_start >= n:
        return
    col_offs = col_start + tl.arange(0, K_SLICE)
    col_mask = col_offs < n
    scr = (
        SCR + (pid_batch * tl.num_programs(1) + pid_k) * K_SLICE + tl.arange(0, K_SLICE)
    )
    Lp = L_ptr + pid_batch * stride_lb
    L2p = L_l_ptr + pid_batch * stride_l2b
    Bp = B_ptr + pid_batch * stride_bb
    Yp = Y_ptr + pid_batch * stride_yb
    Y2p = Y_l_ptr + pid_batch * stride_yb
    for i in range(n):
        if IDENTITY_RHS:
            # row i of the permuted identity RHS: e_{perm[i]}
            p_i = tl.load(PERM_ptr + pid_batch * stride_pb + i).to(tl.int32)
            y_h = tl.where(col_mask & (col_offs == p_i), 1.0, 0.0)
            y_l = tl.zeros((K_SLICE,), dtype=tl.float32)
        else:
            y_h = tl.load(
                Bp + i * stride_bn + col_offs * stride_bk, mask=col_mask, other=0.0
            )
            y_l = tl.zeros((K_SLICE,), dtype=tl.float32)
        acc_h = tl.zeros((K_SLICE,), dtype=tl.float32)
        acc_l = tl.zeros((K_SLICE,), dtype=tl.float32)
        for j in range(i):
            l_h = tl.load(Lp + i * stride_ln + j * stride_lk)
            l_l = tl.load(L2p + i * stride_l2n + j * stride_l2k)
            y_j = tl.load(
                Yp + j * stride_yn + col_offs * stride_yk, mask=col_mask, other=0.0
            )
            y_j_l = tl.load(
                Y2p + j * stride_yn + col_offs * stride_yk, mask=col_mask, other=0.0
            )
            th, tl2 = _df64_mul_ds(l_h, l_l, y_j, y_j_l)
            tl.store(scr, th, mask=col_mask)
            th_clean = tl.load(scr, mask=col_mask, other=0.0)
            acc_h, acc_l = _df64_add(acc_h, acc_l, th_clean, tl2)
        # y_val = y_val - acc
        rh, rl = _df64_add(y_h, y_l, -acc_h, -acc_l)
        tl.store(
            Yp + i * stride_yn + col_offs * stride_yk,
            rh.to(Yp.dtype.element_ty),
            mask=col_mask,
        )
        tl.store(
            Y2p + i * stride_yn + col_offs * stride_yk,
            rl.to(Yp.dtype.element_ty),
            mask=col_mask,
        )


@triton.jit
def backward_substitution_kernel_df64(
    U_ptr,
    U_l_ptr,
    Y_ptr,
    Y_l_ptr,
    X_ptr,
    X_l_ptr,
    SCR,
    n,
    stride_ub,
    stride_un,
    stride_uk,
    stride_u2b,
    stride_u2n,
    stride_u2k,
    stride_yb,
    stride_yn,
    stride_yk,
    stride_xb,
    stride_xn,
    stride_xk,
    K_SLICE: tl.constexpr,
):
    """Backward substitution U x = y with df64 accumulation (no-fp64 backend).
    U, Y are the (hi, lo) df64 pairs; writes the df64 solution (X hi/lo).
    One program per K_SLICE-column group of the RHS.

    gcu400: same two rules as forward_substitution above — laundered products
    and K_SLICE-wide vector accumulation (the scalar form folds TwoSum's
    residual chain away)."""
    pid_batch = tl.program_id(0)
    pid_k = tl.program_id(1)
    col_start = pid_k * K_SLICE
    if col_start >= n:
        return
    col_offs = col_start + tl.arange(0, K_SLICE)
    col_mask = col_offs < n
    scr = (
        SCR + (pid_batch * tl.num_programs(1) + pid_k) * K_SLICE + tl.arange(0, K_SLICE)
    )
    Up = U_ptr + pid_batch * stride_ub
    U2p = U_l_ptr + pid_batch * stride_u2b
    Yp = Y_ptr + pid_batch * stride_yb
    Y2p = Y_l_ptr + pid_batch * stride_yb
    Xp = X_ptr + pid_batch * stride_xb
    X2p = X_l_ptr + pid_batch * stride_xb
    for i in range(n - 1, -1, -1):
        y_h = tl.load(
            Yp + i * stride_yn + col_offs * stride_yk, mask=col_mask, other=0.0
        )
        y_l = tl.load(
            Y2p + i * stride_yn + col_offs * stride_yk, mask=col_mask, other=0.0
        )
        acc_h = tl.zeros((K_SLICE,), dtype=tl.float32)
        acc_l = tl.zeros((K_SLICE,), dtype=tl.float32)
        for j in range(i + 1, n):
            u_h = tl.load(Up + i * stride_un + j * stride_uk)
            u_l = tl.load(U2p + i * stride_u2n + j * stride_u2k)
            x_j = tl.load(
                Xp + j * stride_xn + col_offs * stride_xk, mask=col_mask, other=0.0
            )
            x_j_l = tl.load(
                X2p + j * stride_xn + col_offs * stride_xk, mask=col_mask, other=0.0
            )
            th, tl2 = _df64_mul_ds(u_h, u_l, x_j, x_j_l)
            tl.store(scr, th, mask=col_mask)
            th_clean = tl.load(scr, mask=col_mask, other=0.0)
            acc_h, acc_l = _df64_add(acc_h, acc_l, th_clean, tl2)
        u_h = tl.load(Up + i * stride_un + i * stride_uk)
        u_l = tl.load(U2p + i * stride_u2n + i * stride_u2k)
        # x_val = (y_val - acc) / u_ii
        nh, nl = _df64_add(y_h, y_l, -acc_h, -acc_l)
        xh, xl = _df64_div_ds(nh, nl, u_h, u_l)
        tl.store(
            Xp + i * stride_xn + col_offs * stride_xk,
            xh.to(Xp.dtype.element_ty),
            mask=col_mask,
        )
        tl.store(
            X2p + i * stride_xn + col_offs * stride_xk,
            xl.to(Xp.dtype.element_ty),
            mask=col_mask,
        )


# ===========================================================================
# Blocked TRSM (_trsm_kernel): one program per K_SLICE-column group of the
# RHS, BLOCK_SIZE-row diagonal blocks solved by serial substitution followed
# by a tl.dot update of the remaining rows.  The per-block phases live in the
# two @triton.jit helpers above (triton inlines them before codegen, so they
# compile exactly as if written inline at the call site).
# ===========================================================================


@triton.jit
def _trsm_solve_register(
    A_ptr,
    B_ptr,
    INV_ptr,
    pid,
    stride_a_n,
    stride_b_k,
    blk_start,
    blk_end,
    blk_sz,
    a_cols,
    xr,
    col_offs,
    col_mask,
    BLOCK_SIZE: tl.constexpr,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
):
    """Register-chain solve variant of _trsm_kernel's diagonal-block phase:
    the block's X stays in registers (x_all) across the serial row chain and
    is returned for the update phase."""
    # The block's X stays in REGISTERS across the serial row chain: each
    # row solves against the register tile and writes it back in place,
    # so the per-row step needs no global reload of the whole block.
    # The solve value is still stored to B (the update phase and the
    # next block read it), but the register tile is the source for the
    # next row's dot.
    x_all = tl.load(
        B_ptr + (blk_start + xr) * stride_b_k + col_offs[None, :],
        mask=(xr < blk_sz) & col_mask[None, :],
        other=0.0,
    ).to(A_ptr.dtype.element_ty)
    for r_idx in range(blk_sz):
        row = blk_end - 1 - r_idx if UPPER else blk_start + r_idx
        row_rel = row - blk_start

        # Row of A restricted to the block's triangle.
        a_row = tl.load(
            A_ptr + row * stride_a_n + blk_start + a_cols,
            mask=a_cols < blk_sz,
            other=0.0,
        )
        if UPPER:
            a_row = tl.where(a_cols > row_rel, a_row, 0.0)
        else:
            a_row = tl.where(a_cols < row_rel, a_row, 0.0)

        # Dot against the register tile; the a_row mask selects the
        # already solved rows.  The cross-thread reduction synchronises
        # within the program, so no debug_barrier is needed between
        # rows.
        x_sum = tl.sum(a_row[:, None] * x_all, axis=0)

        x_vals = (
            tl.load(
                B_ptr + row * stride_b_k + col_offs,
                mask=col_mask,
                other=0.0,
            )
            - x_sum
        )
        if not UNIT:
            inv_d = tl.load(INV_ptr + pid * BLOCK_SIZE + row_rel)
            x_vals *= inv_d
        x_all = tl.where((xr == row_rel) & col_mask[None, :], x_vals[None, :], x_all)
        tl.store(B_ptr + row * stride_b_k + col_offs, x_vals, mask=col_mask)
    return x_all


@triton.jit
def _trsm_update_register(
    A_ptr,
    B_ptr,
    stride_a_n,
    stride_b_k,
    blk_start,
    blk_sz,
    M_REM,
    rem_s,
    bound,
    x_all,
    a_cols,
    rr,
    col_offs,
    col_mask,
    BM: tl.constexpr,
):
    """Update phase of _trsm_kernel: reuses the register tile x_all as the
    X panel and accumulates the update gemm in fp64 (fp32 operands kept in
    fp32 storage)."""
    # Reuse the register tile (x_all) as the X panel.
    for m_start in range(0, M_REM, BM):
        rm = rem_s + m_start + rr
        mask_m = rm < bound
        a_sub = tl.load(
            A_ptr + rm[:, None] * stride_a_n + (blk_start + a_cols)[None, :],
            mask=mask_m[:, None] & (a_cols[None, :] < blk_sz),
            other=0.0,
        )
        if _HAS_FP64_C:
            acc = tl.dot(
                a_sub.to(tl.float64),
                x_all.to(tl.float64),
                allow_tf32=False,
            )
            acc = acc.to(A_ptr.dtype.element_ty)
        else:
            # gcu400: no fp64 datapath -- accumulate the update gemm in the
            # operand dtype (fp32) instead of the illegal fp64 extension.
            acc = tl.dot(a_sub, x_all, allow_tf32=False)
        b_base = B_ptr + rm[:, None] * stride_b_k + col_offs[None, :]
        b_curr = tl.load(b_base, mask=mask_m[:, None] & col_mask[None, :], other=0.0)
        b_curr = b_curr.to(acc.dtype) - acc
        tl.store(b_base, b_curr, mask=mask_m[:, None] & col_mask[None, :])


@libentry()
@triton.jit
def _trsm_kernel(
    A_ptr,
    B_ptr,
    INV_ptr,
    N,
    K,
    stride_a_n,
    stride_b_k,
    BLOCK_SIZE: tl.constexpr,
    K_SLICE: tl.constexpr,
    BM: tl.constexpr,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
):
    """Blocked triangular solve A X = B in place (B <- X), one program per
    K_SLICE-column group of the RHS.

    Rows are processed in BLOCK_SIZE blocks.  The diagonal block is solved by
    serial forward/backward substitution (row-by-row, parallel across the
    K_SLICE columns), then the remaining rows are updated with a tl.dot gemm —
    every data dependency stays within a single program, so the kernel is
    barrier-free.  This replaces the (batch, n)-grid scalar substitution
    kernels, whose one-program-per-column serial O(n^2) loop was the dominant
    cost of the negative-power path (~77 ms per solve at n=1024 vs ~1 ms
    here).
    """
    pid = tl.program_id(0)
    col_start = pid * K_SLICE
    if col_start >= K:
        return

    num_blocks = tl.cdiv(N, BLOCK_SIZE)

    a_cols = tl.arange(0, BLOCK_SIZE)
    x_rows = tl.arange(0, BLOCK_SIZE)
    x_kcols = tl.arange(0, K_SLICE)
    xr = tl.broadcast_to(x_rows[:, None], (BLOCK_SIZE, K_SLICE))
    col_offs = col_start + x_kcols
    col_mask = col_offs < K
    rr = tl.arange(0, BM)

    for block_idx in range(num_blocks):
        bk = block_idx if not UPPER else num_blocks - 1 - block_idx
        blk_start = bk * BLOCK_SIZE
        blk_end = tl.minimum(blk_start + BLOCK_SIZE, N)
        blk_sz = blk_end - blk_start

        # ═══ Diagonal block: serial substitution over rows ═══
        # Pre-compute diagonal reciprocals (division out of the serial chain).
        if not UNIT:
            diag_vals = tl.load(
                A_ptr + (blk_start + a_cols) * stride_a_n + (blk_start + a_cols),
                mask=a_cols < blk_sz,
                other=1.0,
            )
            tl.store(
                INV_ptr + pid * BLOCK_SIZE + a_cols,
                1.0 / diag_vals,
                mask=a_cols < blk_sz,
            )

        # Serial solve of the diagonal block: the block's X stays in a
        # register tile (x_all) across the serial row chain.
        x_all = _trsm_solve_register(
            A_ptr,
            B_ptr,
            INV_ptr,
            pid,
            stride_a_n,
            stride_b_k,
            blk_start,
            blk_end,
            blk_sz,
            a_cols,
            xr,
            col_offs,
            col_mask,
            BLOCK_SIZE,
            UPPER,
            UNIT,
        )

        # ═══ Update: B[rest, kslice] -= A[rest, blk] @ X[blk, kslice] ═══
        need_update = tl.where(UPPER, bk > 0, blk_end < N)
        if need_update:
            M_REM = tl.where(UPPER, blk_start, N - blk_end)
            rem_s = tl.where(UPPER, 0, blk_end)
            bound = tl.where(UPPER, blk_start, N)
            _trsm_update_register(
                A_ptr,
                B_ptr,
                stride_a_n,
                stride_b_k,
                blk_start,
                blk_sz,
                M_REM,
                rem_s,
                bound,
                x_all,
                a_cols,
                rr,
                col_offs,
                col_mask,
                BM,
            )


def _trsm_solve_2d(A_tri, B, upper: bool, unitriangular: bool):
    """Solve a 2-D triangular system A_tri X = B in place, with ``_trsm_kernel``.

    Self-contained in this operator (no dependency on the shared triangular-solve
    op, whose persistent N>512 path also reuses one barrier counter across its
    batch loop and races on batched inputs).  The update gemm accumulates in
    fp64 (fp32 operands kept in fp32 storage); NVIDIA handles the K_SLICE=8
    fp64 dot fine.
    """
    if is_amd_radeon():
        # On Radeon _trsm_kernel's result depends on scheduling (wrong once
        # ~48+ programs run concurrently, and always wrong with 1 stage or an
        # extra barrier), so use the shared 2-D solve, which is exact there.
        from flag_gems.ops.linalg_solve_triangular import linalg_solve_triangular

        B.copy_(
            linalg_solve_triangular(
                A_tri, B, upper=upper, left=True, unitriangular=unitriangular
            )
        )
        return B
    if not _HAS_FP64:
        # gcu400: the in-file blocked TRSM kernel's update gemm has an fp32
        # branch (see _trsm_update_register) and the inverse only needs the
        # ~1e-6 fp32-accurate seed for the df64 Newton refinement that
        # follows, so run it directly instead of delegating to the shared
        # triangular-solve op (measured 2026-11-16: the shared op costs
        # ~6.9 ms of the 12.3 ms (256,256) n=-2 call; the blocked kernel is
        # a few hundred us there).
        n = A_tri.shape[0]
        k = B.shape[1]
        K_SLICE = 8
        BM = 128
        num_kslices = (k + K_SLICE - 1) // K_SLICE
        if unitriangular:
            inv = B
            unit_flag = True
        else:
            inv = torch.zeros(num_kslices * 32, dtype=A_tri.dtype, device=A_tri.device)
            unit_flag = False
        _trsm_kernel[(num_kslices,)](
            A_tri,
            B,
            inv,
            n,
            k,
            A_tri.stride(0),
            B.stride(0),
            32,
            K_SLICE,
            BM,
            upper,
            unit_flag,
            num_warps=4,
        )
        return B
    n = A_tri.shape[0]
    k = B.shape[1]
    K_SLICE = 8
    BM = 128
    num_kslices = (k + K_SLICE - 1) // K_SLICE
    if unitriangular:
        # INV_ptr is only dereferenced when UNIT is false — pass B as a dummy.
        inv = B
        unit_flag = True
    else:
        inv = torch.zeros(num_kslices * 32, dtype=A_tri.dtype, device=A_tri.device)
        unit_flag = False
    _trsm_kernel[(num_kslices,)](
        A_tri,
        B,
        inv,
        n,
        k,
        A_tri.stride(0),
        B.stride(0),
        32,
        K_SLICE,
        BM,
        upper,
        unit_flag,
        num_warps=4,
        # fp64 dot operands are staged through shared memory (8 bytes/element);
        # the 3-stage pipeline fits the 128x32 fp64 update tile on NVIDIA.
        num_stages=3,
    )
    return B


# ===========================================================================
# Solve / inverse assembly (host): LU factors + row permutation -> solve
# (linalg_lu_solve), fp64-accumulation Newton refinement of f32 inverses
# (_newton_refine), and the inverse entry point (_inverse, below the
# large-M LU section it dispatches to).
# ===========================================================================


def linalg_lu_solve(
    LU, perm, B, out=None, LU_L=None, use_df64=False, identity_rhs=False
):
    n = LU.shape[-1]
    k = B.shape[-1] if B.dim() > 1 else 1
    # The substitution / TRSM kernels read the PACKED LU directly (forward uses
    # the unit lower triangle, backward the upper triangle and diagonal) — no
    # separate L = tril(LU)+I / U = triu(LU) tensors are built.

    if use_df64 and LU_L is not None:
        if out is None:
            X = torch.empty_like(B)
        else:
            X = out

        def _batch_stride(t):
            """Batch stride of a matrix tensor (0 for a single matrix)."""
            return t.stride(-3) if t.dim() >= 3 else 0

        batch = 1
        for d in LU.shape[:-2]:
            batch *= d

        # The permuted-identity RHS (inverse path) is built inside the
        # forward kernel straight from ``perm`` — no eye tensor, no gather
        # kernel and no int64 perm cast (2026-11-16).  ``B`` still provides
        # the RHS pointer + shapes for the IDENTITY_RHS=False arm.
        P_B = B
        perm_arg = perm
        if perm_arg.dim() == 1:
            perm_arg = perm_arg.unsqueeze(0)

        Y = torch.empty_like(P_B)
        Y_l = torch.empty_like(P_B)
        X_l = torch.empty_like(P_B)
        K_SLICE = 16
        num_kslices = (k + K_SLICE - 1) // K_SLICE
        # Per-program laundering slots (see the kernels' docstrings).
        scr = torch.empty(
            batch * num_kslices * K_SLICE, dtype=torch.float32, device=LU.device
        )
        forward_substitution_kernel_df64[(batch, num_kslices)](
            LU,
            LU_L,
            P_B,
            Y,
            Y_l,
            perm_arg,
            scr,
            n,
            _batch_stride(LU),
            LU.stride(-2),
            LU.stride(-1),
            _batch_stride(LU_L),
            LU_L.stride(-2),
            LU_L.stride(-1),
            _batch_stride(P_B),
            P_B.stride(-2) if P_B.dim() >= 2 else 0,
            P_B.stride(-1) if P_B.dim() >= 2 else 0,
            _batch_stride(Y),
            Y.stride(-2),
            Y.stride(-1),
            perm_arg.stride(-2) if perm_arg.dim() >= 2 else 0,
            K_SLICE=K_SLICE,
            IDENTITY_RHS=identity_rhs,
        )
        backward_substitution_kernel_df64[(batch, num_kslices)](
            LU,
            LU_L,
            Y,
            Y_l,
            X,
            X_l,
            scr,
            n,
            _batch_stride(LU),
            LU.stride(-2),
            LU.stride(-1),
            _batch_stride(LU_L),
            LU_L.stride(-2),
            LU_L.stride(-1),
            _batch_stride(Y),
            Y.stride(-2),
            Y.stride(-1),
            _batch_stride(X),
            X.stride(-2),
            X.stride(-1),
            K_SLICE=K_SLICE,
        )
        return X, X_l

    # A = P L U → solve L U X = Pᵀ B.  ``perm`` (GPU, from the LU kernel)
    # already encodes the forward IPIV row swaps; a single gather applies it —
    # no device→host copy, no per-row host loop.
    n_perm = B.shape[-2]
    bs = 1
    for d in B.shape[:-2]:
        bs *= d
    if bs == 1:
        perm_idx = perm if perm.dim() == 1 else perm[0]
        P_B = B[perm_idx[:n_perm]]
    else:
        # torch.gather requires an int64 index; the local LU kernel stores its
        # per-matrix permutation as int32, so upcast here (a cheap on-device
        # copy) to keep one gather path for both local and external LU perms.
        P_B = torch.gather(
            B.reshape(-1, n_perm, k),
            1,
            perm[:, :n_perm].to(torch.int64).unsqueeze(-1).expand(-1, n_perm, k),
        ).reshape(B.shape)
    # Batched tiled TRSM.  The old substitution kernels used a (batch, n)
    # grid — one program per RHS column doing a fully serial O(n^2) scalar
    # loop — ~77 ms per solve at n=1024 (the dominant cost of the whole
    # negative power).  The K-slice TRSM kernel is ~100x faster for the
    # same packed-LU input: the forward solve reads the unit lower
    # triangle, the backward solve the upper triangle + diagonal.
    #
    # fp64 path: LU/P_B are fp64 (fp32 negatives are upcast to fp64 before
    # the inverse), so the TRSM accumulates in fp64.  On no-fp64 backends
    # use_df64 selects the df64 kernels above instead.
    # Flatten the batch dimensions (LU/P_B may be 4-D, e.g. (2,3,M,M)) and
    # solve each matrix independently.
    lu_flat = LU.reshape(-1, LU.shape[-2], LU.shape[-1])
    pb_flat = P_B.reshape(-1, P_B.shape[-2], P_B.shape[-1])
    Xb = torch.empty_like(pb_flat)
    for b in range(pb_flat.shape[0]):
        Y = pb_flat[b].clone()
        _trsm_solve_2d(lu_flat[b], Y, upper=False, unitriangular=True)
        _trsm_solve_2d(lu_flat[b], Y, upper=True, unitriangular=False)
        Xb[b] = Y
    X = Xb.reshape(P_B.shape)

    return X


def _newton_refine(A: torch.Tensor, X: torch.Tensor, iters: int = 1) -> torch.Tensor:
    """Improve an approximate inverse X ≈ A⁻¹ via Newton iteration.

    X <- X(2I - A X) converges quadratically to A⁻¹.  For f32 inputs the LU
    factors are f32-stored (~1e-7 backward error), so the TRSM solve is only
    f32-accurate; the refinement accumulates in fp64 (the matmul operands are
    upcast for the dots) to reach the fp32-representable floor in one step.
    fp64 inputs are already accurate and refinement is a no-op by default.

    All arithmetic here is flag_gems Triton matmuls — no torch-native compute
    operators are used.
    """
    m = A.shape[-1]
    is_batched = A.dim() > 2
    A3 = A.reshape(-1, m, m).contiguous()
    X3 = X.reshape(-1, m, m).contiguous()
    # f32 storage + fp64 accumulation: the LU/TRSM run in fp32 (fp32-stored
    # factors), and the refinement upcasts to fp64 so the inverse is fp64-
    # accurate.  Keeping X in fp64 matters: an fp32-stored inverse's ~6e-8
    # error would amplify past the f32 atol once the result is raised to |n|.
    use_f64 = A3.dtype == torch.float32 and _HAS_FP64
    A64 = A3.double() if use_f64 else A3
    X64 = X3.double() if use_f64 else X3
    for _ in range(iters):
        tmp = _matmul(A64, X64)  # A X
        g = _two_I_minus(tmp)  # 2I - A X
        X64 = _matmul(X64, g)  # X(2I - A X)
    X64 = X64.reshape(A.shape) if is_batched else X64.squeeze(0)
    return X64


# ===========================================================================
# Parallel physical-layout blocked LU  (partial pivoting, self-contained)
#
# Standard getrf structure: rows are physically swapped during factorization so
# every read is contiguous (no perm-scatter).  The panel factor is parallelised
# across R row-groups with two soft barriers per column; the pivot application
# to the left/trailing columns is done by separate parallel kernels.  The LU is
# fp64-accurate for fp64 input (~1e-14 backward error), so the inverse from it
# needs no Newton refinement.
# ===========================================================================

_LU_PAR_R = 32
_LU_PAR_PANEL = 32
_LU_PAR_TILE_M = 64
_LU_PAR_TILE_N = 128


@triton.jit
def _lu_panel_par(
    LU_ptr,
    pivots_ptr,
    info_ptr,
    sval_ptr,
    srow_ptr,
    spiv_ptr,
    barrier_ptr,
    K0: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    PANEL: tl.constexpr,
    R: tl.constexpr,
    GROUP: tl.constexpr,
    COL_BLOCK: tl.constexpr,
):
    """Factor LU[K0:M, K0:K0+PANEL] with partial pivoting.  Grid (R, batch).

    Rows [K0, M) are split into R row-groups.  Per column jj (global j = K0+jj):
    each group contributes its local |max| of column jj -> barrier A -> the
    global pivot row p is reduced from the scratch -> the leader reads the pivot
    value and physically swaps rows j and p (panel columns) -> barrier B -> all
    groups scale / rank-1 update their rows.  Only the leader touches LU rows
    j/p during the swap, and the pivot value is broadcast via a scratch slot, so
    no group ever races on LU[p, j] with the swap.
    """
    pid_g = tl.program_id(0)
    pid_b = tl.program_id(1)
    rows = K0 + pid_g * GROUP + tl.arange(0, GROUP)
    rowmask = rows < M
    base = pid_b * M * N
    cols = tl.arange(0, COL_BLOCK)
    colmask = cols < PANEL

    sb = pid_b * (2 * R + 8)
    bA = barrier_ptr + pid_b * 8 + 0
    bB = barrier_ptr + pid_b * 8 + 1
    R_TOT: tl.constexpr = R
    RIDX = tl.arange(0, R)

    info_val = 0
    for jj in tl.range(0, PANEL):
        j = K0 + jj
        # 1. local max over this group's rows r >= j of |LU[r, j]|
        col_vals = tl.load(LU_ptr + base + rows * N + j, mask=rowmask, other=0.0)
        abs_col = tl.where(rows >= j, tl.abs(col_vals), -1.0)
        abs_col = tl.where(rowmask, abs_col, -1.0)
        loc_val = tl.max(abs_col, axis=0)
        loc_row = tl.min(tl.where(abs_col == loc_val, rows, M), axis=0)
        loc_row = tl.where(loc_val < 0.0, M + 1, loc_row)
        tl.store(sval_ptr + sb + pid_g, loc_val)
        tl.store(srow_ptr + sb + pid_g, loc_row)

        # 2. barrier A
        my = tl.atomic_add(bA, 1, sem="release")
        target = (my // R_TOT + 1) * R_TOT
        while tl.atomic_add(bA, 0, sem="acquire") < target:
            pass

        # 3. global pivot p (logical row)
        gm = tl.load(sval_ptr + sb + RIDX)
        gr = tl.load(srow_ptr + sb + RIDX)
        gv = tl.max(gm, axis=0)
        p = tl.min(tl.where(gm == gv, gr, M), axis=0)

        # 4. leader: read pivot value (before the swap), swap rows j and p in
        #    the panel columns, and broadcast pivot_val via a scratch slot.
        if pid_g == 0:
            pivot_val = tl.load(LU_ptr + base + p * N + j)
            tl.store(spiv_ptr + pid_b, pivot_val)
            if info_val == 0:
                if pivot_val == 0.0 or pivot_val != pivot_val:
                    info_val = j + 1
            if j != p:
                rj = tl.load(
                    LU_ptr + base + j * N + (K0 + cols), mask=colmask, other=0.0
                )
                rp = tl.load(
                    LU_ptr + base + p * N + (K0 + cols), mask=colmask, other=0.0
                )
                tl.store(LU_ptr + base + j * N + (K0 + cols), rp, mask=colmask)
                tl.store(LU_ptr + base + p * N + (K0 + cols), rj, mask=colmask)
        tl.store(pivots_ptr + pid_b * M + j, p)

        # 5. barrier B (orders the swap before the update and the next column)
        my = tl.atomic_add(bB, 1, sem="release")
        target = (my // R_TOT + 1) * R_TOT
        while tl.atomic_add(bB, 0, sem="acquire") < target:
            pass

        # 6. scale + rank-1 update for this group's rows (panel columns).
        pivot_val = tl.load(spiv_ptr + pid_b)
        u_row = tl.load(LU_ptr + base + j * N + (K0 + cols), mask=colmask, other=0.0)
        offs = base + rows[:, None] * N + (K0 + cols[None, :])
        mask2 = rowmask[:, None] & colmask[None, :]
        sl = tl.load(LU_ptr + offs, mask=mask2, other=0.0).to(LU_ptr.dtype.element_ty)
        col_vals = tl.sum(tl.where(cols[None, :] == jj, sl, 0.0), axis=1)
        scaled = _lu_scale_col(col_vals, pivot_val, rows > j)
        sl = tl.where((rows[:, None] > j) & (cols[None, :] == jj), scaled[:, None], sl)
        upd = (rows[:, None] > j) & (cols[None, :] > jj)
        sl = tl.where(upd, sl - scaled[:, None] * u_row[None, :], sl)
        tl.store(LU_ptr + offs, sl, mask=mask2)

    if pid_g == 0:
        # One launch per panel shares this ``info`` slot, and a panel *after*
        # the singular one finds no zero pivot of its own, so a plain store let
        # the last panel overwrite an earlier panel's report with 0 -- turning
        # a reported singular factor back into "no error".  Keep the first zero
        # pivot instead, as LAPACK/ATen do.
        prev = tl.load(info_ptr + pid_b)
        first = tl.where(
            (prev == 0) | ((info_val != 0) & (info_val < prev)), info_val, prev
        )
        tl.store(info_ptr + pid_b, first)


@triton.jit
def _lu_apply_left_par(
    LU_ptr,
    pivots_ptr,
    K0: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    PANEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Apply the panel's row swaps to the left columns [0, K0) of rows [K0, M).
    Grid: (col-tiles, batch).  Sequential over the PANEL pivots (with a
    debug_barrier so Triton cannot reorder the chained in-place swaps)."""
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    colmask = cols < K0
    base = pid_b * M * N
    for jj in tl.range(0, PANEL):
        j = K0 + jj
        p = tl.load(pivots_ptr + pid_b * M + j)
        if j != p:
            rj_off = base + j * N + cols
            rp_off = base + p * N + cols
            rj = tl.load(LU_ptr + rj_off, mask=colmask, other=0.0)
            rp = tl.load(LU_ptr + rp_off, mask=colmask, other=0.0)
            tl.store(LU_ptr + rj_off, rp, mask=colmask)
            tl.store(LU_ptr + rp_off, rj, mask=colmask)
            tl.debug_barrier()


@triton.jit
def _lu_swap_right_solve_par(
    LU_ptr,
    pivots_ptr,
    K0: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    PANEL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Apply the panel's row swaps to the trailing columns [K0+PANEL, N) of the
    panel rows [K0, K0+PANEL), then solve the U rows
    L[K0:K0+B] U = A[K0:K0+B, K0+B:N].  Grid: (col-tiles, batch)."""
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    cols = K0 + PANEL + pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    colmask = cols < N
    brows = tl.arange(0, BLOCK_M)
    base = pid_b * M * N

    # swap rows [K0, K0+PANEL) with their pivots in these columns
    for jj in tl.range(0, PANEL):
        j = K0 + jj
        p = tl.load(pivots_ptr + pid_b * M + j)
        if j != p:
            rj_off = base + j * N + cols
            rp_off = base + p * N + cols
            rj = tl.load(LU_ptr + rj_off, mask=colmask, other=0.0)
            rp = tl.load(LU_ptr + rp_off, mask=colmask, other=0.0)
            tl.store(LU_ptr + rj_off, rp, mask=colmask)
            tl.store(LU_ptr + rp_off, rj, mask=colmask)
            tl.debug_barrier()

    # solve U rows
    offs = base + (K0 + brows)[:, None] * N + cols[None, :]
    mask2 = colmask[None, :]
    vals = tl.load(LU_ptr + offs, mask=mask2, other=0.0).to(LU_ptr.dtype.element_ty)
    for jj in tl.range(0, PANEL):
        row_j = tl.sum(tl.where(brows[:, None] == jj, vals, 0.0), axis=0)
        l_off = base + (K0 + brows)[:, None] * N + (K0 + jj)
        l_col = tl.load(LU_ptr + l_off, mask=brows[:, None] < M, other=0.0).to(
            LU_ptr.dtype.element_ty
        )
        l_col = tl.where(brows[:, None] <= jj, 0.0, l_col)
        vals = tl.where(brows[:, None] > jj, vals - l_col * row_j[None, :], vals)
    tl.store(LU_ptr + offs, vals, mask=mask2)


@triton.jit
def _lu_trailing_update_par(
    LU_ptr,
    K0: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    PANEL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """A[K0+PANEL:M, K0+PANEL:N] -= L[K0+PANEL:M, K0:K0+PANEL] @ U[K0:K0+PANEL, K0+PANEL:N].
    Grid: (row-tiles, col-tiles, batch).  The dot accumulates in fp64 for
    accuracy, matching the rest of the fp64 inverse path."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    rows = K0 + PANEL + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = K0 + PANEL + pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    bidx = tl.arange(0, BLOCK_B)
    base = pid_b * M * N
    tile_offs = base + rows[:, None] * N + cols[None, :]
    tile_mask = (rows[:, None] < M) & (cols[None, :] < N)
    tile = tl.load(LU_ptr + tile_offs, mask=tile_mask, other=0.0).to(
        LU_ptr.dtype.element_ty
    )
    l_offs = base + rows[:, None] * N + (K0 + bidx[None, :])
    u_offs = base + (K0 + bidx[:, None]) * N + cols[None, :]
    l_mask = (rows[:, None] < M) & (bidx[None, :] < PANEL)
    u_mask = (bidx[:, None] < PANEL) & (cols[None, :] < N)
    l_vals = tl.load(LU_ptr + l_offs, mask=l_mask, other=0.0).to(
        LU_ptr.dtype.element_ty
    )
    u_vals = tl.load(LU_ptr + u_offs, mask=u_mask, other=0.0).to(
        LU_ptr.dtype.element_ty
    )
    update = tl.dot(l_vals.to(tl.float64), u_vals.to(tl.float64), allow_tf32=False).to(
        LU_ptr.dtype.element_ty
    )
    tl.store(LU_ptr + tile_offs, tile - update, mask=tile_mask)


def _lu_factor_parallel(A):
    """Parallel physical-layout blocked LU.  Returns (LU, pivots, info) with
    0-based IPIV pivots.  ``LU`` is fp64-accurate for fp64 input (~1e-14
    backward error), so the inverse built from it needs no Newton refinement."""
    R = _LU_PAR_R
    A = A.contiguous()
    M = A.shape[-1]
    N = A.shape[-1]
    batch = A.numel() // (M * N)
    LU = A.reshape(batch, M, N).clone()
    pivots = torch.empty(batch, M, dtype=torch.int32, device=A.device)
    info = torch.zeros(batch, dtype=torch.int32, device=A.device)
    sval = torch.zeros(batch * (2 * R + 8), dtype=torch.float32, device=A.device)
    srow = torch.zeros(batch * (2 * R + 8), dtype=torch.int32, device=A.device)
    spiv = torch.zeros(batch, dtype=A.dtype, device=A.device)
    barrier = torch.zeros(batch * 8, dtype=torch.int32, device=A.device)

    for k0 in range(0, N, _LU_PAR_PANEL):
        p = min(_LU_PAR_PANEL, N - k0)
        group = triton.next_power_of_2(triton.cdiv(M - k0, R))
        col_block = triton.next_power_of_2(p)
        _lu_panel_par[(R, batch)](
            LU,
            pivots,
            info,
            sval,
            srow,
            spiv,
            barrier,
            k0,
            M,
            N,
            p,
            R,
            group,
            col_block,
            num_warps=4,
        )
        if k0 > 0:
            _lu_apply_left_par[(triton.cdiv(k0, _LU_PAR_TILE_N), batch)](
                LU,
                pivots,
                k0,
                M,
                N,
                p,
                _LU_PAR_TILE_N,
                num_warps=4,
            )
        trailing_n = N - k0 - p
        if trailing_n > 0:
            _lu_swap_right_solve_par[(triton.cdiv(trailing_n, _LU_PAR_TILE_N), batch)](
                LU,
                pivots,
                k0,
                M,
                N,
                p,
                col_block,
                _LU_PAR_TILE_N,
                num_warps=4,
            )
            _lu_trailing_update_par[
                (
                    triton.cdiv(trailing_n, _LU_PAR_TILE_M),
                    triton.cdiv(trailing_n, _LU_PAR_TILE_N),
                    batch,
                )
            ](
                LU,
                k0,
                M,
                N,
                p,
                _LU_PAR_TILE_M,
                _LU_PAR_TILE_N,
                p,
                num_warps=4,
            )
    return LU.reshape(A.shape), pivots, info


@triton.jit
def _info_has_error_kernel(info_ptr, flag_ptr, total, BLOCK: tl.constexpr):
    """Add 1 to ``flag`` when any of this program's INFO entries is nonzero —
    a custom reduction replacing ``torch.any(info != 0)`` (which would call
    torch eq/any operators)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    v = tl.load(info_ptr + offs, mask=mask, other=0)
    bad = tl.sum(tl.where(mask & (v != 0), 1, 0))
    if bad > 0:
        tl.atomic_max(flag_ptr, 1)


def _info_has_error(info):
    """True when any LU INFO entry is nonzero (singular / failed
    factorization diagnostic).  The flag is written by the kernel above and
    read back with a single scalar copy."""
    total = info.numel()
    if total == 0:
        return False
    if total == 1:
        # Single-matrix case: the reduction kernel is redundant — read the
        # 4-byte entry directly (one launch less on the negative-power path,
        # measured ~20us of its ~310us (8,8) n=-2 call).
        return info.reshape(-1)[0].item() != 0
    flag = torch.zeros(1, dtype=torch.int32, device=info.device)
    BLOCK = 1024
    _info_has_error_kernel[(triton.cdiv(total, BLOCK),)](
        info.reshape(-1), flag, total, BLOCK=BLOCK
    )
    return flag.item() != 0


def _inverse(A: torch.Tensor, use_df64=False, A_l=None) -> torch.Tensor:
    """A⁻¹ entirely on flag_gems Triton kernels: LU factorization + solve.

    flag_gems has no linalg_inv op, and torch.linalg.inv under use_gems would
    dispatch into the registered LU stack (linalg_lu_factor_ex_out), so the
    factorization uses the flag_gems kernel directly and the solve runs the
    tiled TRSM op in ``linalg_lu_solve`` below.  ``use_df64`` selects the df64
    (double-single) kernels for no-fp64 backends.
    """
    LU, LU_L, pivots, info, perm = _lu_factor_ex_local(A, use_df64, A_l)
    if info is not None and _info_has_error(info):
        raise RuntimeError(
            "linalg_matrix_power: the input matrix is singular (LU factorization "
            "encountered a zero pivot)"
        )
    if use_df64 and LU_L is not None:
        # Local df64 LU path (M <= _LU_FACTOR_MAX): the solve's RHS is the
        # row-permuted identity, built inside the forward-substitution kernel
        # straight from ``perm`` — no eye tensor, no gather kernel, no int64
        # perm cast, and one kernel less on the critical path (2026-11-16).
        return linalg_lu_solve(LU, perm, A, LU_L=LU_L, use_df64=True, identity_rhs=True)
    eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
    if A.ndim > 2:
        eye = eye.expand(A.shape[:-2] + (A.shape[-1], A.shape[-1])).contiguous()
    res = linalg_lu_solve(LU, perm, eye, LU_L=LU_L, use_df64=use_df64)
    if use_df64:
        return res  # (X, X_l) df64 pair
    # f32 inputs compute the inverse in f32 (fp32 storage + fp64 accumulation in
    # the LU/TRSM updates); the fp32-stored LU factors limit the TRSM solve to
    # ~1e-7 accuracy, so one fp64-accumulation Newton step brings the inverse to
    # the fp32-representable floor (~6e-8) — needed to meet the f32 tolerances
    # once the result is raised to the |n|th power.  fp64 inputs need no
    # refinement (the parallel LU is fp64-accurate).
    if A.dtype == torch.float32:
        # One step suffices for small M (the local fp64-accumulating LU is more
        # accurate); the fp32-stored parallel LU for large M has ~1e-6 backward
        # error, so a second step is needed to avoid a marginal element once the
        # inverse is raised to |n|.
        iters = 1 if A.shape[-1] <= 512 else 2
        if not _HAS_FP64:
            # fp32-only refinement converges to the fp32 floor, which is then
            # raised to |n|: one extra step per size class (measured: (32,32)
            # n=-8 and (1024,1024) n=-31 miss tolerance with the H20 counts).
            iters += 1
        res = _newton_refine(A, res, iters=iters)
    return res


def _eye_like(A: torch.Tensor) -> torch.Tensor:
    m = A.shape[-1]
    shape = A.shape
    # CPU tensors (the n==0/n==1 paths run before the device check) keep the
    # factory path; on the flag_gems device a one-launch fill kernel replaces
    # it - torch.eye dispatches to the flag_gems eye op there, whose kernel is
    # ~4x slower than this fill at the small n==0 shapes (measured 2026-11-16:
    # (32,32) 37us vs 8us) and adds an extra copy when writing into out=.
    if A.device.type != flag_gems.device:
        eye = torch.eye(m, dtype=A.dtype, device=A.device)
        if len(shape) > 2:
            eye = eye.expand(shape[:-2] + (m, m)).clone()
        return eye
    eye = torch.empty(shape, dtype=A.dtype, device=A.device)
    total = eye.numel()
    if total:
        _eye_fill_kernel[(triton.cdiv(total, 1024),)](eye, m, total, BLOCK=1024)
    return eye


@libentry()
@triton.jit
def _eye_fill_kernel(OUT, M, total, BLOCK: tl.constexpr):
    """out = identity over the trailing (M, M) matrices, flat elementwise."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    within = offs % (M * M)
    i = within // M
    j = within % M
    val = tl.where(i == j, 1.0, 0.0).to(OUT.dtype.element_ty)
    tl.store(OUT + offs, val, mask=mask)


def _eye_into(out: torch.Tensor) -> torch.Tensor:
    """Identity written directly into a caller-provided ``out`` (contiguous,
    matching dtype) with a single kernel - the n==0 out= path then needs no
    extra tensor and no copy_ launch."""
    m = out.shape[-1]
    total = out.numel()
    if total:
        _eye_fill_kernel[(triton.cdiv(total, 1024),)](out, m, total, BLOCK=1024)
    return out


# ===========================================================================
# Main entry point
# ===========================================================================


def linalg_matrix_power(
    A: torch.Tensor,
    n: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_MATRIX_POWER")

    # ---- validation ----
    shape = A.shape
    if len(shape) < 2:
        raise RuntimeError(
            f"linalg_matrix_power: A must be at least 2-D, got shape {shape}"
        )
    m, k = shape[-2], shape[-1]
    if m != k:
        raise RuntimeError(f"linalg_matrix_power: A must be square, got ({m}, {k})")
    if not isinstance(n, int):
        raise TypeError(f"linalg_matrix_power: n must be int, got {type(n).__name__}")
    if A.dtype not in (torch.float32, torch.float64):
        raise RuntimeError(
            f"linalg_matrix_power: flag_gems supports only float32 and float64, "
            f"got {A.dtype}"
        )

    # ---- n == 0 ----
    if n == 0:
        if out is not None and (
            out.is_contiguous() and out.dtype == A.dtype and out.device == A.device
        ):
            # Single fill kernel straight into the caller's out tensor.
            return _eye_into(out)
        eye = _eye_like(A)
        if out is not None:
            out.copy_(eye)
            return out
        return eye

    # ---- n == 1: A¹ = A — plain copy, no computation / kernel launch ----
    if n == 1:
        if out is not None:
            out.copy_(A)
            return out
        return A.clone()

    # ---- flag_gems Triton kernels are CUDA-only; n==0/n==1 above work on any
    # device, every computational path below requires the flag_gems device. ----
    if A.device.type != flag_gems.device:
        raise RuntimeError(
            f"linalg_matrix_power: flag_gems supports only {flag_gems.device}, "
            f"got {A.device}"
        )

    # ---- negative n ----
    upcast = False
    if n < 0:
        if not _HAS_FP64 and A.dtype == torch.float32:
            # gcu400: no fp64 datapath.  An all-fp32 negative chain cannot hold
            # the |n|-th power of a cond-80 inverse — the fp32 dot's
            # cancellation error amplifies to rel 2.6e-5 at (32,32) n=-8,
            # 8.3e-3 at (256,256) n=-8 and 1.7 at (1024,1024) n=-8 (measured
            # 2026-11-12), far over the 1.3e-6 fp32 rtol — so fp32 negatives
            # run the df64 (double-single) route used by the other no-fp64
            # backends (see the iluvatar/thead overrides): a df64 inverse, then
            # the power chain on the error-free df64 products with exact
            # power-of-two rescaling, so every intermediate stays inside fp32
            # range and the final fp32 cast keeps the correct +/-inf sign.
            k = -n
            inv = _inverse(A, use_df64=True)
            if isinstance(inv, tuple):
                # M <= 64: the local df64 LU returns a (hi, lo) inverse pair;
                # the power kernel pre-scales in-kernel (so binary
                # exponentiation never overflows mid-chain and NaN -> inf
                # fallback keeps the sign on negative entries) and recombines
                # (hi + lo) * 2**er with a chunked, sign-correct scale-back
                # right in its epilogue — no host round-trip (2026-11-16).
                Xh, Xl = inv
                res = _matrix_power_df64(Xh, Xl, k, m, shape)
            else:
                # M > 64: the external fp32 LU has no df64 low part, so the
                # TRSM inverse (~1e-6) is refined into a df64 pair with the
                # error-free 2X - XAX Newton step, then raised to |n| on the
                # rescaled df64 GEMM chain.  One Newton step reaches ~6e-12
                # residual from the fp32 seed (measured 2026-11-16: 5.8e-12
                # at 256) and is enough up to 512; above that the larger LU
                # cancellation leaves a couple of marginal entries once the
                # result is raised to |n| ((1024,1024) n=-8: 2/1048576 at
                # 5.2e-6 rel vs the 1.3e-6 rtol, measured), so those sizes
                # keep the second polishing step.
                iters = 1 if m <= 512 else 2
                Xh, Xl = _inverse_df64_large(A, inv, iters=iters)
                res = _matrix_power_df64_large(Xh, Xl, k, shape)
            if out is not None:
                out.copy_(res)
                return out
            return res
        # f32 negatives: matrices above 512 use the f32-compute path — the
        # inverse is computed in f32 (fp32 storage + fp64 accumulation in the
        # LU/TRSM updates, fp64-accumulation Newton refinement), which is faster
        # once the barrier-bound LU is amortised.  Smaller f32 matrices keep the
        # fp64 upcast (the refinement overhead is not amortised there).
        # The power (A⁻¹)^|n| always runs in fp64 and the result is cast to f32.
        upcast = A.dtype == torch.float32 and _HAS_FP64
        if upcast and A.shape[-1] <= 512:
            A = A.double()
        A = _inverse(A)
        n = -n
        if upcast:
            A = A.double()

    # ---- n == 2, 3: fast paths for large M ----
    # mm/bmm kernels take at most 3-D inputs, so flatten deeper batch dims
    # (e.g. (b1, b2, M, M)) and reshape the result back to the input shape.
    if A.dim() > 3:
        fast_A = A.reshape(-1, m, m)
    else:
        fast_A = A
    if n == 2 and m > TRITON_THRESHOLD:
        r = _matmul(fast_A, fast_A)
        if A.dim() > 3:
            r = r.reshape(shape)
        if upcast:
            r = r.float()
        if out is not None:
            out.copy_(r)
            return out
        return r
    if n == 3 and m > TRITON_THRESHOLD:
        r = _matmul(_matmul(fast_A, fast_A), fast_A)
        if A.dim() > 3:
            r = r.reshape(shape)
        if upcast:
            r = r.float()
        if out is not None:
            out.copy_(r)
            return out
        return r

    # ---- flatten batch ----
    if len(shape) > 2:
        A_flat = A.reshape(-1, m, m)
    else:
        A_flat = A.unsqueeze(0)
    batch_size = A_flat.shape[0]
    batch_stride = m * m

    if out is not None:
        if upcast:
            # fp64 compute buffer (the kernels produce fp64); cast to fp32 out
            # at the end.
            out_flat = torch.empty(
                batch_size, m, m, dtype=torch.float64, device=A.device
            )
        else:
            out_flat = out.reshape(-1, m, m)
    else:
        out_flat = torch.empty(batch_size, m, m, dtype=A.dtype, device=A.device)

    # ---- dispatch ----
    if m <= SINGLE_TILE_MAX and A.device.type == flag_gems.device:
        # Tier 1: single-program fused (M <= 32).  tl.dot in sweet spot.
        BLOCK = max(triton.next_power_of_2(m), 16)
        _single_tile_kernel[(batch_size,)](
            A_flat,
            out_flat,
            m,
            n,
            batch_stride,
            BLOCK=BLOCK,
        )

    elif m <= TILED_MAX and A.device.type == flag_gems.device:
        # Tier 2: single-tile (33 <= M <= 64).
        # Grid-sync barrier overhead (~5 us/barrier × 3) exceeds the
        # single-SM tl.dot(64,64) time for 4-tile grids.  CUDA graph
        # memcpy overhead (~5 us × 3 copies) also dominates for M≤64.
        BLOCK = max(triton.next_power_of_2(m), 16)
        _single_tile_kernel[(batch_size,)](
            A_flat,
            out_flat,
            m,
            n,
            batch_stride,
            BLOCK=BLOCK,
        )

    elif m <= GRID_SYNC_MAX and A.device.type == flag_gems.device:
        # Tier 3: grid-level sync fused (65 <= M <= GRID_SYNC_MAX).
        TILES = triton.cdiv(m, TILE)
        # Fresh buffers per call: the kernel's Step 0 fully overwrites every
        # scratch slot it reads, and the round-based barrier logic works from a
        # zero-initialized counter (0 is a multiple of n_total), so nothing
        # needs to persist across calls.  Allocating fresh also keeps concurrent
        # calls on different streams from racing on shared buffers, and avoids
        # an ever-growing barrier counter that could overflow int32.
        scratch = torch.empty(4 * batch_size, m, m, dtype=A.dtype, device=A.device)
        barrier = torch.zeros(batch_size * 64, dtype=torch.int32, device=A.device)
        _grid_sync_kernel[(batch_size, TILES, TILES)](
            A_flat,
            out_flat,
            scratch,
            barrier,
            m,
            n,
            batch_stride,
            TILE_BLOCK=TILE,
            TILES=TILES,
        )

    else:
        # M > 256: host-side binary exponentiation with the flag_gems Triton
        # matmul kernels (mm for 2D, bmm for batched), one launch per step.
        is_batched = batch_size > 1
        z = A_flat if is_batched else A_flat.squeeze(0)
        result = None
        n_remaining = n
        while n_remaining > 0:
            if n_remaining & 1:
                result = z if result is None else _matmul(result, z)
            n_remaining >>= 1
            if n_remaining > 0:
                z = _matmul(z, z)
        if is_batched:
            out_flat.copy_(result)
        else:
            out_flat.squeeze_(0).copy_(result)

    # ---- reshape back ----
    if upcast:
        out_flat = out_flat.float()
    if len(shape) > 2:
        out_flat = out_flat.reshape(shape)
    else:
        out_flat = out_flat.squeeze(0)

    if out is not None:
        if upcast:
            out.copy_(out_flat)
        return out
    return out_flat


def _resolve_linalg_matrix_power_out_args(out):
    if out is None:
        raise TypeError(
            "linalg_matrix_power(): out must be provided for the out variant"
        )
    return out


def linalg_matrix_power_out(
    A: torch.Tensor, n: int, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Out variant of :func:`linalg_matrix_power` (aten ``linalg_matrix_power.out``).

    ``linalg_matrix_power`` already writes into ``out`` in place and returns it,
    so this resolves the required ``out`` tensor and delegates — kept as a
    separate entry point so the ``*.out`` dispatcher key routes through flag_gems
    rather than falling back to torch's native (compute) implementation.
    """
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_MATRIX_POWER_OUT")
    out_resolved = _resolve_linalg_matrix_power_out_args(out)
    return linalg_matrix_power(A, n, out=out_resolved)
