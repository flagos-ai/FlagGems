"""int8 weight-only quantized matmul (weight_int8pack_mm) in Triton.

out[m, n] = (sum_k A[m, k] * B[n, k]) * scales[n]

A: (M, K) float (bf16 / fp16 / fp32)
B: int8, torchao-style packed weight of shape (N, K) (K contiguous)
scales: (N,)
out: (M, N), dtype == A.dtype
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# kernel
# ---------------------------------------------------------------------------
_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=4, num_stages=3),
    triton.Config({}, num_warps=8, num_stages=3),
    triton.Config({}, num_warps=8, num_stages=4),
    triton.Config({}, num_warps=4, num_stages=5),
]


@triton.autotune(configs=_AUTOTUNE_CONFIGS, key=["BLOCK_M", "BLOCK_N", "A_DTYPE"])
@triton.jit
def _win8_kernel(
    A_ptr,
    B_ptr,
    S_ptr,
    C_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_sn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    B_K_CONTIG: tl.constexpr,
    EVEN_K: tl.constexpr,
    A_DTYPE: tl.constexpr,
    C_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # grouped program ordering: consecutive pid_m tiles share the same B panel
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m_raw = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_raw = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = offs_m_raw % M
    offs_n = offs_n_raw % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    if B_K_CONTIG:
        b_ptrs = B_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk
    else:
        b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            k_rem = K - k * BLOCK_K
            m_a = offs_k[None, :] < k_rem
            a = tl.load(a_ptrs, mask=m_a, other=0.0)
            if B_K_CONTIG:
                m_b = offs_k[None, :] < k_rem
            else:
                m_b = offs_k[:, None] < k_rem
            b = tl.load(b_ptrs, mask=m_b, other=0)
        if B_K_CONTIG:
            bt = tl.trans(b.to(a.dtype))
        else:
            bt = b.to(a.dtype)
        if A_DTYPE == 2:
            acc = tl.dot(a, bt, acc, input_precision="ieee")
        else:
            acc = tl.dot(a, bt, acc)
        a_ptrs += BLOCK_K * stride_ak
        if B_K_CONTIG:
            b_ptrs += BLOCK_K * stride_bk
        else:
            b_ptrs += BLOCK_K * stride_bk

    s = tl.load(S_ptr + offs_n * stride_sn).to(tl.float32)
    res = acc * s[None, :]

    store_mask = (offs_m_raw[:, None] < M) & (offs_n_raw[None, :] < N)
    c_ptrs = C_ptr + offs_m_raw[:, None] * stride_cm + offs_n_raw[None, :] * stride_cn
    if C_DTYPE == 0:
        tl.store(c_ptrs, res.to(tl.bfloat16), mask=store_mask)
    elif C_DTYPE == 1:
        tl.store(c_ptrs, res.to(tl.float16), mask=store_mask)
    else:
        tl.store(c_ptrs, res.to(tl.float32), mask=store_mask)


@triton.jit
def _win8_split_kernel(
    A_ptr,
    B_ptr,
    P_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_pm,
    stride_pn,
    stride_ps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    B_K_CONTIG: tl.constexpr,
    A_DTYPE: tl.constexpr,
    K_CHUNK: tl.constexpr,
    N_ITER: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_s = tl.program_id(1)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m_raw = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_raw = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = offs_m_raw % M
    offs_n = offs_n_raw % N
    offs_k = tl.arange(0, BLOCK_K)
    k_start = pid_s * K_CHUNK

    a_ptrs = (
        A_ptr + offs_m[:, None] * stride_am + (k_start + offs_k)[None, :] * stride_ak
    )
    if B_K_CONTIG:
        b_ptrs = (
            B_ptr
            + offs_n[:, None] * stride_bn
            + (k_start + offs_k)[None, :] * stride_bk
        )
    else:
        b_ptrs = (
            B_ptr
            + (k_start + offs_k)[:, None] * stride_bk
            + offs_n[None, :] * stride_bn
        )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, N_ITER):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        if B_K_CONTIG:
            bt = tl.trans(b.to(a.dtype))
        else:
            bt = b.to(a.dtype)
        if A_DTYPE == 2:
            acc = tl.dot(a, bt, acc, input_precision="ieee")
        else:
            acc = tl.dot(a, bt, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    pmask = (offs_m_raw[:, None] < M) & (offs_n_raw[None, :] < N)
    p_ptrs = (
        P_ptr
        + pid_s * stride_ps
        + offs_m_raw[:, None] * stride_pm
        + offs_n_raw[None, :] * stride_pn
    )
    tl.store(p_ptrs, acc, mask=pmask)


@triton.jit
def _win8_reduce_kernel(
    P_ptr,
    S_ptr,
    C_ptr,
    M,
    N,
    stride_pm,
    stride_pn,
    stride_ps,
    stride_sn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    C_DTYPE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    p_ptrs = P_ptr + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for sp in tl.static_range(SPLITS):
        acc += tl.load(p_ptrs + sp * stride_ps, mask=mask, other=0.0)

    sc = tl.load(S_ptr + offs_n * stride_sn, mask=offs_n < N, other=0.0).to(tl.float32)
    res = acc * sc[None, :]
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    if C_DTYPE == 0:
        tl.store(c_ptrs, res.to(tl.bfloat16), mask=mask)
    elif C_DTYPE == 1:
        tl.store(c_ptrs, res.to(tl.float16), mask=mask)
    else:
        tl.store(c_ptrs, res.to(tl.float32), mask=mask)


# ---------------------------------------------------------------------------
# host wrapper
# ---------------------------------------------------------------------------
def _dtype_flag(dt):
    if dt == torch.bfloat16:
        return 0
    if dt == torch.float16:
        return 1
    return 2


_TARGET_PROGRAMS = 128  # ~2 waves on the 60-SM device; per-program rate is low


def _pick_config(M, N, K):
    # MMA throughput scales with the row count of the tl.dot tile, so the cost
    # of a shape is ceil(M/BLOCK_M) * (padded tile work). Take the smallest
    # BLOCK_M that still covers M in a single row tile: mt == 1 is the optimum.
    if M <= 16:
        block_m, block_k, warps, stages = 16, 128, 4, 3
    elif M <= 32:
        block_m, block_k, warps, stages = 32, 64, 4, 3
    elif M <= 64:
        block_m, block_k, warps, stages = 64, 64, 8, 3
    else:
        block_m, block_k, warps, stages = 128, 64, 8, 2
    mt = triton.cdiv(M, block_m)
    # Redundant A row-panel traffic costs (2*BLOCK_M/BLOCK_N) x the weight
    # stream, so widen BLOCK_N where the regime can afford the accumulator:
    # BLOCK_M=32/64 measured +13..23% at BLOCK_N=128, while BLOCK_M=128 with
    # BLOCK_N=128 builds a 16384-element fp32 tile that spills and lost 40%.
    if block_m <= 16:
        block_n = 128 if mt * triton.cdiv(N, 128) >= _TARGET_PROGRAMS else 64
    elif block_m == 32:
        # keep the narrow tile only when it already fills the device alone
        block_n = 64 if mt * triton.cdiv(N, 64) >= _TARGET_PROGRAMS else 128
    elif block_m == 64:
        block_n = 128
    else:
        block_n = 64
    tiles = mt * triton.cdiv(N, block_n)
    # Split the K reduction only when the tile shape cannot fill the device.
    # The split is exact (SPLITS divides K/BLOCK_K) so the inner loop stays
    # maskless with a constant trip count. BLOCK_K=64 exposes more split
    # factors for K values whose block count is only divisible by 2.
    splits = 1
    if tiles < _TARGET_PROGRAMS:
        for cand_k in (block_k, 64):
            if splits > 1:
                break
            if (K % cand_k) != 0:
                continue
            nblk = K // cand_k
            for cand in (2, 4, 8):
                if nblk % cand == 0 and tiles * cand >= _TARGET_PROGRAMS:
                    splits = cand
                    block_k = cand_k
                    break
    group_m = 8 if mt > 1 else 1
    return block_m, block_n, block_k, warps, stages, group_m, splits


def weight_int8pack_mm(A, B, scales, out=None):
    logger.debug("GEMS_MTHREADS WEIGHT_INT8PACK_MM")
    M, K = A.shape
    if B.dim() != 2:
        B = B.reshape(B.shape[0], -1)
    if B.shape[1] == K:
        N = B.shape[0]
        stride_bn, stride_bk = B.stride(0), B.stride(1)
    else:
        N = B.shape[1]
        stride_bn, stride_bk = B.stride(1), B.stride(0)
    b_k_contig = stride_bk == 1

    if out is None:
        C = torch.empty((M, N), device=A.device, dtype=A.dtype)
    else:
        C = out

    s = scales
    if s.dim() != 1:
        s = s.reshape(-1)

    BLOCK_M, BLOCK_N, BLOCK_K, warps, stages, group_m, splits = _pick_config(M, N, K)
    a_dtype = _dtype_flag(A.dtype)
    c_dtype = _dtype_flag(C.dtype)
    mt = triton.cdiv(M, BLOCK_M)
    nt = triton.cdiv(N, BLOCK_N)

    if splits == 1:
        _win8_kernel[(mt * nt,)](
            A,
            B,
            s,
            C,
            M,
            N,
            K,
            A.stride(0),
            A.stride(1),
            stride_bn,
            stride_bk,
            s.stride(0),
            C.stride(0),
            C.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            GROUP_M=group_m,
            B_K_CONTIG=b_k_contig,
            EVEN_K=(K % BLOCK_K) == 0,
            A_DTYPE=a_dtype,
            C_DTYPE=c_dtype,
        )
        return C

    partial = torch.empty((splits, M, N), device=A.device, dtype=torch.float32)
    _win8_split_kernel[(mt * nt, splits)](
        A,
        B,
        partial,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        stride_bn,
        stride_bk,
        partial.stride(1),
        partial.stride(2),
        partial.stride(0),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=group_m,
        B_K_CONTIG=b_k_contig,
        A_DTYPE=a_dtype,
        K_CHUNK=K // splits,
        N_ITER=K // splits // BLOCK_K,
        num_warps=warps,
        num_stages=stages,
    )
    # Small tiles keep the reducer far inside the register budget: a 64x128
    # fp32 tile with 4 warps spilled and ran at ~1.3 GB/s in an earlier round.
    red_m = 16
    red_n = 64
    _win8_reduce_kernel[(triton.cdiv(M, red_m), triton.cdiv(N, red_n))](
        partial,
        s,
        C,
        M,
        N,
        partial.stride(1),
        partial.stride(2),
        partial.stride(0),
        s.stride(0),
        C.stride(0),
        C.stride(1),
        BLOCK_M=red_m,
        BLOCK_N=red_n,
        SPLITS=splits,
        C_DTYPE=c_dtype,
        num_warps=4,
        num_stages=2,
    )
    return C
