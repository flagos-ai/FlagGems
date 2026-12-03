"""Gems mixed_dtypes_linear: fused weight-only-quantized linear.

out[..., n] = act( sum_k x[..., k] * W[k, n] + bias[n] )

Weight is uint8 storage:
  * int8 mode : weight is (K, N); W[k, n] = byte - 128
  * int4 mode : weight is (K, N/2); byte j packs output columns 2j (low nibble)
                and 2j+1 (high nibble); W = nibble - 8

Numerics follow the reference rounding boundaries the pytest compares against:
  * fp16 inputs: dequantized weights stay fp16 and the per-column scale is
    applied to the fp32 accumulator in the epilogue.
  * bf16 inputs: the per-column scale is folded into the weight and rounded to
    bf16 inside the K loop, matching the reference's bf16 dequantized weight.

Small-M shapes leave only N/BN programs, far fewer than the device has compute
units, so the K axis is optionally split (SPLIT_K) and the fp32 partials are
reduced deterministically by a second kernel that also applies the epilogue.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_ACT_MAP = {"none": 0, None: 0, "relu": 1, "silu": 2}

_CONFIGS = [
    triton.Config(
        {"BM": 16, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4
    ),
    triton.Config(
        {"BM": 16, "BN": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3
    ),
    triton.Config(
        {"BM": 16, "BN": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4
    ),
    triton.Config(
        {"BM": 32, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4
    ),
    triton.Config(
        {"BM": 64, "BN": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4
    ),
    triton.Config(
        {"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3
    ),
    # Wide-N tiles with a full-height M tile: the x tile is re-read once per
    # N-block, so a narrow BN multiplies x traffic by the N-block count.
    triton.Config(
        {"BM": 64, "BN": 256, "BK": 32, "GROUP_M": 8}, num_warps=8, num_stages=3
    ),
    triton.Config(
        {"BM": 32, "BN": 256, "BK": 32, "GROUP_M": 8}, num_warps=8, num_stages=3
    ),
    # Short K chunk per program (split-K) needs enough iterations to cover the
    # pipeline prologue, so a smaller BK is worth searching.
    triton.Config(
        {"BM": 16, "BN": 128, "BK": 32, "GROUP_M": 8}, num_warps=4, num_stages=6
    ),
    # Full-height M tile for M=128: the weight stream is then read once instead
    # of once per M tile, which matters when the weight is only a few MB.
    triton.Config(
        {"BM": 128, "BN": 128, "BK": 32, "GROUP_M": 8}, num_warps=8, num_stages=2
    ),
    triton.Config(
        {"BM": 128, "BN": 64, "BK": 32, "GROUP_M": 8}, num_warps=8, num_stages=3
    ),
]


@triton.autotune(
    configs=_CONFIGS,
    key=["M", "N", "K", "INT4", "HAS_BIAS", "ACT", "EPI_SCALE", "SPLIT_K"],
)
@triton.jit
def _mdl_kernel(
    x_ptr,
    w_ptr,
    scale_ptr,
    bias_ptr,
    out_ptr,
    part_ptr,
    M,
    N,
    K,
    ncols,
    stride_xm,
    stride_xk,
    stride_wn,
    INT4: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT: tl.constexpr,
    EPI_SCALE: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    tiles = num_pid_m * num_pid_n
    pid_k = pid // tiles
    pid_mn = pid % tiles

    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid_mn // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid_mn % num_pid_in_group) % group_size_m)
    pid_n = (pid_mn % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N

    s = tl.load(scale_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]

    num_k_tiles = tl.cdiv(K, BK)
    per = tl.cdiv(num_k_tiles, SPLIT_K)
    k_start = pid_k * per
    k_end = tl.minimum(k_start + per, num_k_tiles)

    x_ptrs = x_ptr + (
        offs_m[:, None] * stride_xm + (k_start * BK + offs_k)[None, :] * stride_xk
    )
    if INT4:
        offs_nb = pid_n * (BN // 2) + tl.arange(0, BN // 2)
        w_ptrs = w_ptr + (
            (k_start * BK + offs_k)[:, None] * stride_wn + offs_nb[None, :]
        )
        n_ok = (offs_nb < ncols)[None, :]
    else:
        w_ptrs = w_ptr + (
            (k_start * BK + offs_k)[:, None] * stride_wn + offs_n[None, :]
        )
        n_ok = n_mask[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    cur = k_start * BK + offs_k
    for _ in range(k_start, k_end):
        k_ok = cur < K
        a = tl.load(x_ptrs, mask=m_mask[:, None] & k_ok[None, :], other=0.0)
        wb = tl.load(w_ptrs, mask=k_ok[:, None] & n_ok, other=0)
        # Decode without an int32 intermediary: masked-off positions decode to a
        # constant, and the matching x element is already zero, so the bias of
        # the raw byte or nibble is cancelled exactly in the reduction.
        if INT4:
            lo = wb & 0xF
            hi = wb >> 4
            wi = tl.interleave(lo, hi)
            off = 8
        else:
            wi = wb
            off = 128
        if EPI_SCALE:
            wf = wi.to(a.dtype) - off
        else:
            wf = (wi.to(tl.float32) - off) * s
            wf = wf.to(a.dtype)
        acc = tl.dot(a, wf, acc)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wn
        cur += BK

    if SPLIT_K == 1:
        if EPI_SCALE:
            acc = acc * s
        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + b[None, :]
        if ACT == 1:
            acc = tl.maximum(acc, 0.0)
        elif ACT == 2:
            acc = acc * tl.sigmoid(acc)
        out_ptrs = out_ptr + (offs_m[:, None] * N + offs_n[None, :])
        tl.store(
            out_ptrs,
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )
    else:
        p_ptrs = part_ptr + (pid_k * M * N + offs_m[:, None] * N + offs_n[None, :])
        tl.store(p_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _mdl_reduce_kernel(
    part_ptr,
    scale_ptr,
    bias_ptr,
    out_ptr,
    M,
    N,
    HAS_BIAS: tl.constexpr,
    ACT: tl.constexpr,
    EPI_SCALE: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask = (offs_m < M)[:, None] & (offs_n < N)[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    base = part_ptr + (offs_m[:, None] * N + offs_n[None, :])
    for sk in range(0, SPLIT_K):
        acc += tl.load(base + sk * M * N, mask=mask, other=0.0)

    if EPI_SCALE:
        s = tl.load(scale_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        acc = acc * s[None, :]
    if HAS_BIAS:
        b = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        acc = acc + b[None, :]
    if ACT == 1:
        acc = tl.maximum(acc, 0.0)
    elif ACT == 2:
        acc = acc * tl.sigmoid(acc)

    out_ptrs = out_ptr + (offs_m[:, None] * N + offs_n[None, :])
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask)


_SM_CACHE = {}


def _sm_count(device):
    idx = device.index
    if idx is None:
        idx = torch.cuda.current_device()
    n = _SM_CACHE.get(idx)
    if n is None:
        n = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_CACHE[idx] = n
    return n


def _split_k(M, N, K, weight_bytes, sm):
    tiles = triton.cdiv(M, 64) * triton.cdiv(N, 128)
    sk = 1
    target = 2 * sm
    while sk < 8 and tiles * sk < target:
        sk *= 2
    if tiles >= sm:
        # Enough independent tiles already exist: keep the fp32 partial traffic
        # small relative to the weight stream.
        part_bytes = 4 * M * N
        if part_bytes > 0:
            sk = min(sk, max(1, weight_bytes // (4 * part_bytes)))
    sk = min(sk, max(1, triton.cdiv(K, 256)))
    return max(1, sk)


def mixed_dtypes_linear(input, weight, scale, bias=None, activation=None):
    logger.debug("GEMS_METAX MIXED_DTYPES_LINEAR")
    assert input.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"input must be float16 or bfloat16, got {input.dtype}"
    assert weight.dtype == torch.uint8, f"weight must be uint8, got {weight.dtype}"
    assert (
        scale.dtype == input.dtype
    ), f"scale dtype {scale.dtype} must match input dtype {input.dtype}"
    act = activation if activation is not None else "none"
    assert act in _ACT_MAP, f"unsupported activation: {activation}"

    orig = input.shape
    K = orig[-1]
    M = input.numel() // K
    N = scale.shape[0]
    ncols = weight.shape[1]
    assert ncols == N or 2 * ncols == N, (
        f"weight columns {ncols} must equal scale size {N} (int8) "
        f"or half of it (packed int4)"
    )
    int4 = ncols != N

    out = torch.empty((*orig[:-1], N), dtype=input.dtype, device=input.device)
    if M == 0 or N == 0 or K == 0:
        return out

    has_bias = bias is not None
    epi_scale = input.dtype == torch.float16
    sm = _sm_count(input.device)
    split_k = _split_k(M, N, K, K * ncols, sm)

    part = None
    if split_k > 1:
        part = torch.empty((split_k, M, N), dtype=torch.float32, device=input.device)

    grid = lambda META: (
        triton.cdiv(M, META["BM"]) * triton.cdiv(N, META["BN"]) * split_k,
    )
    _mdl_kernel[grid](
        input,
        weight,
        scale,
        bias if has_bias else input,
        out,
        part if part is not None else out,
        M,
        N,
        K,
        ncols,
        input.stride(-2) if input.dim() >= 2 else K,
        input.stride(-1),
        weight.stride(0),
        INT4=int4,
        HAS_BIAS=has_bias,
        ACT=_ACT_MAP[act],
        EPI_SCALE=epi_scale,
        SPLIT_K=split_k,
    )
    if part is not None:
        BM_R = 16
        BN_R = 128
        _mdl_reduce_kernel[(triton.cdiv(M, BM_R), triton.cdiv(N, BN_R))](
            part,
            scale,
            bias if has_bias else input,
            out,
            M,
            N,
            HAS_BIAS=has_bias,
            ACT=_ACT_MAP[act],
            EPI_SCALE=epi_scale,
            SPLIT_K=split_k,
            BM=BM_R,
            BN=BN_R,
            num_warps=4,
            num_stages=2,
        )
    return out
