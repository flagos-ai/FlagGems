"""Fused matmul + bias + relu (FlagGems custom fused callable).

out = relu(input @ weight + bias)

One Triton tiled GEMM with a fused bias-add / ReLU epilogue. Wrapper work is
limited to metadata reads, allocation, scalar grid math and the kernel launch.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def _configs():
    # Tile shapes chosen from a compile/resource probe on the target
    # (64 KB shared memory per SM, 131072 regs per SM, warp_size 64):
    # every entry compiles without register spills for 16-bit inputs.
    # BM/BN are capped at 128 so that M % 128 == 0 implies M % BM == 0, which is
    # what makes the unmasked fast path valid for any config, and BK is kept in
    # {32, 64} so that K % 64 == 0 implies K % BK == 0.
    cfgs = []
    for bm, bn, bk, warps, stages in (
        # small shapes: many CTAs so the 104 SMs stay busy
        (32, 32, 32, 4, 3),
        (32, 64, 32, 4, 3),
        (64, 32, 32, 4, 3),
        (64, 64, 32, 4, 3),
        (64, 64, 64, 4, 4),
        # medium
        (128, 64, 32, 8, 4),
        (128, 64, 64, 8, 3),
        # large: 128x128 is the widest tile that fits both the 64 KB shared
        # memory budget and the 256-register-per-thread cap; 128x256/256x128
        # spill 58-190 registers and 16 warps exceeds the 512-thread block limit
        (128, 128, 64, 8, 2),
        (128, 128, 64, 8, 3),
        (128, 128, 32, 8, 3),
        (128, 128, 32, 8, 4),
    ):
        cfgs.append(
            triton.Config(
                {"BM": bm, "BN": bn, "BK": bk, "GROUP_M": 8},
                num_warps=warps,
                num_stages=stages,
            )
        )
    return cfgs


@triton.autotune(
    configs=_configs(),
    key=["M", "N", "K", "dtype_id", "stride_am", "stride_bk"],
)
@triton.jit
def _mm_bias_relu_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    out_ptr,
    M,
    N,
    K,
    dtype_id,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    bias_sm,
    bias_sn,
    stride_om,
    stride_on,
    GROUP_M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    IEEE: tl.constexpr,
    BIAS_MODE: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    m_mask = rm < M
    n_mask = rn < N

    a_ptrs = a_ptr + (rm[:, None] * stride_am + rk[None, :] * stride_ak)
    b_ptrs = b_ptr + (rk[:, None] * stride_bk + rn[None, :] * stride_bn)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if ALIGNED:
        # M % BM == 0, N % BN == 0 and K % BK == 0: no predication at all
        for _ in range(0, K, BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            if IEEE:
                acc += tl.dot(a, b, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk
    else:
        for k0 in range(0, K, BK):
            k_mask = (k0 + rk) < K
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            if IEEE:
                acc += tl.dot(a, b, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk

    # bias: BIAS_MODE selects the cheapest load form for the broadcast shape
    if BIAS_MODE == 0:
        acc = acc + tl.load(bias_ptr)
    elif BIAS_MODE == 1:
        if ALIGNED:
            bv = tl.load(bias_ptr + rn * bias_sn)
        else:
            bv = tl.load(bias_ptr + rn * bias_sn, mask=n_mask, other=0.0)
        acc = acc + bv[None, :]
    elif BIAS_MODE == 2:
        if ALIGNED:
            bv = tl.load(bias_ptr + rm * bias_sm)
        else:
            bv = tl.load(bias_ptr + rm * bias_sm, mask=m_mask, other=0.0)
        acc = acc + bv[:, None]
    else:
        if ALIGNED:
            bt = tl.load(bias_ptr + (rm[:, None] * bias_sm + rn[None, :] * bias_sn))
        else:
            bmask = ((rm < M) | (bias_sm == 0))[:, None] & ((rn < N) | (bias_sn == 0))[
                None, :
            ]
            bt = tl.load(
                bias_ptr + (rm[:, None] * bias_sm + rn[None, :] * bias_sn),
                mask=bmask,
                other=0.0,
            )
        acc = acc + bt

    # NaN-preserving relu: NaN < 0 is False, so NaN propagates like torch.relu
    acc = tl.where(acc < 0, 0.0, acc)

    out_ptrs = out_ptr + (rm[:, None] * stride_om + rn[None, :] * stride_on)
    val = acc.to(out_ptr.dtype.element_ty)
    if ALIGNED:
        tl.store(out_ptrs, val)
    else:
        tl.store(out_ptrs, val, mask=m_mask[:, None] & n_mask[None, :])


def _dtype_id(dtype):
    if dtype == torch.float16:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float32:
        return 2
    if dtype == torch.float64:
        return 3
    return 4


def _bias_spec(bias, M, N):
    """Return (mode, row_stride, col_stride) for bias broadcasting to (M, N).

    mode 0: single scalar, 1: broadcast along rows (N,) / (1, N),
    mode 2: broadcast along columns (M,) / (M, 1), 3: full (M, N) tile.
    """
    if bias.numel() == 1:
        return 0, 0, 0
    if bias.dim() == 1:
        if bias.shape[0] == N:
            return 1, 0, bias.stride(0)
        if bias.shape[0] == M:
            return 2, bias.stride(0), 0
        return 0, 0, 0
    if bias.shape[-1] == 1 and bias.shape[-2] == M:
        return 2, bias.stride(-2), 0
    if bias.shape[-2] == 1 and bias.shape[-1] == N:
        return 1, 0, bias.stride(-1)
    if bias.shape[-1] == N and bias.shape[-2] == M:
        return 3, bias.stride(-2), bias.stride(-1)
    if bias.shape[-1] == N:
        return 1, 0, bias.stride(-1)
    return 0, 0, 0


_LAUNCH_CACHE = {}


def _launch(a, b, bias, out, M, N, K):
    mode, bias_sm, bias_sn = _bias_spec(bias, M, N)
    aligned = (M % 128 == 0) and (N % 128 == 0) and (K % 64 == 0)
    dtype_id = _dtype_id(a.dtype)
    key = (M, N, K, dtype_id, bias_sm, bias_sn, aligned)
    args = (
        a,
        b,
        bias,
        out,
        M,
        N,
        K,
        dtype_id,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        bias_sm,
        bias_sn,
        out.stride(0),
        out.stride(1),
    )
    consts = {"IEEE": a.dtype == torch.float32, "BIAS_MODE": mode, "ALIGNED": aligned}

    tuned = _LAUNCH_CACHE.get(key)
    if tuned is None:
        # First call for this shape/dtype: let autotune pick, then remember the
        # winning launch configuration so later calls skip the host-side
        # key/cache bookkeeping of the autotuner.
        grid = lambda META: (triton.cdiv(M, META["BM"]) * triton.cdiv(N, META["BN"]),)
        _mm_bias_relu_kernel[grid](*args, **consts)
        cfg = getattr(_mm_bias_relu_kernel, "best_config", None)
        if cfg is not None:
            _LAUNCH_CACHE[key] = (dict(cfg.kwargs), cfg.num_warps, cfg.num_stages)
        return

    kwargs, num_warps, num_stages = tuned
    bm = kwargs["BM"]
    bn = kwargs["BN"]
    grid = ((M + bm - 1) // bm * ((N + bn - 1) // bn),)
    _mm_bias_relu_kernel.fn[grid](
        *args,
        GROUP_M=kwargs["GROUP_M"],
        BM=bm,
        BN=bn,
        BK=kwargs["BK"],
        num_warps=num_warps,
        num_stages=num_stages,
        **consts,
    )


def matmul_bias_activation(input, weight, bias):
    logger.debug("GEMS_METAX MATMUL_BIAS_ACTIVATION")
    if input.ndim == 2 and weight.ndim == 2:
        M, K = input.shape
        N = weight.shape[1]
        out = torch.empty((M, N), device=input.device, dtype=input.dtype)
        if M == 0 or N == 0:
            return out
        _launch(input, weight, bias, out, M, N, K)
        return out

    a = input
    b = weight
    # >2-D operands: iterate the flattened batch, writing the kernel output
    # straight into the corresponding output view.
    batch_shape = a.shape[:-2]
    M, K = a.shape[-2], a.shape[-1]
    N = b.shape[-1]
    out = torch.empty(batch_shape + (M, N), device=a.device, dtype=a.dtype)
    if out.numel() == 0:
        return out
    a2 = a.reshape(-1, M, K)
    b2 = b.reshape(-1, b.shape[-2], N)
    o2 = out.reshape(-1, M, N)
    nb = a2.shape[0]
    kb = b2.shape[0]
    for i in range(nb):
        _launch(a2[i], b2[i % kb], bias, o2[i], M, N, K)
    return out
