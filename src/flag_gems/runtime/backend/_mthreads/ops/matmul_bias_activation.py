import logging

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

logger = logging.getLogger(__name__)


def _broadcastable_to(s1, s2):
    r1 = len(s1)
    if r1 == 0:
        return True
    r2 = len(s2)
    if r2 == 0:
        return False
    if r1 > r2:
        return False
    d = r2 - r1
    for i in range(r1):
        if s1[i] == 1 or s1[i] == s2[d + i]:
            continue
        return False
    return True


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
            num_warps=8,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8},
            num_warps=4,
            num_stages=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
            num_warps=2,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8},
            num_warps=2,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_M": 8},
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8},
            num_warps=8,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
            num_warps=8,
            num_stages=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
            num_warps=4,
            num_stages=1,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 16},
            num_warps=8,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
            num_warps=8,
            num_stages=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
            num_warps=4,
            num_stages=4,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
            num_warps=4,
            num_stages=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_M": 8},
            num_warps=8,
            num_stages=2,
        ),
    ],
    key=["M", "N", "K", "KEY"],
)
@triton.jit
def _mm_bias_relu_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    KEY,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_bias,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    A_KC: tl.constexpr,
    B_NC: tl.constexpr,
    IP: tl.constexpr,
    SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_M), BLOCK_M)
    else:
        ram = offs_am % M
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_N), BLOCK_N)
    else:
        rbn = offs_bn % N

    offs_k = tl.arange(0, BLOCK_K)
    a_row = ram[:, None] * stride_am
    if A_KC:
        a_ptrs = a_ptr + a_row + offs_k[None, :]
    else:
        a_ptrs = a_ptr + a_row + offs_k[None, :] * stride_ak
    if B_NC:
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + rbn[None, :]
    else:
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + rbn[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_full = K // BLOCK_K
    for _ in range(0, n_full):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        if SPLIT:
            a_hi = a.to(tl.bfloat16)
            a_lo = (a - a_hi.to(tl.float32)).to(tl.bfloat16)
            b_hi = b.to(tl.bfloat16)
            b_lo = (b - b_hi.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(a_hi, b_hi, acc)
            acc = tl.dot(a_hi, b_lo, acc)
            acc = tl.dot(a_lo, b_hi, acc)
        else:
            acc = tl.dot(a, b, acc, input_precision=IP)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    if not EVEN_K:
        k_rem = K - n_full * BLOCK_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_rem, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0.0)
        if SPLIT:
            a_hi = a.to(tl.bfloat16)
            a_lo = (a - a_hi.to(tl.float32)).to(tl.bfloat16)
            b_hi = b.to(tl.bfloat16)
            b_lo = (b - b_hi.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(a_hi, b_hi, acc)
            acc = tl.dot(a_hi, b_lo, acc)
            acc = tl.dot(a_lo, b_hi, acc)
        else:
            acc = tl.dot(a, b, acc, input_precision=IP)

    bias = tl.load(bias_ptr + rbn * stride_bias, mask=offs_bn < N, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.where(acc < 0.0, 0.0, acc)

    c_ptrs = c_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn
    tl.store(
        c_ptrs,
        acc.to(c_ptr.dtype.element_ty),
        mask=(offs_am[:, None] < M) & (offs_bn[None, :] < N),
    )


_TMA_TILES = [
    (128, 128, 64, 4, 1, 8, False),
    (128, 128, 64, 4, 2, 8, False),
    (128, 128, 64, 4, 3, 8, False),
    (128, 128, 64, 8, 3, 8, False),
    (128, 128, 64, 8, 4, 8, False),
    (128, 128, 64, 8, 5, 8, False),
    (128, 128, 64, 8, 3, 16, False),
    (128, 128, 64, 8, 3, 4, False),
    (128, 256, 64, 8, 2, 8, False),
    (128, 256, 64, 8, 3, 8, False),
    (128, 256, 64, 8, 3, 16, False),
    (256, 128, 64, 8, 2, 8, False),
    (256, 128, 64, 8, 3, 8, False),
    (128, 128, 128, 8, 2, 8, False),
    (128, 128, 128, 8, 3, 8, False),
    (64, 128, 64, 4, 3, 8, False),
    (128, 64, 64, 4, 3, 8, False),
    (256, 256, 64, 8, 2, 8, False),
    (128, 128, 64, 4, 2, 8, True),
    (128, 128, 64, 4, 3, 8, True),
    (128, 128, 64, 8, 3, 8, True),
    (128, 128, 64, 8, 4, 8, True),
    (128, 128, 64, 8, 5, 8, True),
    (128, 256, 64, 8, 2, 8, True),
    (128, 256, 64, 8, 3, 8, True),
    (256, 128, 64, 8, 2, 8, True),
    (128, 128, 128, 8, 2, 8, True),
    (256, 256, 64, 8, 2, 8, True),
    (64, 64, 64, 4, 3, 8, False),
    (64, 64, 64, 8, 3, 8, False),
    (64, 64, 64, 4, 4, 8, False),
    (64, 64, 128, 4, 2, 8, False),
    (64, 128, 128, 4, 2, 8, False),
    (32, 128, 64, 4, 3, 8, False),
    (64, 256, 64, 8, 2, 8, False),
    (32, 256, 64, 4, 2, 8, False),
    (64, 64, 64, 4, 3, 8, True),
    (32, 128, 64, 4, 3, 8, True),
    (128, 128, 256, 8, 1, 8, False),
    (64, 128, 256, 8, 2, 8, False),
    (128, 64, 256, 8, 2, 8, False),
]


def _tma_pre_hook(nargs):
    nargs["a_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
    nargs["b_desc"].block_shape = [nargs["BLOCK_K"], nargs["BLOCK_N"]]
    nargs["c_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_N"]]


def _build_tma_configs():
    try:
        cfgs = [
            triton.Config(
                {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": gm, "WS": ws},
                num_warps=w,
                num_stages=s,
                pre_hook=_tma_pre_hook,
            )
            for (bm, bn, bk, w, s, gm, ws) in _TMA_TILES
        ]
        return cfgs, True
    except TypeError:
        return (
            [
                triton.Config(
                    {
                        "BLOCK_M": 128,
                        "BLOCK_N": 128,
                        "BLOCK_K": 64,
                        "GROUP_M": 8,
                        "WS": False,
                    },
                    num_warps=w,
                    num_stages=s,
                )
                for (w, s) in ((4, 1), (4, 2), (4, 3), (8, 3))
            ],
            False,
        )


_TMA_CFGS, _TMA_TUNABLE = _build_tma_configs()


@triton.autotune(configs=_TMA_CFGS, key=["M", "N", "K", "KEY"])
@triton.jit
def _tma_mm_bias_relu_kernel(
    a_desc,
    b_desc,
    bias_ptr,
    c_desc,
    M,
    N,
    K,
    KEY,
    stride_bias,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    WS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    off_m = (pid_m * BLOCK_M).to(tl.int32)
    off_n = (pid_n * BLOCK_N).to(tl.int32)
    nk = tl.cdiv(K, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if WS:
        for ko in tl.range(0, nk, warp_specialize=True):
            ok = ko * BLOCK_K
            a = tl.load_tensor_descriptor(a_desc, [off_m, ok])
            b = tl.load_tensor_descriptor(b_desc, [ok, off_n])
            acc = tl.dot(a, b, acc)
    else:
        for ko in tl.range(0, nk):
            ok = ko * BLOCK_K
            a = tl.load_tensor_descriptor(a_desc, [off_m, ok])
            b = tl.load_tensor_descriptor(b_desc, [ok, off_n])
            acc = tl.dot(a, b, acc)

    bias_off = off_n + tl.arange(0, BLOCK_N)
    bias = tl.load(bias_ptr + bias_off * stride_bias, mask=bias_off < N, other=0.0)
    res = acc + bias[None, :]
    res = tl.where(res < 0.0, 0.0, res)
    tl.store_tensor_descriptor(c_desc, [off_m, off_n], res.to(c_desc.dtype))


def matmul_bias_activation(input, weight, bias):
    logger.debug("GEMS_MTHREADS MATMUL_BIAS_ACTIVATION")
    assert input.shape[1] == weight.shape[0], "Incompatible dimensions"
    M, K = input.shape
    N = weight.shape[1]
    assert _broadcastable_to(bias.shape, (M, N)), "Incompatible input shape"

    if bias.dim() > 1:
        bias = bias.reshape(-1)
    bias_stride = bias.stride(0) if bias.dim() > 0 else 0

    stride_am = input.stride(0)
    stride_ak = input.stride(1)
    stride_bk = weight.stride(0)
    stride_bn = weight.stride(1)

    dtype = input.dtype
    if dtype == torch.float32:
        dt = 2
        ip = "tf32x3"
    elif dtype == torch.bfloat16:
        dt = 1
        ip = "tf32"
    else:
        dt = 0
        ip = "tf32"

    a_kc = stride_ak == 1
    b_nc = stride_bn == 1
    key = dt + 10 * (1 if a_kc else 0) + 100 * (1 if b_nc else 0)

    out = torch.empty((M, N), device=input.device, dtype=dtype)

    use_tma = (
        dt != 2
        and a_kc
        and b_nc
        and M >= 256
        and N >= 256
        and M * N * K >= 500000000
        and (stride_am * input.element_size()) % 16 == 0
        and (stride_bk * input.element_size()) % 16 == 0
        and (out.stride(0) * input.element_size()) % 16 == 0
    )
    if use_tma:
        try:
            a_desc = TensorDescriptor.from_tensor(input, [128, 64])
            b_desc = TensorDescriptor.from_tensor(weight, [64, 128])
            c_desc = TensorDescriptor.from_tensor(out, [128, 128])
        except Exception:
            use_tma = False

    if use_tma:
        tma_grid = lambda META: (
            triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
        )
        _tma_mm_bias_relu_kernel[tma_grid](
            a_desc,
            b_desc,
            bias,
            c_desc,
            M,
            N,
            K,
            key,
            bias_stride,
        )
        return out

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    _mm_bias_relu_kernel[grid](
        input,
        weight,
        bias,
        out,
        M,
        N,
        K,
        key,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        bias_stride,
        out.stride(0),
        out.stride(1),
        EVEN_M=(M % 256 == 0),
        EVEN_N=(N % 256 == 0),
        EVEN_K=(K % 128 == 0),
        A_KC=a_kc,
        B_NC=b_nc,
        IP=ip,
        SPLIT=(dt == 2 and M * N * K >= 8000000000),
    )
    return out
