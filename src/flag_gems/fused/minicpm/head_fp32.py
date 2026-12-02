import torch
import triton
import triton.language as tl

from .w8a8 import _swizzle, quant_act


@triton.jit
def _gemm_kernel(
    A,
    B,
    C,
    SA,
    SB,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    NPM,
    UNROLL: tl.constexpr = 1,
):
    """C[Mp, N] = (A[Mp, K] int8 . B[N, K]^T int8) * SA[Mp] * SB[N] -> bf16 over padded rows (Mp = NPM * BM).
    No masks anywhere: a masked load in the K loop ran this kernel 5x slower (E018 attempt 1 vs E012).
    """
    pm, pn = _swizzle(NPM * BM, N, BM, BN, GROUP)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = A + rm[:, None] * K + rk[None, :]
    b = B + rn[None, :] * K + rk[:, None]
    acc = tl.zeros([BM, BN], dtype=tl.int32)
    for _ in tl.range(0, K, BK, loop_unroll_factor=UNROLL):
        acc += tl.dot(tl.load(a), tl.load(b), out_dtype=tl.int32)
        a += BK
        b += BK
    sa = tl.load(SA + rm)
    sb = tl.load(SB + rn)
    out = acc.to(tl.float32) * sa[:, None] * sb[None, :]
    tl.store(C + rm[:, None] * N + rn[None, :], out.to(tl.bfloat16).to(tl.float32))


def project(x, weight, weight_scale):
    m, k = x.shape
    n = weight.shape[0]
    bm = 16 if m <= 16 else 64
    q, scale = quant_act(x.contiguous(), False, bm)
    out = torch.empty((bm, n), dtype=torch.float32, device=x.device)
    _gemm_kernel[(n // 256,)](
        q,
        weight,
        out,
        scale,
        weight_scale,
        n,
        k,
        BM=bm,
        BN=256,
        BK=64,
        GROUP=8,
        NPM=1,
        UNROLL=1,
        num_warps=4,
        num_stages=1,
    )
    return out[:m]
