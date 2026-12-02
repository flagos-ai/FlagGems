"""Shared 128-point Hadamard basis rotation kernel for BI-V150 MLP down projection."""

import torch
import triton
import triton.language as tl

from . import w8a8 as W


@triton.jit(do_not_specialize=["M"])
def rotate(X, H, T, BA, M, K: tl.constexpr, BM: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    blk = tl.program_id(1)
    c = tl.arange(0, 128)
    x = tl.load(
        X + row[:, None] * K + blk * 128 + c[None, :], mask=row[:, None] < M, other=0.0
    )
    h = tl.load(H + c[:, None] * 128 + c[None, :])
    y = (tl.dot(x, h) * (128**-0.5)).to(tl.bfloat16)
    tl.store(T + row[:, None] * K + blk * 128 + c[None, :], y)
    tl.store(BA + row * (K // 128) + blk, tl.max(tl.abs(y.to(tl.float32)), 1))


def quant_act(x, mp=0):
    m, k = x.shape
    mp = mp or m
    bm = 16 if m <= 64 else 64
    rows = triton.cdiv(mp, bm) * bm
    groups = k // 128
    t = torch.empty((rows, k), device=x.device, dtype=torch.bfloat16)
    ba = torch.empty((rows, groups), device=x.device, dtype=torch.float32)
    q = torch.empty((mp, k), device=x.device, dtype=torch.int8)
    s = torch.empty((mp,), device=x.device, dtype=torch.float32)
    rotate[(rows // bm, groups)](
        x, W._h128(x.device), t, ba, M=m, K=k, BM=bm, num_warps=4, num_stages=1
    )
    W._quant_from1_kernel[(mp,)](
        t,
        ba,
        q,
        s,
        k,
        k,
        groups,
        K=k,
        KP=triton.next_power_of_2(k),
        NBP=triton.next_power_of_2(groups),
        num_warps=8,
    )
    return q, s


def quant_weight(weight):
    return quant_act(weight.contiguous())


def linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Standalone H128 down projection; same persistent image as fused MLP."""
    m, k = x.shape
    n = weight.shape[0]
    if m == 0:
        return torch.empty((0, n), device=x.device, dtype=x.dtype)
    bm, bn, bk, nw, ns, grp = W._cfg(m, k, n)
    mp = triton.cdiv(m, bm) * bm
    q, s = quant_act(x, mp)
    out = torch.empty((mp, n), device=x.device, dtype=torch.bfloat16)
    W._gemm_kernel[(triton.cdiv(m, bm) * (n // bn),)](
        q,
        weight,
        out,
        s,
        scale,
        n,
        k,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP=grp,
        NPM=triton.cdiv(m, bm),
        num_warps=nw,
        num_stages=ns,
    )
    return out[:m]


def linear_fake(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0]), device=x.device, dtype=x.dtype)
