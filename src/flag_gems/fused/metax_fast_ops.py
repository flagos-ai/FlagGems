"""Pure Triton vectorized RoPE, RMSNorm, and SiLU+Mul kernels for MetaX C500."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _metax_rope_neox_kernel(
    Q,
    K,
    COS,
    SIN,
    POS,
    M,
    sq_m,
    sq_h,
    sk_m,
    sk_h,
    sc_p,
    ss_p,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    HALF_D: tl.constexpr,
):
    # Each program handles 1 token and 1 head (0..HQ-1 for Q, HQ..HQ+HKV-1 for K)
    tok = tl.program_id(0)
    hid = tl.program_id(1)
    if tok >= M:
        return
    pos = tl.load(POS + tok).to(tl.int64)
    offs = tl.arange(0, HALF_D)
    c = tl.load(COS + pos * sc_p + offs).to(tl.float32)
    s = tl.load(SIN + pos * ss_p + offs).to(tl.float32)

    if hid < HQ:
        base = Q + tok.to(tl.int64) * sq_m + hid * sq_h
        x1 = tl.load(base + offs).to(tl.float32)
        x2 = tl.load(base + HALF_D + offs).to(tl.float32)
        y1 = x1 * c - x2 * s
        y2 = x2 * c + x1 * s
        tl.store(base + offs, y1.to(Q.dtype.element_ty))
        tl.store(base + HALF_D + offs, y2.to(Q.dtype.element_ty))
    else:
        kh = hid - HQ
        base = K + tok.to(tl.int64) * sk_m + kh * sk_h
        x1 = tl.load(base + offs).to(tl.float32)
        x2 = tl.load(base + HALF_D + offs).to(tl.float32)
        y1 = x1 * c - x2 * s
        y2 = x2 * c + x1 * s
        tl.store(base + offs, y1.to(K.dtype.element_ty))
        tl.store(base + HALF_D + offs, y2.to(K.dtype.element_ty))


def fast_rope_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    rotary_interleaved: bool = False,
    inplace: bool = True,
):
    if rotary_interleaved or position_ids is None or cos.shape[-1] != 64:
        from flag_gems.modules.rotary_embedding import gems_rope_forward

        return gems_rope_forward(
            query,
            key,
            cos,
            sin,
            position_ids=position_ids,
            rotary_interleaved=rotary_interleaved,
            inplace=inplace,
        )
    q_orig = query
    k_orig = key
    if not inplace:
        query = query.clone()
        key = key.clone()
    if (
        query.dim() == 2
        and query.shape[-1] % 128 == 0
        and key.dim() == 2
        and key.shape[-1] % 128 == 0
    ):
        q3 = query.view(query.shape[0], query.shape[1] // 128, 128)
        k3 = key.view(key.shape[0], key.shape[1] // 128, 128)
    elif query.shape[-1] == 128 and key.shape[-1] == 128:
        q3 = query.reshape(-1, query.shape[-2], 128)
        k3 = key.reshape(-1, key.shape[-2], 128)
    else:
        from flag_gems.modules.rotary_embedding import gems_rope_forward

        return gems_rope_forward(
            q_orig,
            k_orig,
            cos,
            sin,
            position_ids=position_ids,
            rotary_interleaved=rotary_interleaved,
            inplace=inplace,
        )
    if q3.stride(2) != 1 or k3.stride(2) != 1:
        from flag_gems.modules.rotary_embedding import gems_rope_forward

        return gems_rope_forward(
            q_orig,
            k_orig,
            cos,
            sin,
            position_ids=position_ids,
            rotary_interleaved=rotary_interleaved,
            inplace=inplace,
        )
    pos1 = position_ids.reshape(-1)
    M, HQ, _ = q3.shape
    HKV = k3.shape[1]
    if M == 0:
        return q_orig if inplace else query, k_orig if inplace else key
    cos2 = cos.reshape(-1, 64)
    sin2 = sin.reshape(-1, 64)
    _metax_rope_neox_kernel[(M, HQ + HKV)](
        q3,
        k3,
        cos2,
        sin2,
        pos1,
        M,
        q3.stride(0),
        q3.stride(1),
        k3.stride(0),
        k3.stride(1),
        cos2.stride(0),
        sin2.stride(0),
        HQ=HQ,
        HKV=HKV,
        HALF_D=64,
        num_warps=2,
    )
    return (q_orig, k_orig) if inplace else (query, key)


@triton.jit
def _metax_rms_norm_kernel(
    X,
    RES,
    W,
    OUT,
    M,
    eps,
    sx_m,
    sr_m,
    so_m,
    HAS_RES: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    offs = tl.arange(0, D)
    x = tl.load(X + row.to(tl.int64) * sx_m + offs).to(tl.float32)
    if HAS_RES:
        r = tl.load(RES + row.to(tl.int64) * sr_m + offs).to(tl.float32)
        x = x + r
        tl.store(RES + row.to(tl.int64) * sr_m + offs, x.to(RES.dtype.element_ty))
    w = tl.load(W + offs).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / D)
    inv_rms = tl.rsqrt(var + eps)
    y = x * inv_rms * w
    tl.store(OUT + row.to(tl.int64) * so_m + offs, y.to(OUT.dtype.element_ty))


def fast_rms_forward(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    epsilon: float,
):
    D = x.shape[-1]
    if (
        D != 2048
        or not x.is_contiguous()
        or (residual is not None and not residual.is_contiguous())
    ):
        from flag_gems.modules.normalization import gems_rms_forward

        return gems_rms_forward(x, residual, weight, epsilon)
    x2 = x.reshape(-1, D)
    M = x2.shape[0]
    if residual is not None:
        r2 = residual.reshape(-1, D)
        out = x2  # in-place into x (matches vLLM fused_add_rms_norm contract)
        _metax_rms_norm_kernel[(M,)](
            x2,
            r2,
            weight,
            out,
            M,
            float(epsilon),
            x2.stride(0),
            r2.stride(0),
            out.stride(0),
            HAS_RES=True,
            D=2048,
            num_warps=8,
        )
        return x, residual
    else:
        out = torch.empty_like(x2)
        _metax_rms_norm_kernel[(M,)](
            x2,
            x2,
            weight,
            out,
            M,
            float(epsilon),
            x2.stride(0),
            x2.stride(0),
            out.stride(0),
            HAS_RES=False,
            D=2048,
            num_warps=8,
        )
        return out.reshape(x.shape)


@triton.jit
def _metax_silu_mul_kernel(
    X,
    OUT,
    M,
    D,
    sx_m,
    so_m,
    BD: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    if row >= M:
        return
    offs = blk * BD + tl.arange(0, BD)
    msk = offs < D
    base = X + row.to(tl.int64) * sx_m
    g = tl.load(base + offs, mask=msk, other=0.0).to(tl.float32)
    u = tl.load(base + D + offs, mask=msk, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    tl.store(OUT + row.to(tl.int64) * so_m + offs, y.to(OUT.dtype.element_ty), mask=msk)


def fast_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] % 2 != 0:
        from flag_gems.modules.activation import gems_silu_and_mul

        d = x.shape[-1] // 2
        return gems_silu_and_mul(x[..., :d], x[..., d:])
    D = x.shape[-1] // 2
    x2 = x.reshape(-1, 2 * D)
    M = x2.shape[0]
    out = torch.empty((M, D), dtype=x.dtype, device=x.device)
    BD = 1024
    _metax_silu_mul_kernel[(M, triton.cdiv(D, BD))](
        x2,
        out,
        M,
        D,
        x2.stride(0),
        out.stride(0),
        BD=BD,
        num_warps=4,
    )
    return out.reshape(*x.shape[:-1], D)
