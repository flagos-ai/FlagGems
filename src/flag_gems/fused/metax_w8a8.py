"""Pure Triton W8A8 GEMM, fused RMSNorm/SiLU+Mul quantization, and vectorized RoPE for MetaX C500.

INT8 weights are derived lazily at load time from BF16 weights via per-channel symmetric quantization.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_FLAGS_X_IGROUP = (
    " -mllvm -metaxgpu-sched-regpressure=true -mllvm -metaxgpu-sinkload=false"
    " -mllvm -metaxgpu-vectorize-slp=true -mllvm -metaxgpu-igroup"
    " -mllvm -metaxgpu-aggressive-4g-addr-opt=true -mllvm -misched-postra=true"
    " -mllvm -enable-post-misched=true "
)


@triton.jit
def _rms_norm_q8_kernel(
    X,
    RES,
    W,
    OUT_I8,
    OUT_SC,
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
    y = x * tl.rsqrt(var + eps) * w
    amax = tl.max(tl.abs(y), axis=0)
    sc = tl.maximum(amax * (1.0 / 127.0), 1e-6)
    q = y * (1.0 / sc)
    q = tl.where(q >= 0.0, q + 0.5, q - 0.5)
    q = tl.clamp(q, -127.0, 127.0)
    tl.store(OUT_SC + row, sc)
    tl.store(OUT_I8 + row.to(tl.int64) * so_m + offs, q.to(tl.int8))


def rms_norm_q8(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused (add+)RMSNorm + per-token INT8 quantization. Returns (x_i8, x_sc, residual)."""
    D = x.shape[-1]
    x2 = x.reshape(-1, D)
    M = x2.shape[0]
    out_i8 = torch.empty((M, D), dtype=torch.int8, device=x.device)
    out_sc = torch.empty((M,), dtype=torch.float32, device=x.device)
    if residual is not None:
        r2 = residual.reshape(-1, D)
        _rms_norm_q8_kernel[(M,)](
            x2,
            r2,
            weight,
            out_i8,
            out_sc,
            M,
            float(epsilon),
            x2.stride(0),
            r2.stride(0),
            out_i8.stride(0),
            HAS_RES=True,
            D=D,
            num_warps=2 if M > 64 else 4,
        )
        return out_i8, out_sc, residual
    else:
        _rms_norm_q8_kernel[(M,)](
            x2,
            x2,
            weight,
            out_i8,
            out_sc,
            M,
            float(epsilon),
            x2.stride(0),
            x2.stride(0),
            out_i8.stride(0),
            HAS_RES=False,
            D=D,
            num_warps=2 if M > 64 else 4,
        )
        return out_i8, out_sc, x


@triton.jit
def _silu_mul_q8_1pass_kernel(GU, OUT_I8, OUT_SC, M, sgu_m, so_m):
    row = tl.program_id(0)
    if row >= M:
        return
    base = GU + row.to(tl.int64) * sgu_m
    o0 = tl.arange(0, 2048)
    g0 = tl.load(base + o0).to(tl.float32)
    u0 = tl.load(base + 6144 + o0).to(tl.float32)
    y0 = (g0 * tl.sigmoid(g0)) * u0
    g1 = tl.load(base + 2048 + o0).to(tl.float32)
    u1 = tl.load(base + 8192 + o0).to(tl.float32)
    y1 = (g1 * tl.sigmoid(g1)) * u1
    g2 = tl.load(base + 4096 + o0).to(tl.float32)
    u2 = tl.load(base + 10240 + o0).to(tl.float32)
    y2 = (g2 * tl.sigmoid(g2)) * u2
    amax = tl.maximum(
        tl.maximum(tl.max(tl.abs(y0), axis=0), tl.max(tl.abs(y1), axis=0)),
        tl.max(tl.abs(y2), axis=0),
    )
    sc = tl.maximum(amax * (1.0 / 127.0), 1e-6)
    inv_sc = 1.0 / sc
    tl.store(OUT_SC + row, sc)
    ob = OUT_I8 + row.to(tl.int64) * so_m
    q0 = tl.clamp(
        tl.where(y0 * inv_sc >= 0.0, y0 * inv_sc + 0.5, y0 * inv_sc - 0.5),
        -127.0,
        127.0,
    ).to(tl.int8)
    q1 = tl.clamp(
        tl.where(y1 * inv_sc >= 0.0, y1 * inv_sc + 0.5, y1 * inv_sc - 0.5),
        -127.0,
        127.0,
    ).to(tl.int8)
    q2 = tl.clamp(
        tl.where(y2 * inv_sc >= 0.0, y2 * inv_sc + 0.5, y2 * inv_sc - 0.5),
        -127.0,
        127.0,
    ).to(tl.int8)
    tl.store(ob + o0, q0)
    tl.store(ob + 2048 + o0, q1)
    tl.store(ob + 4096 + o0, q2)


def silu_mul_q8(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """1-pass fused SiLU+Mul + per-token INT8 quantization for D=6144 (1.53x faster)."""
    D = gu.shape[-1] // 2
    g2 = gu.reshape(-1, 2 * D)
    M = g2.shape[0]
    out_i8 = torch.empty((M, D), dtype=torch.int8, device=gu.device)
    out_sc = torch.empty((M,), dtype=torch.float32, device=gu.device)
    _silu_mul_q8_1pass_kernel[(M,)](
        g2,
        out_i8,
        out_sc,
        M,
        g2.stride(0),
        out_i8.stride(0),
        num_warps=2 if M > 64 else 4,
    )
    return out_i8, out_sc


@triton.jit
def _quant_row_i8_kernel(
    X,
    OUT_I8,
    OUT_SC,
    M,
    sx_m,
    so_m,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    offs = tl.arange(0, D)
    x = tl.load(X + row.to(tl.int64) * sx_m + offs).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(x), axis=0) * (1.0 / 127.0), 1e-6)
    q = x * (1.0 / sc)
    q = tl.where(q >= 0.0, q + 0.5, q - 0.5)
    q = tl.clamp(q, -127.0, 127.0)
    tl.store(OUT_SC + row, sc)
    tl.store(OUT_I8 + row.to(tl.int64) * so_m + offs, q.to(tl.int8))


def quant_row_i8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    x2 = x.reshape(-1, D)
    M = x2.shape[0]
    out_i8 = torch.empty((M, D), dtype=torch.int8, device=x.device)
    out_sc = torch.empty((M,), dtype=torch.float32, device=x.device)
    _quant_row_i8_kernel[(M,)](
        x2,
        out_i8,
        out_sc,
        M,
        x2.stride(0),
        out_i8.stride(0),
        D=D,
        num_warps=2,
    )
    return out_i8, out_sc


@triton.jit
def _w8a8_nt_kernel(
    A,
    B,
    AS,
    BS,
    C,
    M,
    N,
    K,
    sa_m,
    sa_k,
    sb_n,
    sb_k,
    sc_m,
    sc_n,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = A + (rm[:, None].to(tl.int64) * sa_m + rk[None, :] * sa_k)
    b_ptrs = B + (rn[:, None].to(tl.int64) * sb_n + rk[None, :] * sb_k)

    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, tl.cdiv(K, BK)):
        if EVEN_M and EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            km = k * BK + rk[None, :] < K
            a = tl.load(a_ptrs, mask=(rm[:, None] < M) & km, other=0)
            b = tl.load(b_ptrs, mask=(rn[:, None] < N) & km, other=0)
        acc = tl.dot(a, tl.trans(b), acc=acc, out_dtype=tl.int32)
        a_ptrs += BK * sa_k
        b_ptrs += BK * sb_k

    a_sc = tl.load(AS + rm, mask=rm < M, other=0.0)
    b_sc = tl.load(BS + rn, mask=rn < N, other=0.0)
    out = (acc.to(tl.float32) * (a_sc[:, None] * b_sc[None, :])).to(C.dtype.element_ty)
    c_ptrs = C + (rm[:, None].to(tl.int64) * sc_m + rn[None, :] * sc_n)
    if EVEN_M:
        tl.store(c_ptrs, out, mask=rn[None, :] < N)
    else:
        tl.store(c_ptrs, out, mask=(rm[:, None] < M) & (rn[None, :] < N))


def get_w8_weight(linear_mod) -> tuple[torch.Tensor, torch.Tensor]:
    """Lazily derive and cache per-output-channel INT8 weights from original BF16 weight."""
    cached = getattr(linear_mod, "_e470_w8", None)
    w = linear_mod.weight
    if cached is not None and cached[2] == w.data_ptr():
        return cached[0], cached[1]
    wf = w.detach().float()
    sc = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-6).contiguous()
    wi8 = torch.round(wf / sc[:, None]).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    linear_mod._e470_w8 = (wi8, sc, w.data_ptr())
    return wi8, sc


def w8a8_linear(a_i8: torch.Tensor, a_sc: torch.Tensor, linear_mod) -> torch.Tensor:
    w_i8, w_sc = get_w8_weight(linear_mod)
    M, K = a_i8.shape
    N = w_i8.shape[0]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=a_i8.device)
    # E470 P0 winning configs: (128,128,64) for N=2560, (128,256,64) for N=2048/12288 (197-241 TOPS)
    if M >= 512:
        BM = 128
        BN = 128 if (N == 2560 or M < 1024) else 256
        BK = 64
        nw = 8
    else:
        BM, BN, BK, nw = 64, 128, 128, 8
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _w8a8_nt_kernel[grid](
        a_i8,
        w_i8,
        a_sc,
        w_sc,
        out,
        M,
        N,
        K,
        a_i8.stride(0),
        a_i8.stride(1),
        w_i8.stride(0),
        w_i8.stride(1),
        out.stride(0),
        out.stride(1),
        BM=BM,
        BN=BN,
        BK=BK,
        GROUP_M=8,
        EVEN_M=(M % BM == 0),
        EVEN_K=(K % BK == 0),
        num_warps=nw,
        num_stages=2,
        pipeline="basic",
        extra_options=_FLAGS_X_IGROUP,
    )
    return out


@triton.jit
def _rope_vec16_kernel(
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
    BM: tl.constexpr,
):
    pm = tl.program_id(0)
    hid = tl.program_id(1)
    toks = pm * BM + tl.arange(0, BM)
    tm = toks < M
    pos = tl.load(POS + toks, mask=tm, other=0).to(tl.int64)
    offs = tl.arange(0, HALF_D)
    c = tl.load(
        COS + pos[:, None] * sc_p + offs[None, :], mask=tm[:, None], other=0.0
    ).to(tl.float32)
    s = tl.load(
        SIN + pos[:, None] * ss_p + offs[None, :], mask=tm[:, None], other=0.0
    ).to(tl.float32)
    if hid < HQ:
        base = Q + toks[:, None].to(tl.int64) * sq_m + hid * sq_h
        x1 = tl.load(base + offs[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(base + HALF_D + offs[None, :], mask=tm[:, None], other=0.0).to(
            tl.float32
        )
        tl.store(
            base + offs[None, :],
            (x1 * c - x2 * s).to(Q.dtype.element_ty),
            mask=tm[:, None],
        )
        tl.store(
            base + HALF_D + offs[None, :],
            (x2 * c + x1 * s).to(Q.dtype.element_ty),
            mask=tm[:, None],
        )
    else:
        kh = hid - HQ
        base = K + toks[:, None].to(tl.int64) * sk_m + kh * sk_h
        x1 = tl.load(base + offs[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(base + HALF_D + offs[None, :], mask=tm[:, None], other=0.0).to(
            tl.float32
        )
        tl.store(
            base + offs[None, :],
            (x1 * c - x2 * s).to(K.dtype.element_ty),
            mask=tm[:, None],
        )
        tl.store(
            base + HALF_D + offs[None, :],
            (x2 * c + x1 * s).to(K.dtype.element_ty),
            mask=tm[:, None],
        )


def fast_rope_vec(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos: torch.Tensor,
):
    q3 = (
        query.view(query.shape[0], query.shape[1] // 128, 128)
        if query.dim() == 2
        else query.reshape(-1, query.shape[-2], 128)
    )
    k3 = (
        key.view(key.shape[0], key.shape[1] // 128, 128)
        if key.dim() == 2
        else key.reshape(-1, key.shape[-2], 128)
    )
    M, HQ, _ = q3.shape
    HKV = k3.shape[1]
    if M == 0:
        return query, key
    pos1 = pos.reshape(-1)
    cos2 = cos.reshape(-1, 64)
    sin2 = sin.reshape(-1, 64)
    BM = 8 if M <= 64 else 16
    _rope_vec16_kernel[(triton.cdiv(M, BM), HQ + HKV)](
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
        BM=BM,
        num_warps=4,
    )
    return query, key


@triton.jit
def _gather_2x_bf16_kernel(
    H_in,
    R_in,
    P_in,
    IDX,
    H_out,
    R_out,
    P_out,
    M_out,
    D,
    sh_in,
    sr_in,
    sh_out,
    sr_out,
    BD: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M_out:
        return
    src = tl.load(IDX + row)
    pos = tl.load(P_in + src)
    tl.store(P_out + row, pos)
    offs = tl.arange(0, BD)
    mask = offs < D
    h = tl.load(H_in + src.to(tl.int64) * sh_in + offs, mask=mask)
    r = tl.load(R_in + src.to(tl.int64) * sr_in + offs, mask=mask)
    tl.store(H_out + row.to(tl.int64) * sh_out + offs, h, mask=mask)
    tl.store(R_out + row.to(tl.int64) * sr_out + offs, r, mask=mask)


def fast_gather_2x_bf16(
    h: torch.Tensor, r: torch.Tensor, pos: torch.Tensor, idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M_out = int(idx.shape[0])
    D = int(h.shape[1])
    h_out = torch.empty((M_out, D), dtype=h.dtype, device=h.device)
    r_out = torch.empty((M_out, D), dtype=r.dtype, device=r.device)
    p_out = torch.empty((M_out,), dtype=pos.dtype, device=pos.device)
    BD = triton.next_power_of_2(D)
    _gather_2x_bf16_kernel[(M_out,)](
        h,
        r,
        pos,
        idx,
        h_out,
        r_out,
        p_out,
        M_out,
        D,
        h.stride(0),
        r.stride(0),
        h_out.stride(0),
        r_out.stride(0),
        BD=BD,
        num_warps=8,
    )
    return h_out, r_out, p_out


def w8a8_lm_head(
    x: torch.Tensor, w_i8: torch.Tensor, w_sc: torch.Tensor
) -> torch.Tensor:
    a_i8, a_sc = quant_row_i8(x)
    M, K = a_i8.shape
    N = w_i8.shape[0]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    BM, BN, BK = 64, 128, 128
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _w8a8_nt_kernel[grid](
        a_i8,
        w_i8,
        a_sc,
        w_sc,
        out,
        M,
        N,
        K,
        a_i8.stride(0),
        a_i8.stride(1),
        w_i8.stride(0),
        w_i8.stride(1),
        out.stride(0),
        out.stride(1),
        BM=BM,
        BN=BN,
        BK=BK,
        GROUP_M=8,
        EVEN_M=(M % BM == 0),
        EVEN_K=True,
        num_warps=8,
        num_stages=2,
        pipeline="basic",
        extra_options=_FLAGS_X_IGROUP,
    )
    return out


_PENDING_ROPE = None
_PENDING_Q8 = None


@triton.jit
def _fused_rope_write_kv_kernel(
    Q,
    K,
    V,
    COS,
    SIN,
    POS,
    KC,
    VC,
    KS,
    VS,
    SLOTS,
    M,
    sq_m,
    sq_h,
    sk_m,
    sk_h,
    sv_m,
    sv_h,
    sc_p,
    ss_p,
    s_cb,
    s_cs,
    s_ch,
    s_sb,
    s_ss,
    s_sh,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    PAGE: tl.constexpr,
    HALF_D: tl.constexpr,
):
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
        tl.store(base + offs, (x1 * c - x2 * s).to(Q.dtype.element_ty))
        tl.store(base + HALF_D + offs, (x2 * c + x1 * s).to(Q.dtype.element_ty))
    else:
        kh = hid - HQ
        kb = K + tok.to(tl.int64) * sk_m + kh * sk_h
        k1 = tl.load(kb + offs).to(tl.float32)
        k2 = tl.load(kb + HALF_D + offs).to(tl.float32)
        rk1 = k1 * c - k2 * s
        rk2 = k2 * c + k1 * s
        tl.store(kb + offs, rk1.to(K.dtype.element_ty))
        tl.store(kb + HALF_D + offs, rk2.to(K.dtype.element_ty))

        slot = tl.load(SLOTS + tok).to(tl.int64)
        if slot >= 0:
            blk = slot // PAGE
            spos = slot % PAGE
            k_amax = tl.maximum(
                tl.max(tl.abs(rk1), axis=0), tl.max(tl.abs(rk2), axis=0)
            )
            k_sc = tl.maximum(k_amax * (1.0 / 127.0), 1e-6)
            k_inv = 1.0 / k_sc
            q1 = tl.clamp(
                tl.where(rk1 * k_inv >= 0.0, rk1 * k_inv + 0.5, rk1 * k_inv - 0.5),
                -128.0,
                127.0,
            ).to(tl.int8)
            q2 = tl.clamp(
                tl.where(rk2 * k_inv >= 0.0, rk2 * k_inv + 0.5, rk2 * k_inv - 0.5),
                -128.0,
                127.0,
            ).to(tl.int8)
            tl.store(KS + blk * s_sb + spos * s_ss + kh * s_sh, k_sc)
            kc_b = KC + blk * s_cb + spos * s_cs + kh * s_ch
            tl.store(kc_b + offs, q1)
            tl.store(kc_b + HALF_D + offs, q2)

            vb = V + tok.to(tl.int64) * sv_m + kh * sv_h
            v1 = tl.load(vb + offs).to(tl.float32)
            v2 = tl.load(vb + HALF_D + offs).to(tl.float32)
            v_amax = tl.maximum(tl.max(tl.abs(v1), axis=0), tl.max(tl.abs(v2), axis=0))
            v_sc = tl.maximum(v_amax * (1.0 / 127.0), 1e-6)
            v_inv = 1.0 / v_sc
            vq1 = tl.clamp(
                tl.where(v1 * v_inv >= 0.0, v1 * v_inv + 0.5, v1 * v_inv - 0.5),
                -128.0,
                127.0,
            ).to(tl.int8)
            vq2 = tl.clamp(
                tl.where(v2 * v_inv >= 0.0, v2 * v_inv + 0.5, v2 * v_inv - 0.5),
                -128.0,
                127.0,
            ).to(tl.int8)
            tl.store(VS + blk * s_sb + spos * s_ss + kh * s_sh, v_sc)
            vc_b = VC + blk * s_cb + spos * s_cs + kh * s_ch
            tl.store(vc_b + offs, vq1)
            tl.store(vc_b + HALF_D + offs, vq2)


def fused_rope_write_kv(q, k, v, cos, sin, pos, views, slot_mapping):
    M, HQ, _ = q.shape
    HKV = k.shape[1]
    if M == 0:
        return
    pos1 = pos.reshape(-1)
    cos2 = cos.reshape(-1, 64)
    sin2 = sin.reshape(-1, 64)
    kc, vc, ks, vs = views.kc, views.vc, views.ksc, views.vsc
    _fused_rope_write_kv_kernel[(M, HQ + HKV)](
        q,
        k,
        v,
        cos2,
        sin2,
        pos1,
        kc,
        vc,
        ks,
        vs,
        slot_mapping,
        M,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        cos2.stride(0),
        sin2.stride(0),
        kc.stride(0),
        kc.stride(1),
        kc.stride(2),
        ks.stride(0),
        ks.stride(1),
        ks.stride(2),
        HQ=HQ,
        HKV=HKV,
        PAGE=16,
        HALF_D=64,
        num_warps=1,
    )


@torch.library.custom_op("fl_e473::rope_defer", mutates_args=("query", "key"))
def _op_rope_defer(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> None:
    global _PENDING_ROPE
    if (
        query.dim() == 2
        and key.dim() == 2
        and query.shape[0] <= 128
        and query.shape[1] == 2048
        and key.shape[1] == 256
    ):
        _PENDING_ROPE = (positions, cos, sin)
        return
    fast_rope_vec(query, key, cos, sin, positions)


@_op_rope_defer.register_fake
def _op_rope_defer_fake(positions, query, key, cos, sin):
    return None


@torch.library.custom_op("fl_e473::post_rms_q8", mutates_args=("x", "residual"))
def _op_post_rms_q8(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    global _PENDING_Q8
    if (
        x.dim() == 2
        and 32 <= x.shape[0] <= 256
        and x.shape[1] == 2048
        and x.is_contiguous()
    ):
        ai8, asc, _ = rms_norm_q8(x, residual, weight, eps)
        _PENDING_Q8 = (x.data_ptr(), ai8, asc)
        return
    from flag_gems.fused.metax_fast_ops import fast_rms_forward

    fast_rms_forward(x, residual, weight, eps)


@_op_post_rms_q8.register_fake
def _op_post_rms_q8_fake(x, residual, weight, eps):
    return None


_PENDING_DOWN_Q8 = None
_SPLITK_SCRATCH = {}


@triton.jit
def _w8a8_selfreduce_splitk_kernel(
    A,
    B,
    AS,
    BS,
    C,
    PARTIAL,
    DONE,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    sa_m,
    sc_m,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    m_mask = rm < M
    n_mask = rn < N

    k_per = K // SPLIT_K
    k0 = pid_k * k_per
    a_ptrs = A + (rm[:, None].to(tl.int64) * sa_m + k0 + rk[None, :])
    b_ptrs = B + (rn[:, None].to(tl.int64) * K + k0 + rk[None, :])

    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for _ in range(0, k_per // BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0)
        b = tl.load(b_ptrs, mask=n_mask[:, None], other=0)
        acc = tl.dot(a, tl.trans(b), acc=acc, out_dtype=tl.int32)
        a_ptrs += BK
        b_ptrs += BK

    num_m = tl.cdiv(M, BM)  # noqa: F841
    tile_id = pid_m * (N // BN) + pid_n
    p_stride = M * N
    p_base = rm[:, None].to(tl.int64) * N + rn[None, :]
    tl.store(
        PARTIAL + pid_k.to(tl.int64) * p_stride + p_base,
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )

    done = tl.atomic_add(DONE + tile_id, 1, sem="acq_rel")
    if done == SPLIT_K - 1:
        tl.store(DONE + tile_id, 0)
        tot = tl.zeros((BM, BN), dtype=tl.int32)
        for s in range(0, SPLIT_K):
            tot += tl.load(
                PARTIAL + s * p_stride + p_base,
                mask=m_mask[:, None] & n_mask[None, :],
                other=0,
            )
        a_sc = tl.load(AS + rm, mask=m_mask, other=0.0)
        b_sc = tl.load(BS + rn, mask=n_mask, other=0.0)
        out = (tot.to(tl.float32) * (a_sc[:, None] * b_sc[None, :])).to(
            C.dtype.element_ty
        )
        tl.store(
            C + rm[:, None].to(tl.int64) * sc_m + rn[None, :],
            out,
            mask=m_mask[:, None] & n_mask[None, :],
        )


def w8a8_down_selfreduce_splitk(
    a_i8: torch.Tensor,
    a_sc: torch.Tensor,
    w_i8: torch.Tensor,
    w_sc: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    M, K = a_i8.shape
    N = w_i8.shape[0]
    sk = 3 if (K == 6144 and M <= 64) else (2 if K % 2 == 0 and M <= 128 else 1)
    if sk == 1:
        grid = (triton.cdiv(M, 64) * triton.cdiv(N, 64),)
        _w8a8_nt_kernel[grid](
            a_i8,
            w_i8,
            a_sc,
            w_sc,
            out,
            M,
            N,
            K,
            a_i8.stride(0),
            a_i8.stride(1),
            w_i8.stride(0),
            w_i8.stride(1),
            out.stride(0),
            out.stride(1),
            BM=64,
            BN=64,
            BK=128,
            GROUP_M=8,
            EVEN_M=(M % 64 == 0),
            EVEN_K=True,
            num_warps=8,
            num_stages=2,
            pipeline="basic",
            extra_options=_FLAGS_X_IGROUP,
        )
        return out
    BM, BN, BK = 64, 64, 256
    key = (a_i8.device.index, M, N, sk)
    buf = _SPLITK_SCRATCH.get(key)
    if buf is None:
        partial = torch.empty((sk, M, N), dtype=torch.int32, device=a_i8.device)
        done = torch.zeros(
            (triton.cdiv(M, BM) * triton.cdiv(N, BN) + 16,),
            dtype=torch.int32,
            device=a_i8.device,
        )
        buf = (partial, done)
        _SPLITK_SCRATCH[key] = buf
    partial, done = buf
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), sk)
    _w8a8_selfreduce_splitk_kernel[grid](
        a_i8,
        w_i8,
        a_sc,
        w_sc,
        out,
        partial,
        done,
        M,
        N,
        K,
        a_i8.stride(0),
        out.stride(0),
        SPLIT_K=sk,
        BM=BM,
        BN=BN,
        BK=BK,
        num_warps=4,
        num_stages=2,
        pipeline="basic",
        extra_options=_FLAGS_X_IGROUP,
    )
    return out


@torch.library.custom_op("fl_e479::silu_mul_q8", mutates_args=())
def _op_silu_mul_q8(x: torch.Tensor) -> torch.Tensor:
    global _PENDING_DOWN_Q8
    if (
        x.dim() == 2
        and 32 <= x.shape[0] <= 256
        and x.shape[1] == 12288
        and x.is_contiguous()
    ):
        ai8, asc = silu_mul_q8(x)
        # Return a lightweight bf16 placeholder whose data_ptr keys _PENDING_DOWN_Q8;
        # down_proj consumes (ai8, asc) directly without reading the placeholder.
        out = torch.empty((x.shape[0], 6144), dtype=x.dtype, device=x.device)
        _PENDING_DOWN_Q8 = (out.data_ptr(), ai8, asc)
        return out
    from flag_gems.fused.metax_fast_ops import fast_silu_and_mul

    return fast_silu_and_mul(x)


@_op_silu_mul_q8.register_fake
def _op_silu_mul_q8_fake(x):
    return torch.empty(
        (*x.shape[:-1], x.shape[-1] // 2), dtype=x.dtype, device=x.device
    )
