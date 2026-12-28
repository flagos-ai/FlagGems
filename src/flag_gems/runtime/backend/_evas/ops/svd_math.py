import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic


@triton.jit
def _rank2_svd_kernel(
    A,
    U,
    S,
    V,
    M: tl.constexpr,
    N: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    offs = tl.arange(0, BLOCK_R)[None, :]
    eps = 1e-20
    if TALL:
        mask = (pid[:, None] < BATCH) & (offs < M)
        base = A + pid[:, None] * M * N
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(base + offs + M, mask=mask, other=0.0).to(tl.float32)
    else:
        mask = (pid[:, None] < BATCH) & (offs < N)
        base = A + pid[:, None] * M * N
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(base + N + offs, mask=mask, other=0.0).to(tl.float32)
    aa = tl.sum(x * x, axis=1)
    bb = tl.sum(y * y, axis=1)
    ab = tl.sum(x * y, axis=1)
    diff = aa - bb
    root = tl.sqrt(diff * diff + 4.0 * ab * ab)
    l0 = tl.maximum(0.0, 0.5 * (aa + bb + root))
    det = tl.maximum(0.0, aa * bb - ab * ab)
    l1 = tl.where(l0 > eps, det / l0, 0.0)
    s0 = tl.sqrt(l0)
    s1 = tl.sqrt(l1)
    ab_abs = tl.abs(ab)
    aa_ge_bb = aa >= bb
    vx0 = tl.where(ab_abs > eps, ab, tl.where(aa_ge_bb, 1.0, 0.0))
    vy0 = tl.where(ab_abs > eps, l0 - aa, tl.where(aa_ge_bb, 0.0, 1.0))
    inv_norm = tl.rsqrt(vx0 * vx0 + vy0 * vy0 + eps)
    vx0 = vx0 * inv_norm
    vy0 = vy0 * inv_norm
    vx1 = -vy0
    vy1 = vx0
    sbase = S + pid * 2
    tl.store(sbase, s0, mask=pid < BATCH)
    tl.store(sbase + 1, s1, mask=pid < BATCH)
    inv_s0 = tl.where(s0 > eps, 1.0 / s0, 0.0)
    inv_s1 = tl.where(s1 > eps, 1.0 / s1, 0.0)
    if TALL:
        ubase = U + pid[:, None] * M * 2
        u0 = (x * vx0[:, None] + y * vy0[:, None]) * inv_s0[:, None]
        basis0 = tl.where(offs == 0, 1.0, 0.0)
        basis1 = tl.where(offs == 1, 1.0, 0.0)
        u0 = tl.where(s0[:, None] > eps, u0, basis0)
        u1 = (x * vx1[:, None] + y * vy1[:, None]) * inv_s1[:, None]
        u0_first = tl.sum(tl.where(offs == 0, u0, 0.0), axis=1)
        anchor = tl.where(tl.abs(u0_first[:, None]) < 0.70710678, basis0, basis1)
        dot = tl.sum(anchor * u0, axis=1)
        fallback_u1 = anchor - dot[:, None] * u0
        fallback_norm = tl.sum(fallback_u1 * fallback_u1, axis=1)
        fallback_u1 = fallback_u1 * tl.rsqrt(fallback_norm[:, None] + eps)
        u1 = tl.where(s1[:, None] > s0[:, None] * 0.0005, u1, fallback_u1)
        tl.store(ubase + offs, u0, mask=mask)
        tl.store(ubase + offs + M, u1, mask=mask)
        vbase = V + pid * 4
        tl.store(vbase, vx0, mask=pid < BATCH)
        tl.store(vbase + 1, vx1, mask=pid < BATCH)
        tl.store(vbase + 2, vy0, mask=pid < BATCH)
        tl.store(vbase + 3, vy1, mask=pid < BATCH)
    else:
        ubase = U + pid * 4
        tl.store(ubase, vx0, mask=pid < BATCH)
        tl.store(ubase + 1, vx1, mask=pid < BATCH)
        tl.store(ubase + 2, vy0, mask=pid < BATCH)
        tl.store(ubase + 3, vy1, mask=pid < BATCH)
        vbase = V + pid[:, None] * N * 2
        v0 = (x * vx0[:, None] + y * vy0[:, None]) * inv_s0[:, None]
        basis0 = tl.where(offs == 0, 1.0, 0.0)
        basis1 = tl.where(offs == 1, 1.0, 0.0)
        v0 = tl.where(s0[:, None] > eps, v0, basis0)
        v1 = (x * vx1[:, None] + y * vy1[:, None]) * inv_s1[:, None]
        v0_first = tl.sum(tl.where(offs == 0, v0, 0.0), axis=1)
        anchor = tl.where(tl.abs(v0_first[:, None]) < 0.70710678, basis0, basis1)
        dot = tl.sum(anchor * v0, axis=1)
        fallback_v1 = anchor - dot[:, None] * v0
        fallback_norm = tl.sum(fallback_v1 * fallback_v1, axis=1)
        fallback_v1 = fallback_v1 * tl.rsqrt(fallback_norm[:, None] + eps)
        v1 = tl.where(s1[:, None] > s0[:, None] * 0.0005, v1, fallback_v1)
        tl.store(vbase + offs, v0, mask=mask)
        tl.store(vbase + offs + N, v1, mask=mask)


@triton.jit
def _rank2_svd_tiny_kernel(
    A,
    U,
    S,
    V,
    BATCH: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    r = tl.arange(0, BLOCK_R)
    bb = b[:, None]
    rr = r[None, :]
    bmask = b < BATCH
    eps = 1e-20
    if TALL:
        mask = (bb < BATCH) & (rr < M)
        base = A + bb * M * N + rr
        x = tl.load(base, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(base + M, mask=mask, other=0.0).to(tl.float32)
    else:
        mask = (bb < BATCH) & (rr < N)
        base = A + bb * M * N + rr
        x = tl.load(base, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(base + N, mask=mask, other=0.0).to(tl.float32)
    aa = tl.sum(x * x, axis=1)
    bbv = tl.sum(y * y, axis=1)
    ab = tl.sum(x * y, axis=1)
    diff = aa - bbv
    root = tl.sqrt(diff * diff + 4.0 * ab * ab)
    l0 = tl.maximum(0.0, 0.5 * (aa + bbv + root))
    det = tl.maximum(0.0, aa * bbv - ab * ab)
    l1 = tl.where(l0 > eps, det / l0, 0.0)
    s0 = tl.sqrt(l0)
    s1 = tl.sqrt(l1)
    ab_abs = tl.abs(ab)
    aa_ge_bb = aa >= bbv
    vx0 = tl.where(ab_abs > eps, ab, tl.where(aa_ge_bb, 1.0, 0.0))
    vy0 = tl.where(ab_abs > eps, l0 - aa, tl.where(aa_ge_bb, 0.0, 1.0))
    inv_norm = tl.rsqrt(vx0 * vx0 + vy0 * vy0 + eps)
    vx0 = vx0 * inv_norm
    vy0 = vy0 * inv_norm
    vx1 = -vy0
    vy1 = vx0
    tl.store(S + b * 2, s0, mask=bmask)
    tl.store(S + b * 2 + 1, s1, mask=bmask)
    inv_s0 = tl.where(s0 > eps, 1.0 / s0, 0.0)
    inv_s1 = tl.where(s1 > eps, 1.0 / s1, 0.0)
    if TALL:
        u0 = (x * vx0[:, None] + y * vy0[:, None]) * inv_s0[:, None]
        u1 = (x * vx1[:, None] + y * vy1[:, None]) * inv_s1[:, None]
        ubase = U + bb * M * 2 + rr
        tl.store(ubase, u0, mask=mask)
        tl.store(ubase + M, u1, mask=mask)
        vbase = V + b * 4
        tl.store(vbase, vx0, mask=bmask)
        tl.store(vbase + 1, vx1, mask=bmask)
        tl.store(vbase + 2, vy0, mask=bmask)
        tl.store(vbase + 3, vy1, mask=bmask)
    else:
        ubase = U + b * 4
        tl.store(ubase, vx0, mask=bmask)
        tl.store(ubase + 1, vx1, mask=bmask)
        tl.store(ubase + 2, vy0, mask=bmask)
        tl.store(ubase + 3, vy1, mask=bmask)
        v0 = (x * vx0[:, None] + y * vy0[:, None]) * inv_s0[:, None]
        v1 = (x * vx1[:, None] + y * vy1[:, None]) * inv_s1[:, None]
        vbase = V + bb * N * 2 + rr
        tl.store(vbase, v0, mask=mask)
        tl.store(vbase + N, v1, mask=mask)


@triton.jit
def _small_jacobi_svd_kernel(
    A,
    A_WORK,
    V_WORK,
    U,
    S,
    V,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWEEPS: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    rows = tl.arange(0, BLOCK_R)[None, :]
    cols = tl.arange(0, BLOCK_K)[None, :]
    row_mask = (pid[:, None] < BATCH) & (rows < ROWS)
    col_mask = (pid[:, None] < BATCH) & (cols < K)
    eps = 1e-20
    a_base = A + pid[:, None] * M * N
    aw_base = A_WORK + pid[:, None] * K * ROWS
    vw_base = V_WORK + pid[:, None] * K * K
    for j in tl.static_range(0, K):
        if TALL:
            vals = tl.load(a_base + j * M + rows, mask=row_mask, other=0.0).to(
                tl.float32
            )
        else:
            vals = tl.load(a_base + j * N + rows, mask=row_mask, other=0.0).to(
                tl.float32
            )
        tl.store(aw_base + j * ROWS + rows, vals, mask=row_mask)
        ident_col = tl.where(cols == j, 1.0, 0.0)
        tl.store(vw_base + j * K + cols, ident_col, mask=col_mask)
    for _ in tl.static_range(0, SWEEPS):
        for p in tl.static_range(0, K):
            for q in tl.static_range(p + 1, K):
                ap = tl.load(aw_base + p * ROWS + rows, mask=row_mask, other=0.0)
                aq = tl.load(aw_base + q * ROWS + rows, mask=row_mask, other=0.0)
                alpha = tl.sum(ap * ap, axis=1)
                beta = tl.sum(aq * aq, axis=1)
                gamma = tl.sum(ap * aq, axis=1)
                abs_gamma = tl.abs(gamma)
                threshold = 1e-07 * tl.sqrt(alpha * beta + eps)
                active = abs_gamma > threshold
                safe_gamma = tl.where(active, gamma, 1.0)
                tau = (beta - alpha) / (2.0 * safe_gamma)
                sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
                t = sign_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
                c = tl.rsqrt(1.0 + t * t)
                s_rot = t * c
                c = tl.where(active, c, 1.0)
                s_rot = tl.where(active, s_rot, 0.0)
                new_ap = c[:, None] * ap - s_rot[:, None] * aq
                new_aq = s_rot[:, None] * ap + c[:, None] * aq
                tl.store(aw_base + p * ROWS + rows, new_ap, mask=row_mask)
                tl.store(aw_base + q * ROWS + rows, new_aq, mask=row_mask)
                vp = tl.load(vw_base + p * K + cols, mask=col_mask, other=0.0)
                vq = tl.load(vw_base + q * K + cols, mask=col_mask, other=0.0)
                new_vp = c[:, None] * vp - s_rot[:, None] * vq
                new_vq = s_rot[:, None] * vp + c[:, None] * vq
                tl.store(vw_base + p * K + cols, new_vp, mask=col_mask)
                tl.store(vw_base + q * K + cols, new_vq, mask=col_mask)
    s_idx = tl.arange(0, BLOCK_K)[None, :]
    s_vals = tl.full((BLOCK_B, BLOCK_K), 0.0, dtype=tl.float32)
    for j in tl.static_range(0, K):
        col = tl.load(aw_base + j * ROWS + rows, mask=row_mask, other=0.0)
        norm = tl.sqrt(tl.sum(col * col, axis=1))
        s_vals = tl.where(s_idx == j, norm[:, None], s_vals)
    ranks = tl.zeros((BLOCK_B, BLOCK_K), dtype=tl.int32)
    for i in tl.static_range(0, K):
        si = tl.sum(tl.where(s_idx == i, s_vals, 0.0), axis=1)
        beats = ((si[:, None] > s_vals) | (si[:, None] == s_vals) & (i < s_idx)) & (
            s_idx < K
        )
        ranks = ranks + beats.to(tl.int32)
    for j in tl.static_range(0, K):
        col = tl.load(aw_base + j * ROWS + rows, mask=row_mask, other=0.0)
        norm = tl.sum(tl.where(s_idx == j, s_vals, 0.0), axis=1)
        rank = tl.sum(tl.where(s_idx == j, ranks, 0), axis=1)
        inv_norm = tl.where(norm > eps, 1.0 / norm, 0.0)
        tl.store(S + pid * K + rank, norm, mask=pid < BATCH)
        basis = tl.load(vw_base + j * K + cols, mask=col_mask, other=0.0)
        if TALL:
            tl.store(
                U + pid[:, None] * M * K + rank[:, None] * M + rows,
                col * inv_norm[:, None],
                mask=row_mask,
            )
            tl.store(
                V + pid[:, None] * N * K + rank[:, None] * N + cols,
                basis,
                mask=col_mask,
            )
        else:
            tl.store(
                U + pid[:, None] * M * K + rank[:, None] * M + cols,
                basis,
                mask=col_mask,
            )
            tl.store(
                V + pid[:, None] * N * K + rank[:, None] * N + rows,
                col * inv_norm[:, None],
                mask=row_mask,
            )


@triton.jit
def _small_jacobi_svals_kernel(
    A,
    A_WORK,
    S,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWEEPS: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    rows = tl.arange(0, BLOCK_R)[None, :]
    s_idx = tl.arange(0, BLOCK_K)[None, :]
    row_mask = (pid[:, None] < BATCH) & (rows < ROWS)
    eps = 1e-20
    a_base = A + pid[:, None] * M * N
    aw_base = A_WORK + pid[:, None] * K * ROWS
    for j in tl.static_range(0, K):
        if TALL:
            vals = tl.load(a_base + j * M + rows, mask=row_mask, other=0.0).to(
                tl.float32
            )
        else:
            vals = tl.load(a_base + j * N + rows, mask=row_mask, other=0.0).to(
                tl.float32
            )
        tl.store(aw_base + j * ROWS + rows, vals, mask=row_mask)
    for _ in tl.static_range(0, SWEEPS):
        for p in tl.static_range(0, K):
            for q in tl.static_range(p + 1, K):
                ap = tl.load(aw_base + p * ROWS + rows, mask=row_mask, other=0.0)
                aq = tl.load(aw_base + q * ROWS + rows, mask=row_mask, other=0.0)
                alpha = tl.sum(ap * ap, axis=1)
                beta = tl.sum(aq * aq, axis=1)
                gamma = tl.sum(ap * aq, axis=1)
                abs_gamma = tl.abs(gamma)
                threshold = 1e-07 * tl.sqrt(alpha * beta + eps)
                active = abs_gamma > threshold
                safe_gamma = tl.where(active, gamma, 1.0)
                tau = (beta - alpha) / (2.0 * safe_gamma)
                sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
                t = sign_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
                c = tl.rsqrt(1.0 + t * t)
                s_rot = t * c
                c = tl.where(active, c, 1.0)
                s_rot = tl.where(active, s_rot, 0.0)
                new_ap = c[:, None] * ap - s_rot[:, None] * aq
                new_aq = s_rot[:, None] * ap + c[:, None] * aq
                tl.store(aw_base + p * ROWS + rows, new_ap, mask=row_mask)
                tl.store(aw_base + q * ROWS + rows, new_aq, mask=row_mask)
    s_vals = tl.full((BLOCK_B, BLOCK_K), 0.0, dtype=tl.float32)
    for j in tl.static_range(0, K):
        col = tl.load(aw_base + j * ROWS + rows, mask=row_mask, other=0.0)
        norm = tl.sqrt(tl.sum(col * col, axis=1))
        s_vals = tl.where(s_idx == j, norm[:, None], s_vals)
    ranks = tl.zeros((BLOCK_B, BLOCK_K), dtype=tl.int32)
    for i in tl.static_range(0, K):
        si = tl.sum(tl.where(s_idx == i, s_vals, 0.0), axis=1)
        beats = ((si[:, None] > s_vals) | (si[:, None] == s_vals) & (i < s_idx)) & (
            s_idx < K
        )
        ranks = ranks + beats.to(tl.int32)
    for j in tl.static_range(0, K):
        norm = tl.sum(tl.where(s_idx == j, s_vals, 0.0), axis=1)
        rank = tl.sum(tl.where(s_idx == j, ranks, 0), axis=1)
        tl.store(S + pid * K + rank, norm, mask=pid < BATCH)


@triton.jit
def _cyclic_jacobi_pair_valid_kernel(
    A_WORK,
    V_WORK,
    STEP,
    K: tl.constexpr,
    ROUND: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    batch = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    pair = tl.program_id(1)
    rows = tl.arange(0, BLOCK_R)[None, :]
    cols = tl.arange(0, BLOCK_K)[None, :]
    ring = ROUND - 1
    if K % 2 == 1:
        ghost_position = (STEP + ring - 1) % ring + 1
        ghost_pair = tl.minimum(ghost_position, ROUND - 1 - ghost_position)
        pair = tl.where(pair >= ghost_pair, pair + 1, pair)
    pos_p = pair
    pos_q = ROUND - 1 - pair
    p = tl.where(pos_p == 0, 0, (pos_p + ring - STEP - 1) % ring + 1)
    q = tl.where(pos_q == 0, 0, (pos_q + ring - STEP - 1) % ring + 1)
    valid_pair = (p < K) & (q < K)
    swap = p > q
    p2 = tl.where(swap, q, p)
    q2 = tl.where(swap, p, q)
    row_mask = (batch[:, None] < BATCH) & ((rows < ROWS) & valid_pair)
    col_mask = (batch[:, None] < BATCH) & ((cols < K) & valid_pair)
    aw_base = A_WORK + batch[:, None] * K * ROWS
    vw_base = V_WORK + batch[:, None] * K * K
    ap = tl.load(aw_base + p2 * ROWS + rows, mask=row_mask, other=0.0)
    aq = tl.load(aw_base + q2 * ROWS + rows, mask=row_mask, other=0.0)
    alpha = tl.sum(ap * ap, axis=1)
    beta = tl.sum(aq * aq, axis=1)
    gamma = tl.sum(ap * aq, axis=1)
    eps = 1e-20
    abs_gamma = tl.abs(gamma)
    threshold = 1e-07 * tl.sqrt(alpha * beta + eps)
    active = abs_gamma > threshold
    safe_gamma = tl.where(active, gamma, 1.0)
    tau = (beta - alpha) / (2.0 * safe_gamma)
    sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
    t = sign_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
    c = tl.rsqrt(1.0 + t * t)
    s_rot = t * c
    c = tl.where(active, c, 1.0)
    s_rot = tl.where(active, s_rot, 0.0)
    new_ap = c[:, None] * ap - s_rot[:, None] * aq
    new_aq = s_rot[:, None] * ap + c[:, None] * aq
    tl.store(aw_base + p2 * ROWS + rows, new_ap, mask=row_mask)
    tl.store(aw_base + q2 * ROWS + rows, new_aq, mask=row_mask)
    vp = tl.load(vw_base + p2 * K + cols, mask=col_mask, other=0.0)
    vq = tl.load(vw_base + q2 * K + cols, mask=col_mask, other=0.0)
    new_vp = c[:, None] * vp - s_rot[:, None] * vq
    new_vq = s_rot[:, None] * vp + c[:, None] * vq
    tl.store(vw_base + p2 * K + cols, new_vp, mask=col_mask)
    tl.store(vw_base + q2 * K + cols, new_vq, mask=col_mask)


@triton.jit
def _complex_svd_pick_orthonormal_v_kernel(
    VR_IN,
    VI_IN,
    VR_OUT,
    VI_OUT,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    REAL_K: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    batch = tl.program_id(0)
    rows = tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_K)
    row_mask = rows < ROWS
    col_mask = cols < K
    src_cols = cols * 2  # noqa: F841 - retained from the original kernel
    base = batch * ROWS * K
    vr = tl.load(
        VR_IN + base + cols[:, None] * ROWS + rows[None, :],
        mask=row_mask[None, :] & col_mask[:, None],
        other=0.0,
    )
    vi = tl.load(
        VI_IN + base + cols[:, None] * ROWS + rows[None, :],
        mask=row_mask[None, :] & col_mask[:, None],
        other=0.0,
    )
    for c in tl.static_range(0, 16):
        cur_mask = c < K
        cur_r = tl.sum(tl.where(cols[:, None] == c, vr, 0.0), axis=0)
        cur_i = tl.sum(tl.where(cols[:, None] == c, vi, 0.0), axis=0)
        for p in tl.static_range(0, c):
            prev_r = tl.sum(tl.where(cols[:, None] == p, vr, 0.0), axis=0)
            prev_i = tl.sum(tl.where(cols[:, None] == p, vi, 0.0), axis=0)
            coeff_r = tl.sum(
                tl.where(row_mask, prev_r * cur_r + prev_i * cur_i, 0.0), axis=0
            )
            coeff_i = tl.sum(
                tl.where(row_mask, prev_r * cur_i - prev_i * cur_r, 0.0), axis=0
            )
            cur_r -= prev_r * coeff_r - prev_i * coeff_i
            cur_i -= prev_r * coeff_i + prev_i * coeff_r
        norm_sq = tl.sum(tl.where(row_mask, cur_r * cur_r + cur_i * cur_i, 0.0), axis=0)
        inv_norm = tl.rsqrt(tl.maximum(norm_sq, 1e-20))
        cur_r *= inv_norm
        cur_i *= inv_norm
        vr = tl.where((cols[:, None] == c) & cur_mask, cur_r[None, :], vr)
        vi = tl.where((cols[:, None] == c) & cur_mask, cur_i[None, :], vi)
    out_base = batch * ROWS * K
    offsets = cols[:, None] * ROWS + rows[None, :]
    mask = row_mask[None, :] & col_mask[:, None]
    tl.store(VR_OUT + out_base + offsets, vr, mask=mask)
    tl.store(VI_OUT + out_base + offsets, vi, mask=mask)


@pointwise_dynamic(
    is_tensor=[True, True],
    promotion_methods=[((0, 1), "DEFAULT"), ((0, 1), "DEFAULT")],
    num_outputs=2,
)
@triton.jit
def _copy_complex_components(real, imag):
    return real, imag
