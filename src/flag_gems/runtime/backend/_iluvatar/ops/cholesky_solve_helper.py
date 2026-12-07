import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Two-sided Cholesky solve. Semantics match torch.ops.aten._cholesky_solve_helper
# on this device:  upper=False -> X = A^{-T} A^{-1} B,  upper=True -> X = A^{-1} A^{-T} B.
#
# Dispatch:
#   N <= 16 or N > 128: fused serial kernel (two substitution passes in one
#       program per (batch, k-chunk); forward pass solves M_lower y = B, backward
#       pass solves N_upper x = y, with (M, N) = (A, A.mT) or (A.mT, A)).
#   16 < N <= 128: parallel inversion + fused matmul (M = A^{-1} with one program
#       per matrix column, then X = M^T (M B) or M (M^T B) via tl.dot).
# ---------------------------------------------------------------------------


@triton.jit
def _solve_serial_kernel(
    B_ptr,
    M_ptr,
    N_ptr,
    X_ptr,
    N,
    K,
    B0,
    B1,
    B2,
    SB0,
    SB1,
    SB2,
    MB0,
    MB1,
    MB2,
    NB0,
    NB1,
    NB2,
    XB0,
    XB1,
    XB2,
    b_row,
    b_col,
    m_row,
    m_col,
    n_row,
    n_col,
    x_row,
    x_col,
    NC: tl.constexpr,
    KC: tl.constexpr,
):
    pid = tl.program_id(0)
    num_kc = tl.cdiv(K, KC)
    b = pid // num_kc
    kc = pid % num_kc

    b64 = b.to(tl.int64)
    c2 = b64 % B2
    t = b64 // B2
    c1 = t % B1
    t = t // B1
    c0 = t % B0

    s_boff = c0 * SB0 + c1 * SB1 + c2 * SB2
    m_boff = c0 * MB0 + c1 * MB1 + c2 * MB2
    n_boff = c0 * NB0 + c1 * NB1 + c2 * NB2
    x_boff = c0 * XB0 + c1 * XB1 + c2 * XB2

    rows64 = tl.arange(0, NC).to(tl.int64)
    rmask = rows64 < N
    kcols64 = (kc * KC + tl.arange(0, KC)).to(tl.int64)
    kmask = kcols64 < K

    # ---- pass 1: forward substitution (ascending, lower style on M) ----
    # Y is kept in the register residual via the add-back term, so pass 2 needs
    # no HBM reload of the intermediate result.
    r = tl.load(
        B_ptr + s_boff + rows64[:, None] * b_row + kcols64[None, :] * b_col,
        mask=rmask[:, None] & kmask[None, :],
        other=0.0,
    )
    a_next = tl.load(
        M_ptr + m_boff + rows64 * m_row + tl.full((), 0, tl.int64) * m_col,
        mask=rmask & (rows64 >= tl.full((), 0, tl.int64)),
        other=0.0,
    )
    for i in range(N):
        irow64 = tl.full((), i, tl.int64)
        a_i = a_next
        nxt = tl.minimum(i + 1, N - 1)
        a_next = tl.load(
            M_ptr + m_boff + rows64 * m_row + tl.full((), nxt, tl.int64) * m_col,
            mask=rmask & (rows64 >= tl.full((), nxt, tl.int64)),
            other=0.0,
        )
        sel = tl.where(rows64 == irow64, 1.0, 0.0)
        r_i = tl.sum(r * sel[:, None], axis=0)
        diag = tl.sum(a_i * sel)
        y_i = r_i * (1.0 / diag)
        tl.store(X_ptr + x_boff + irow64 * x_row + kcols64 * x_col, y_i, mask=kmask)
        r = r - a_i[:, None] * y_i[None, :] + sel[:, None] * y_i[None, :]

    # ---- pass 2: backward substitution (descending, upper style on N) ----
    a_next = tl.load(
        N_ptr + n_boff + rows64 * n_row + tl.full((), N - 1, tl.int64) * n_col,
        mask=rmask & (rows64 <= tl.full((), N - 1, tl.int64)),
        other=0.0,
    )
    for i in range(N):
        irow = N - 1 - i
        irow64 = tl.full((), irow, tl.int64)
        a_i = a_next
        nxt = tl.maximum(N - 2 - i, 0)
        a_next = tl.load(
            N_ptr + n_boff + rows64 * n_row + tl.full((), nxt, tl.int64) * n_col,
            mask=rmask & (rows64 <= tl.full((), nxt, tl.int64)),
            other=0.0,
        )
        sel = tl.where(rows64 == irow64, 1.0, 0.0)
        r_i = tl.sum(r * sel[:, None], axis=0)
        diag = tl.sum(a_i * sel)
        x_i = r_i * (1.0 / diag)
        tl.store(X_ptr + x_boff + irow64 * x_row + kcols64 * x_col, x_i, mask=kmask)
        r = r - a_i[:, None] * x_i[None, :]


@triton.jit
def _tri_inv_kernel(
    A_ptr,
    Minv_ptr,
    N,
    a_bs,
    m_bs,
    a_row,
    a_col,
    m_row,
    m_col,
    UPPER: tl.constexpr,
    NC: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // N
    j = pid % N
    rows64 = tl.arange(0, NC).to(tl.int64)
    rmask = rows64 < N
    j64 = tl.full((), j, tl.int64)
    a_base = b.to(tl.int64) * a_bs
    m_base = b.to(tl.int64) * m_bs
    r = tl.zeros((NC,), dtype=A_ptr.dtype.element_ty)

    if UPPER:
        a_next = tl.load(
            A_ptr + a_base + rows64 * a_row + j64 * a_col,
            mask=rmask & (rows64 <= j64),
            other=0.0,
        )
        for i in range(N):
            if i <= j:
                i64 = tl.full((), j - i, tl.int64)
                a_i = a_next
                if i < j:
                    nxt = j - i - 1
                    a_next = tl.load(
                        A_ptr
                        + a_base
                        + rows64 * a_row
                        + tl.full((), nxt, tl.int64) * a_col,
                        mask=rmask & (rows64 <= tl.full((), nxt, tl.int64)),
                        other=0.0,
                    )
                sel = tl.where(rows64 == i64, 1.0, 0.0)
                r_i = tl.sum(r * sel)
                diag = tl.sum(a_i * sel)
                delta = tl.where(i64 == j64, 1.0, 0.0)
                m_ij = (delta - r_i) * (1.0 / diag)
                tl.store(Minv_ptr + m_base + i64 * m_row + j64 * m_col, m_ij)
                r = r + a_i * m_ij
    else:
        a_next = tl.load(
            A_ptr + a_base + rows64 * a_row + j64 * a_col,
            mask=rmask & (rows64 >= j64),
            other=0.0,
        )
        for i in range(N):
            if i >= j:
                i64 = tl.full((), i, tl.int64)
                a_i = a_next
                if i + 1 < N:
                    nxt = i + 1
                    a_next = tl.load(
                        A_ptr
                        + a_base
                        + rows64 * a_row
                        + tl.full((), nxt, tl.int64) * a_col,
                        mask=rmask & (rows64 >= tl.full((), nxt, tl.int64)),
                        other=0.0,
                    )
                sel = tl.where(rows64 == i64, 1.0, 0.0)
                r_i = tl.sum(r * sel)
                diag = tl.sum(a_i * sel)
                delta = tl.where(i64 == j64, 1.0, 0.0)
                m_ij = (delta - r_i) * (1.0 / diag)
                tl.store(Minv_ptr + m_base + i64 * m_row + j64 * m_col, m_ij)
                r = r + a_i * m_ij


@triton.jit
def _tri_inv_blk_kernel(
    A_ptr,
    Minv_ptr,
    N,
    a_bs,
    m_bs,
    a_row,
    a_col,
    m_row,
    m_col,
    UPPER: tl.constexpr,
    NBLK: tl.constexpr,
    NC: tl.constexpr,
):
    # Parallel triangular inversion of the diagonal blocks (block size = NC).
    # One program per (batch, block, column-within-block); each program runs the
    # serial substitution chain for one column restricted to its block.
    pid = tl.program_id(0)
    BLK = NC
    b = pid // (NBLK * BLK)
    t = pid % (NBLK * BLK)
    bl = t // BLK
    jl = t % BLK
    col0 = bl * BLK
    j = col0 + jl
    rows64 = (col0 + tl.arange(0, NC)).to(tl.int64)
    j64 = tl.full((), j, tl.int64)
    a_base = b.to(tl.int64) * a_bs
    m_base = b.to(tl.int64) * m_bs
    r = tl.zeros((NC,), dtype=tl.float32)

    if UPPER:
        a_next = tl.load(
            A_ptr + a_base + rows64 * a_row + j64 * a_col, mask=rows64 <= j64, other=0.0
        )
        for i in range(NC):
            row = j - i
            if row >= col0:
                row64 = tl.full((), row, tl.int64)
                a_i = a_next
                if row > col0:
                    a_next = tl.load(
                        A_ptr
                        + a_base
                        + rows64 * a_row
                        + tl.full((), row - 1, tl.int64) * a_col,
                        mask=rows64 <= tl.full((), row - 1, tl.int64),
                        other=0.0,
                    )
                sel = tl.where(rows64 == row64, 1.0, 0.0)
                r_i = tl.sum(r * sel)
                diag = tl.sum(a_i * sel)
                delta = tl.where(row64 == j64, 1.0, 0.0)
                m_ij = (delta - r_i) * (1.0 / diag)
                tl.store(Minv_ptr + m_base + row64 * m_row + j64 * m_col, m_ij)
                r = r + a_i * m_ij
    else:
        a_next = tl.load(
            A_ptr + a_base + rows64 * a_row + j64 * a_col, mask=rows64 >= j64, other=0.0
        )
        for i in range(NC):
            row = col0 + i
            if row >= j:
                row64 = tl.full((), row, tl.int64)
                a_i = a_next
                if row + 1 < col0 + NC:
                    a_next = tl.load(
                        A_ptr
                        + a_base
                        + rows64 * a_row
                        + tl.full((), row + 1, tl.int64) * a_col,
                        mask=rows64 >= tl.full((), row + 1, tl.int64),
                        other=0.0,
                    )
                sel = tl.where(rows64 == row64, 1.0, 0.0)
                r_i = tl.sum(r * sel)
                diag = tl.sum(a_i * sel)
                delta = tl.where(row64 == j64, 1.0, 0.0)
                m_ij = (delta - r_i) * (1.0 / diag)
                tl.store(Minv_ptr + m_base + row64 * m_row + j64 * m_col, m_ij)
                r = r + a_i * m_ij


@triton.jit
def _inv_offdiag_row_kernel(
    A_ptr,
    Minv_ptr,
    br,
    a_bs,
    m_bs,
    a_row,
    a_col,
    m_row,
    m_col,
    UPPER: tl.constexpr,
    NBLK: tl.constexpr,
    BLK: tl.constexpr,
):
    # One block-row of the off-diagonal inverse blocks:
    #   lower: M[br,bc] = -M[br,br] (L[br,bc] M[bc,bc] + sum_k L[br,k] M[k,bc])
    #   upper: M[br,bc] = -M[br,br] (A[br,bc] M[bc,bc] + sum_k A[br,k] M[k,bc])
    # Rows are launched in dependency order, so M[k,bc] (k > br) is already done.
    pid = tl.program_id(0)
    b = pid // NBLK
    bc = pid % NBLK
    if UPPER:
        if br < bc:
            rr0 = (br * BLK + tl.arange(0, BLK)).to(tl.int64)
            cc0 = (bc * BLK + tl.arange(0, BLK)).to(tl.int64)
            m_base = b.to(tl.int64) * m_bs
            a_base = b.to(tl.int64) * a_bs
            upm = rr0[:, None] <= rr0[None, :]
            M_diag = tl.load(
                Minv_ptr + m_base + rr0[:, None] * m_row + rr0[None, :] * m_col,
                mask=upm,
                other=0.0,
            )
            M_cc = tl.load(
                Minv_ptr + m_base + cc0[:, None] * m_row + cc0[None, :] * m_col,
                mask=upm,
                other=0.0,
            )
            A_brc = tl.load(
                A_ptr + a_base + rr0[:, None] * a_row + cc0[None, :] * a_col
            )
            acc = tl.dot(A_brc, M_cc)
            for k in range(br + 1, bc):
                kk0 = (k * BLK + tl.arange(0, BLK)).to(tl.int64)
                A_brk = tl.load(
                    A_ptr + a_base + rr0[:, None] * a_row + kk0[None, :] * a_col
                )
                M_kc = tl.load(
                    Minv_ptr + m_base + kk0[:, None] * m_row + cc0[None, :] * m_col
                )
                acc = acc + tl.dot(A_brk, M_kc)
            M_brc = -tl.dot(M_diag, acc)
            tl.store(
                Minv_ptr + m_base + rr0[:, None] * m_row + cc0[None, :] * m_col, M_brc
            )
    else:
        if br > bc:
            rr0 = (br * BLK + tl.arange(0, BLK)).to(tl.int64)
            cc0 = (bc * BLK + tl.arange(0, BLK)).to(tl.int64)
            m_base = b.to(tl.int64) * m_bs
            a_base = b.to(tl.int64) * a_bs
            lowm = rr0[:, None] >= rr0[None, :]
            M_diag = tl.load(
                Minv_ptr + m_base + rr0[:, None] * m_row + rr0[None, :] * m_col,
                mask=lowm,
                other=0.0,
            )
            M_cc = tl.load(
                Minv_ptr + m_base + cc0[:, None] * m_row + cc0[None, :] * m_col,
                mask=lowm,
                other=0.0,
            )
            L_brc = tl.load(
                A_ptr + a_base + rr0[:, None] * a_row + cc0[None, :] * a_col
            )
            acc = tl.dot(L_brc, M_cc)
            for k in range(bc + 1, br):
                kk0 = (k * BLK + tl.arange(0, BLK)).to(tl.int64)
                L_brk = tl.load(
                    A_ptr + a_base + rr0[:, None] * a_row + kk0[None, :] * a_col
                )
                M_kc = tl.load(
                    Minv_ptr + m_base + kk0[:, None] * m_row + cc0[None, :] * m_col
                )
                acc = acc + tl.dot(L_brk, M_kc)
            M_brc = -tl.dot(M_diag, acc)
            tl.store(
                Minv_ptr + m_base + rr0[:, None] * m_row + cc0[None, :] * m_col, M_brc
            )


@triton.jit
def _mm_solve_kernel(
    M_ptr,
    B_ptr,
    X_ptr,
    N,
    K,
    m_bs,
    b_bs,
    x_bs,
    m_row,
    m_col,
    b_row,
    b_col,
    x_row,
    x_col,
    UPPER: tl.constexpr,
    NC: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = tl.arange(0, NC)
    rmask = rows < N
    kcols = tl.arange(0, BK)
    kmask = kcols < K
    m_base = pid.to(tl.int64) * m_bs
    b_base = pid.to(tl.int64) * b_bs
    x_base = pid.to(tl.int64) * x_bs

    cols = tl.arange(0, NC)
    if UPPER:
        mmask = (rows[:, None] <= cols[None, :]) & rmask[:, None] & (cols[None, :] < N)
    else:
        mmask = (rows[:, None] >= cols[None, :]) & rmask[:, None] & (cols[None, :] < N)
    M = tl.load(
        M_ptr
        + m_base
        + rows[:, None].to(tl.int64) * m_row
        + cols[None, :].to(tl.int64) * m_col,
        mask=mmask,
        other=0.0,
    )

    B = tl.load(
        B_ptr
        + b_base
        + rows[:, None].to(tl.int64) * b_row
        + kcols[None, :].to(tl.int64) * b_col,
        mask=rmask[:, None] & kmask[None, :],
        other=0.0,
    )

    if UPPER:
        T = tl.dot(tl.trans(M), B)
        X = tl.dot(M, T)
    else:
        T = tl.dot(M, B)
        X = tl.dot(tl.trans(M), T)

    out_cols = tl.arange(0, BK)
    tl.store(
        X_ptr
        + x_base
        + rows[:, None].to(tl.int64) * x_row
        + out_cols[None, :].to(tl.int64) * x_col,
        X,
        mask=rmask[:, None] & (out_cols[None, :] < K),
    )


def run(self, A, upper):
    N = A.size(-1)
    assert A.size(-2) == N, "A must be square"

    if self.dim() == 1:
        self_v = self.unsqueeze(0).unsqueeze(-1)
        orig_shape = self.shape
    else:
        self_v = self
        orig_shape = None
    K = self_v.size(-1)
    assert self_v.size(-2) == N, "self rows must match A size"

    # ---- fast path: unbatched 2D (the benchmark shape family) ----
    if self.dim() == 2 and A.dim() == 2 and orig_shape is None:
        if self.numel() == 0 or A.numel() == 0:
            return torch.empty((N, K), dtype=self.dtype, device=self.device)
        out = torch.empty((N, K), dtype=self.dtype, device=self.device)
        if upper:
            M = A.transpose(-2, -1)
            Np = A
        else:
            M = A
            Np = A.transpose(-2, -1)
        NC = triton.next_power_of_2(N)
        if 16 <= N <= 128 and self_v.dtype == torch.float32:
            BK = max(16, triton.next_power_of_2(max(K, 1)))
            Minv = torch.empty_like(A)
            a_bs = N * N
            m_bs = N * N
            b_bs = N * K
            x_bs = N * K
            if N % 16 == 0:
                # blocked inversion: parallel diagonal blocks + tl.dot
                # off-diagonal blocks (block-row recurrence), then fused matmul.
                # N=64 uses 2x32 blocks (3 launches); other sizes use 16x16.
                if N == 64:
                    nblk = 2
                    BLK = 32
                else:
                    nblk = N // 16
                    BLK = 16
                _tri_inv_blk_kernel[(nblk * BLK,)](
                    A,
                    Minv,
                    N,
                    a_bs,
                    m_bs,
                    A.stride(-2),
                    A.stride(-1),
                    Minv.stride(-2),
                    Minv.stride(-1),
                    UPPER=upper,
                    NBLK=nblk,
                    NC=BLK,
                    num_warps=1,
                )
                rng = range(1, nblk) if not upper else range(nblk - 2, -1, -1)
                for br in rng:
                    _inv_offdiag_row_kernel[(nblk,)](
                        A,
                        Minv,
                        br,
                        a_bs,
                        m_bs,
                        A.stride(-2),
                        A.stride(-1),
                        Minv.stride(-2),
                        Minv.stride(-1),
                        UPPER=upper,
                        NBLK=nblk,
                        BLK=BLK,
                        num_warps=4,
                    )
            else:
                _tri_inv_kernel[(N,)](
                    A,
                    Minv,
                    N,
                    a_bs,
                    m_bs,
                    A.stride(-2),
                    A.stride(-1),
                    Minv.stride(-2),
                    Minv.stride(-1),
                    UPPER=upper,
                    NC=NC,
                    num_warps=1,
                )
            _mm_solve_kernel[(1,)](
                Minv,
                self_v,
                out,
                N,
                K,
                m_bs,
                b_bs,
                x_bs,
                Minv.stride(-2),
                Minv.stride(-1),
                self_v.stride(-2),
                self_v.stride(-1),
                out.stride(-2),
                out.stride(-1),
                UPPER=upper,
                NC=NC,
                BK=BK,
                num_warps=8,
            )
        else:
            KC = 1 if K <= 1 else (16 if K > 8 else 8)
            num_warps = 1 if NC <= 64 else 2
            num_kc = (K + KC - 1) // KC
            _solve_serial_kernel[(num_kc,)](
                self_v,
                M,
                Np,
                out,
                N,
                K,
                1,
                1,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                self_v.stride(-2),
                self_v.stride(-1),
                M.stride(-2),
                M.stride(-1),
                Np.stride(-2),
                Np.stride(-1),
                out.stride(-2),
                out.stride(-1),
                NC=NC,
                KC=KC,
                num_warps=num_warps,
            )
        return out

    # ---- generic path: batched / broadcast / 1D ----
    self_batch = self_v.shape[:-2]
    A_batch = A.shape[:-2]
    bshape = torch.broadcast_shapes(self_batch, A_batch)
    B_out = 1
    for d in bshape:
        B_out *= d

    if self_v.numel() == 0 or A.numel() == 0:
        out = torch.empty(bshape + (N, K), dtype=self.dtype, device=self.device)
        return out if orig_shape is None else out.view(orig_shape)

    out = torch.empty(bshape + (N, K), dtype=self.dtype, device=self.device)

    # Expand as views so both missing and singleton batch axes get stride zero.
    self_v = self_v.expand(bshape + (N, K))
    A = A.expand(bshape + (N, N))
    SB = self_v.stride()[:-2]
    AB = A.stride()[:-2]
    OB = out.stride()[: len(bshape)]

    def _triple(seq, default):
        t3 = [default] * 3
        for j, v in enumerate(reversed(seq)):
            t3[2 - j] = v
        return t3

    B3 = _triple(bshape, 1)
    SB3 = _triple(SB, 0)
    AB3 = _triple(AB, 0)
    OB3 = _triple(OB, 0)

    if upper:
        M = A.transpose(-2, -1)
        Np = A
    else:
        M = A
        Np = A.transpose(-2, -1)

    NC = triton.next_power_of_2(N)

    # Parallel inversion uses one stride per flattened batch. Keep independent
    # batch strides for broadcast or permuted inputs in the serial solver.
    if (
        16 <= N <= 128
        and self_v.dtype == torch.float32
        and (len(bshape) == 1 or (self_v.is_contiguous() and A.is_contiguous()))
    ):
        # parallel inversion + fused matmul
        BK = max(16, triton.next_power_of_2(max(K, 1)))
        Minv = torch.empty_like(A)
        a_bs = A.stride(-3) if A.dim() > 2 else N * N
        m_bs = Minv.stride(-3) if Minv.dim() > 2 else N * N
        b_bs = self_v.stride(-3) if self_v.dim() > 2 else N * K
        x_bs = out.stride(-3) if out.dim() > 2 else N * K
        if N % 16 == 0:
            # blocked inversion: parallel diagonal blocks + tl.dot
            # off-diagonal blocks (block-row recurrence), then fused matmul.
            # N=64 uses 2x32 blocks (3 launches); other sizes use 16x16.
            if N == 64:
                nblk = 2
                BLK = 32
            else:
                nblk = N // 16
                BLK = 16
            _tri_inv_blk_kernel[(B_out * nblk * BLK,)](
                A,
                Minv,
                N,
                a_bs,
                m_bs,
                A.stride(-2),
                A.stride(-1),
                Minv.stride(-2),
                Minv.stride(-1),
                UPPER=upper,
                NBLK=nblk,
                NC=BLK,
                num_warps=1,
            )
            rng = range(1, nblk) if not upper else range(nblk - 2, -1, -1)
            for br in rng:
                _inv_offdiag_row_kernel[(B_out * nblk,)](
                    A,
                    Minv,
                    br,
                    a_bs,
                    m_bs,
                    A.stride(-2),
                    A.stride(-1),
                    Minv.stride(-2),
                    Minv.stride(-1),
                    UPPER=upper,
                    NBLK=nblk,
                    BLK=BLK,
                    num_warps=4,
                )
        else:
            _tri_inv_kernel[(B_out * N,)](
                A,
                Minv,
                N,
                a_bs,
                m_bs,
                A.stride(-2),
                A.stride(-1),
                Minv.stride(-2),
                Minv.stride(-1),
                UPPER=upper,
                NC=NC,
                num_warps=1,
            )
        _mm_solve_kernel[(B_out,)](
            Minv,
            self_v,
            out,
            N,
            K,
            m_bs,
            b_bs,
            x_bs,
            Minv.stride(-2),
            Minv.stride(-1),
            self_v.stride(-2),
            self_v.stride(-1),
            out.stride(-2),
            out.stride(-1),
            UPPER=upper,
            NC=NC,
            BK=BK,
            num_warps=8,
        )
    else:
        # fused serial two-pass solve
        KC = 1 if K <= 1 else (16 if K > 8 else 8)
        num_warps = 1 if NC <= 64 else 2
        num_kc = (K + KC - 1) // KC
        grid = (B_out * num_kc,)
        _solve_serial_kernel[grid](
            self_v,
            M,
            Np,
            out,
            N,
            K,
            B3[0],
            B3[1],
            B3[2],
            SB3[0],
            SB3[1],
            SB3[2],
            AB3[0],
            AB3[1],
            AB3[2],
            AB3[0],
            AB3[1],
            AB3[2],
            OB3[0],
            OB3[1],
            OB3[2],
            self_v.stride(-2),
            self_v.stride(-1),
            M.stride(-2),
            M.stride(-1),
            Np.stride(-2),
            Np.stride(-1),
            out.stride(-2),
            out.stride(-1),
            NC=NC,
            KC=KC,
            num_warps=num_warps,
        )

    if orig_shape is not None:
        return out.view(orig_shape)
    return out
