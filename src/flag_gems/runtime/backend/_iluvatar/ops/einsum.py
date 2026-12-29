"""Triton implementation of torch.einsum for FlagGems.

Architecture
------------
``run(equation, *operands)`` parses the equation once per
(equation, per-operand shape/stride/dtype/device) signature, memoizes the fully
resolved launch plan in a module dict (metadata only -- no tensor values), and
then every call reduces to ``torch.empty`` + one Triton launch.

The device side is a single generic contraction kernel.  For a flat output index
``o`` and a flat reduction index ``r`` it decomposes coordinates with
constexpr division/modulo chains and forms, per operand, the element offset

    off = sum_j in_stride_sum(out_label_j) * coord_j(o)
        + sum_q in_stride_sum(red_label_q) * coord_q(r)

so intra-operand repeated labels (diagonal / trace), broadcast labels (a label
absent from an operand contributes coordinate 0 because its size-1 modulus makes
the coordinate vanish) and mixed free/summed structures all fall out of the same
code.  Products of all operands are accumulated in fp32 and narrowed once on the
store.  When the output is tiny but the reduction space is large the kernel is
split along the reduction axis into a 2-stage scheme (fp32 partial rows, then a
small reduction kernel) so the work still spans the device.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_MAX_OPERANDS = 4
_PLAN_CACHE = {}
_CACHE_LIMIT = 1024


# --------------------------------------------------------------------------- #
# device kernels
# --------------------------------------------------------------------------- #
@triton.jit
def _einsum_generic(
    p0,
    p1,
    p2,
    p3,
    out,
    n_iter,
    NUMEL_OUT: tl.constexpr,
    NUMEL_RED: tl.constexpr,
    NOUT: tl.constexpr,
    NRED: tl.constexpr,
    NUM_OPS: tl.constexpr,
    OST: tl.constexpr,
    OSZ: tl.constexpr,
    RST: tl.constexpr,
    RSZ: tl.constexpr,
    OLS: tl.constexpr,
    OLSZ: tl.constexpr,
    RLS: tl.constexpr,
    RLSZ: tl.constexpr,
    BLOCK_O: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SPLIT: tl.constexpr,
    IDX: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    pid_o = tl.program_id(0)
    pid_r = tl.program_id(1)
    offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
    mask_o = offs_o < NUMEL_OUT

    if NRED == 0:
        # no reduction: pure permutation / gather / broadcast product
        o_idx = offs_o.to(IDX)
        off0 = tl.zeros([BLOCK_O], dtype=IDX)
        for j in tl.static_range(NOUT):
            off0 += OLS[0][j] * ((o_idx // OST[j]) % OLSZ[0][j])
        res = tl.load(p0 + off0, mask=mask_o, other=0.0).to(tl.float32)
        if NUM_OPS > 1:
            off1 = tl.zeros([BLOCK_O], dtype=IDX)
            for j in tl.static_range(NOUT):
                off1 += OLS[1][j] * ((o_idx // OST[j]) % OLSZ[1][j])
            res = res * tl.load(p1 + off1, mask=mask_o, other=0.0).to(tl.float32)
        if NUM_OPS > 2:
            off2 = tl.zeros([BLOCK_O], dtype=IDX)
            for j in tl.static_range(NOUT):
                off2 += OLS[2][j] * ((o_idx // OST[j]) % OLSZ[2][j])
            res = res * tl.load(p2 + off2, mask=mask_o, other=0.0).to(tl.float32)
        if NUM_OPS > 3:
            off3 = tl.zeros([BLOCK_O], dtype=IDX)
            for j in tl.static_range(NOUT):
                off3 += OLS[3][j] * ((o_idx // OST[j]) % OLSZ[3][j])
            res = res * tl.load(p3 + off3, mask=mask_o, other=0.0).to(tl.float32)
    else:
        r_start = pid_r * n_iter * BLOCK_R
        # Accumulate lane-wise and reduce once after the loop: a per-iteration
        # cross-lane tl.sum puts a serial tree reduction on every loop trip,
        # which caps the reduction loops far below the bandwidth this device
        # demonstrates for the copy-style kernels.
        acc2 = tl.zeros([BLOCK_O, BLOCK_R], dtype=tl.float32)
        for i in range(0, n_iter):
            offs_r = r_start + i * BLOCK_R + tl.arange(0, BLOCK_R)
            mask_r = offs_r < NUMEL_RED
            mask2 = mask_o[:, None] & mask_r[None, :]
            o_idx = offs_o.to(IDX)
            r_idx = offs_r.to(IDX)
            off0 = tl.zeros([BLOCK_O, BLOCK_R], dtype=IDX)
            for j in tl.static_range(NOUT):
                off0 += OLS[0][j] * ((o_idx[:, None] // OST[j]) % OLSZ[0][j])
            for q in tl.static_range(NRED):
                off0 += RLS[0][q] * ((r_idx[None, :] // RST[q]) % RLSZ[0][q])
            res = tl.load(p0 + off0, mask=mask2, other=0.0).to(tl.float32)
            if NUM_OPS > 1:
                off1 = tl.zeros([BLOCK_O, BLOCK_R], dtype=IDX)
                for j in tl.static_range(NOUT):
                    off1 += OLS[1][j] * ((o_idx[:, None] // OST[j]) % OLSZ[1][j])
                for q in tl.static_range(NRED):
                    off1 += RLS[1][q] * ((r_idx[None, :] // RST[q]) % RLSZ[1][q])
                res = res * tl.load(p1 + off1, mask=mask2, other=0.0).to(tl.float32)
            if NUM_OPS > 2:
                off2 = tl.zeros([BLOCK_O, BLOCK_R], dtype=IDX)
                for j in tl.static_range(NOUT):
                    off2 += OLS[2][j] * ((o_idx[:, None] // OST[j]) % OLSZ[2][j])
                for q in tl.static_range(NRED):
                    off2 += RLS[2][q] * ((r_idx[None, :] // RST[q]) % RLSZ[2][q])
                res = res * tl.load(p2 + off2, mask=mask2, other=0.0).to(tl.float32)
            if NUM_OPS > 3:
                off3 = tl.zeros([BLOCK_O, BLOCK_R], dtype=IDX)
                for j in tl.static_range(NOUT):
                    off3 += OLS[3][j] * ((o_idx[:, None] // OST[j]) % OLSZ[3][j])
                for q in tl.static_range(NRED):
                    off3 += RLS[3][q] * ((r_idx[None, :] // RST[q]) % RLSZ[3][q])
                res = res * tl.load(p3 + off3, mask=mask2, other=0.0).to(tl.float32)
            acc2 += res
        res = tl.sum(acc2, axis=1)

    if SPLIT:
        tl.store(out + pid_r * NUMEL_OUT + offs_o, res, mask=mask_o)
    else:
        tl.store(out + offs_o, res.to(OUT_DTYPE), mask=mask_o)


@triton.jit
def _einsum_reduce_splits(
    ws,
    out,
    NUMEL_OUT: tl.constexpr,
    NSPLIT: tl.constexpr,
    BLOCK_O: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_O + tl.arange(0, BLOCK_O)
    mask = offs < NUMEL_OUT
    acc = tl.zeros([BLOCK_O], dtype=tl.float32)
    for s in tl.static_range(NSPLIT):
        acc += tl.load(ws + s * NUMEL_OUT + offs, mask=mask, other=0.0)
    tl.store(out + offs, acc.to(OUT_DTYPE), mask=mask)


@triton.jit
def _einsum_transpose2d(
    a_ptr,
    out_ptr,
    A_R: tl.constexpr,
    A_C: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    BT: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_r = pid_r * BT + tl.arange(0, BT)
    offs_c = pid_c * BT + tl.arange(0, BT)
    mask = (offs_r[:, None] < R) & (offs_c[None, :] < C)
    tile = tl.load(
        a_ptr + offs_r[:, None] * A_R + offs_c[None, :] * A_C, mask=mask, other=0.0
    )
    tile = tl.trans(tile)
    mask_t = (offs_c[:, None] < C) & (offs_r[None, :] < R)
    tl.store(
        out_ptr + offs_c[:, None] * R + offs_r[None, :],
        tile.to(OUT_DTYPE),
        mask=mask_t,
    )


@triton.jit
def _einsum_matmul(
    a_ptr,
    b_ptr,
    c_ptr,
    NUM_K: tl.constexpr,
    A_B: tl.constexpr,
    A_M: tl.constexpr,
    A_K: tl.constexpr,
    B_B: tl.constexpr,
    B_K: tl.constexpr,
    B_N: tl.constexpr,
    C_B: tl.constexpr,
    C_M: tl.constexpr,
    C_N: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    PREC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    a_ptrs = a_ptr + pid_b * A_B + offs_m[:, None] * A_M + offs_k[None, :] * A_K
    b_ptrs = b_ptr + pid_b * B_B + offs_k[:, None] * B_K + offs_n[None, :] * B_N
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for kk in range(0, NUM_K):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            mask_k = kk * BK + offs_k < K
            a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b, input_precision=PREC, out_dtype=tl.float32)
        a_ptrs += BK * A_K
        b_ptrs += BK * B_K
    c_ptrs = c_ptr + pid_b * C_B + offs_m[:, None] * C_M + offs_n[None, :] * C_N
    tl.store(c_ptrs, acc.to(OUT_DTYPE), mask=mask_m[:, None] & mask_n[None, :])


# --------------------------------------------------------------------------- #
# host helpers
# --------------------------------------------------------------------------- #
_ELLIPSIS = "."


def _tokenize(term):
    toks = []
    i = 0
    n = len(term)
    while i < n:
        c = term[i]
        if c == ".":
            if term[i : i + 3] != "...":
                raise ValueError("einsum: malformed ellipsis in %r" % (term,))
            toks.append(_ELLIPSIS)
            i += 3
        elif c.isalpha():
            toks.append(c)
            i += 1
        else:
            raise ValueError("einsum: unsupported character %r in %r" % (c, term))
    return toks


def _pow2_ceil(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def _cdiv(a, b):
    return -(-a // b)


def _out_dtype(ops):
    dt = ops[0].dtype
    for o in ops[1:]:
        if o.dtype != dt:
            return torch.result_type(*ops)
    return dt


def _resolve(equation, ops):
    """Parse equation + operand metadata into a fully resolved plan dict."""
    eq = equation.replace(" ", "")
    if "->" in eq:
        lhs, rhs = eq.split("->", 1)
        explicit = True
    else:
        lhs, rhs, explicit = eq, None, False

    terms = lhs.split(",")
    if len(terms) != len(ops):
        raise ValueError(
            "einsum: equation %r exposes %d terms for %d operands"
            % (equation, len(terms), len(ops))
        )
    tok_lists = [_tokenize(t) for t in terms]

    # number of anonymous batch labels contributed by "..."
    n_batch = 0
    for toks, op in zip(tok_lists, ops):
        if _ELLIPSIS in toks:
            extra = op.dim() - (len(toks) - 1)
            if extra < 0:
                raise ValueError("einsum: ellipsis rank mismatch for %r" % (equation,))
            n_batch = max(n_batch, extra)
        elif len(toks) != op.dim():
            raise ValueError(
                "einsum: term %r has %d subscripts for a %d-d operand"
                % ("".join(toks), len(toks), op.dim())
            )

    ids = {}
    counter = [0]

    def label(key):
        val = ids.get(key)
        if val is None:
            val = counter[0]
            ids[key] = val
            counter[0] += 1
        return val

    batch_ids = [label(("...", k)) for k in range(n_batch)]

    op_labels = []
    for toks, op in zip(tok_lists, ops):
        if _ELLIPSIS in toks:
            own = op.dim() - (len(toks) - 1)
            seq = []
            for tk in toks:
                if tk == _ELLIPSIS:
                    seq.extend(batch_ids[n_batch - own :])
                else:
                    seq.append(label(tk))
        else:
            seq = [label(tk) for tk in toks]
        op_labels.append(seq)

    if explicit:
        out_labels = []
        for tk in _tokenize(rhs):
            if tk == _ELLIPSIS:
                out_labels.extend(batch_ids)
            else:
                out_labels.append(label(tk))
    else:
        counts = {}
        for toks in tok_lists:
            for tk in toks:
                if tk != _ELLIPSIS:
                    counts[tk] = counts.get(tk, 0) + 1
        out_labels = list(batch_ids)
        for tk in sorted(counts):
            if counts[tk] == 1:
                out_labels.append(ids[tk])

    # global size per label
    size = {}
    for labels, op in zip(op_labels, ops):
        for ax, lab in enumerate(labels):
            dim = op.shape[ax]
            cur = size.get(lab)
            if cur is None or (cur == 1 and dim != 1):
                size[lab] = dim
            elif dim != 1 and dim != cur:
                raise ValueError(
                    "einsum: mismatched dimension %d vs %d for a label in %r"
                    % (cur, dim, equation)
                )

    out_pos = {lab: j for j, lab in enumerate(out_labels)}
    red_labels = [lab for lab in size if lab not in out_pos and size[lab] > 1]

    # order the reduction labels from largest to smallest operand stride so the
    # innermost (unit-stride) label is contiguous in memory
    def _red_key(lab):
        best = 0
        for labels, op in zip(op_labels, ops):
            st = op.stride()
            for ax, l2 in enumerate(labels):
                if l2 == lab and abs(st[ax]) > abs(best):
                    best = st[ax]
        return -best

    red_labels.sort(key=_red_key)

    ost, osz = [], []
    acc = 1
    for lab in reversed(out_labels):
        ost.append(acc)
        osz.append(size[lab])
        acc *= size[lab]
    ost.reverse()
    osz.reverse()

    rst, rsz = [], []
    acc = 1
    for lab in reversed(red_labels):
        rst.append(acc)
        rsz.append(size[lab])
        acc *= size[lab]
    rst.reverse()
    rsz.reverse()

    ols_all, olsz_all, rls_all, rlsz_all = [], [], [], []
    for labels, op in zip(op_labels, ops):
        st = op.stride()
        sh = op.shape
        ols = [0] * len(out_labels)
        olsz = [1] * len(out_labels)
        for ax, lab in enumerate(labels):
            j = out_pos.get(lab)
            if j is not None:
                ols[j] += st[ax]
                if sh[ax] > olsz[j]:
                    olsz[j] = sh[ax]
        rls = [0] * len(red_labels)
        rlsz = [1] * len(red_labels)
        for ax, lab in enumerate(labels):
            if lab in out_pos:
                continue
            q = red_labels.index(lab) if lab in red_labels else -1
            if q >= 0:
                rls[q] += st[ax]
                if sh[ax] > rlsz[q]:
                    rlsz[q] = sh[ax]
        ols_all.append(tuple(ols))
        olsz_all.append(tuple(olsz))
        rls_all.append(tuple(rls))
        rlsz_all.append(tuple(rlsz))

    out_shape = tuple(osz)
    numel_out = 1
    for d in out_shape:
        numel_out *= d
    numel_red = 1
    for d in rsz:
        numel_red *= d

    max_off = 0
    for labels, op in zip(op_labels, ops):
        st = op.stride()
        sh = op.shape
        tot = 0
        for ax in range(len(labels)):
            tot += abs(st[ax]) * (sh[ax] - 1)
        max_off = max(max_off, tot)

    return {
        "op_labels": tuple(tuple(labels) for labels in op_labels),
        "out_labels": tuple(out_labels),
        "size": size,
        "out_shape": out_shape,
        "out_dtype": _out_dtype(ops),
        "numel_out": numel_out,
        "numel_red": numel_red,
        "n_out": len(out_labels),
        "n_red": len(red_labels),
        "ost": tuple(ost),
        "osz": tuple(osz),
        "rst": tuple(rst),
        "rsz": tuple(rsz),
        "ols": tuple(ols_all),
        "olsz": tuple(olsz_all),
        "rls": tuple(rls_all),
        "rlsz": tuple(rlsz_all),
        "idx64": max_off >= (1 << 31),
    }


_TL_DTYPE = {
    torch.float32: tl.float32,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float64: tl.float64,
}


def _triton_dtype(dt):
    got = _TL_DTYPE.get(dt)
    if got is None:
        raise TypeError("einsum: unsupported operand dtype %r" % (dt,))
    return got


def _flat_group(pairs):
    """Collapse (stride, size) dims of one label group into (flat_stride, total).

    Returns None when the dims are not expressible as a single flat stride.
    """
    live = [(s, n) for s, n in pairs if n != 1]
    total = 1
    for _s, n in live:
        total *= n
    if not live:
        return (0, 1)
    if len(live) == 1:
        s, n = live[0]
        return None if s < 0 else (s, n)
    live.sort(key=lambda p: -p[0])
    for j in range(len(live) - 1):
        s0, _n0 = live[j]
        s1, n1 = live[j + 1]
        if s0 != s1 * n1:
            return None
    if live[-1][0] < 0:
        return None
    return (live[-1][0], total)


def _mm_setup(info, ops):
    """Recognize a two-operand contraction that lowers to a tiled matmul."""
    if len(ops) != 2:
        return None
    a_lab, b_lab = info["op_labels"]
    out_labels = info["out_labels"]
    size = info["size"]
    if len(set(a_lab)) != len(a_lab) or len(set(b_lab)) != len(b_lab):
        return None
    a_set, b_set = set(a_lab), set(b_lab)
    out_set = set(out_labels)
    for lab in out_set:
        if lab not in a_set and lab not in b_set:
            return None
    for lab in a_set | b_set:
        if lab in out_set:
            continue
        if lab not in a_set or lab not in b_set:
            return None
    batch_labs = [lab for lab in out_labels if lab in a_set and lab in b_set]
    m_labs = [lab for lab in out_labels if lab in a_set and lab not in b_set]
    n_labs = [lab for lab in out_labels if lab in b_set and lab not in a_set]
    k_labs = [lab for lab in (a_lab + b_lab) if lab not in out_set]
    k_labs = list(dict.fromkeys(k_labs))

    out_strides = {}
    acc = 1
    for lab in reversed(out_labels):
        out_strides[lab] = acc
        acc *= size[lab]

    def group(operand_idx, labs):
        op = ops[operand_idx]
        labels = info["op_labels"][operand_idx]
        pairs = [
            (op.stride()[ax], op.shape[ax])
            for ax, lab in enumerate(labels)
            if lab in labs
        ]
        return _flat_group(pairs)

    a_m = group(0, set(m_labs))
    a_k = group(0, set(k_labs))
    a_b = group(0, set(batch_labs))
    b_k = group(1, set(k_labs))
    b_n = group(1, set(n_labs))
    b_b = group(1, set(batch_labs))
    c_m = _flat_group([(out_strides[lab], size[lab]) for lab in m_labs])
    c_n = _flat_group([(out_strides[lab], size[lab]) for lab in n_labs])
    c_b = _flat_group([(out_strides[lab], size[lab]) for lab in batch_labs])
    for part in (a_m, a_k, a_b, b_k, b_n, b_b, c_m, c_n, c_b):
        if part is None:
            return None

    M = a_m[1]
    K = a_k[1]
    N = b_n[1]
    NB = c_b[1]
    if K != b_k[1] or NB != a_b[1] or NB != b_b[1]:
        return None
    if M < 16 or N < 16 or K < 16 or M * N < 256:
        return None
    return {
        "M": M,
        "N": N,
        "K": K,
        "NB": NB,
        "a_b": a_b[0],
        "a_m": a_m[0],
        "a_k": a_k[0],
        "b_b": b_b[0],
        "b_k": b_k[0],
        "b_n": b_n[0],
        "c_b": c_b[0],
        "c_m": c_m[0],
        "c_n": c_n[0],
    }


def _mm_config(mm, elem_size):
    M, N, K, NB = mm["M"], mm["N"], mm["K"], mm["NB"]
    if M >= 128 and N >= 128:
        bm = bn = 128
    elif M >= 64 and N >= 64:
        bm = bn = 64
    else:
        bm = max(16, _pow2_ceil(min(M, 64)))
        bn = max(16, _pow2_ceil(min(N, 64)))
    while bm > 16 and bn > 16 and _cdiv(M, bm) * _cdiv(N, bn) * NB < 16:
        bm //= 2
        bn //= 2
    bk = 64 if elem_size <= 2 else 32
    while bk > 16 and K % bk:
        bk //= 2
    bk = max(16, min(bk, _pow2_ceil(K)))
    # Sixteen warps per block at the unchanged 64 KiB footprint doubles resident
    # warps per CU: the round-6 profile measured 1 active warp per scheduler,
    # 86% no-eligible-warp and a tensor pipe idle 22.5% of cycles, while registers
    # (block limit 4-6) left headroom for the extra warps.
    warps = 16 if bm * bn >= 128 * 128 else 4
    # Two pipeline stages halve the dynamic shared-memory footprint to 64 KiB,
    # which lets a second block reside per CU (the round-4 profile measured
    # Block Limit Shared Mem Per CU = 1, 6.25% occupancy and 89% no-eligible-warp).
    stages = 2
    return bm, bn, bk, warps, stages


def _transpose2d_setup(info, ops):
    """Recognize a single-operand 2-D full transpose ('ij->ji')."""
    if len(ops) != 1:
        return None
    op = ops[0]
    if op.dim() != 2:
        return None
    labels = info["op_labels"][0]
    out_labels = info["out_labels"]
    if len(out_labels) != 2 or len(labels) != 2:
        return None
    if labels[0] == labels[1]:
        return None
    if tuple(out_labels) != (labels[1], labels[0]):
        return None
    r, c = op.shape
    if r == 0 or c == 0:
        return None
    return {"R": r, "C": c, "a_r": op.stride()[0], "a_c": op.stride()[1]}


def _build(equation, ops):
    info = _resolve(equation, ops)
    out_shape = info["out_shape"]
    out_dtype = info["out_dtype"]
    out_tl = _triton_dtype(out_dtype)
    elem_size = out_dtype.itemsize

    t2 = _transpose2d_setup(info, ops)
    if t2 is not None:
        R, C = t2["R"], t2["C"]
        bt = 64 if min(R, C) >= 64 else 32
        warps = 8 if bt >= 64 else 4
        t_grid = (_cdiv(R, bt), _cdiv(C, bt))

        def launch_t2(ops_):
            out = torch.empty(out_shape, dtype=out_dtype, device=ops_[0].device)
            _einsum_transpose2d[t_grid](
                ops_[0],
                out,
                A_R=t2["a_r"],
                A_C=t2["a_c"],
                R=R,
                C=C,
                BT=bt,
                OUT_DTYPE=out_tl,
                num_warps=warps,
            )
            return out

        return launch_t2

    mm = _mm_setup(info, ops)
    if mm is not None:
        bm, bn, bk, warps, stages = _mm_config(mm, elem_size)
        num_k = _cdiv(mm["K"], bk)
        grid = (_cdiv(mm["N"], bn), _cdiv(mm["M"], bm), mm["NB"])
        prec = "ieee"

        def launch_mm(ops_):
            out = torch.empty(out_shape, dtype=out_dtype, device=ops_[0].device)
            _einsum_matmul[grid](
                ops_[0],
                ops_[1],
                out,
                NUM_K=num_k,
                A_B=mm["a_b"],
                A_M=mm["a_m"],
                A_K=mm["a_k"],
                B_B=mm["b_b"],
                B_K=mm["b_k"],
                B_N=mm["b_n"],
                C_B=mm["c_b"],
                C_M=mm["c_m"],
                C_N=mm["c_n"],
                M=mm["M"],
                N=mm["N"],
                K=mm["K"],
                BM=bm,
                BN=bn,
                BK=bk,
                EVEN_K=(mm["K"] % bk == 0),
                OUT_DTYPE=out_tl,
                PREC=prec,
                num_warps=warps,
                num_stages=stages,
            )
            return out

        return launch_mm

    numel_out = info["numel_out"]
    numel_red = info["numel_red"]

    block_o = min(1024, max(1, _pow2_ceil(_cdiv(numel_out, 64))))
    # The reduce path is memory-parallelism limited rather than bandwidth limited:
    # in the round-7 run this kernel moved 4 MB in ~40 us (~100 GB/s) while the
    # tiled transpose sustained 511-547 GB/s on the same device.  A ~4096-element
    # reduction tile gives each thread several elements in flight instead of one.
    block_r = min(
        max(1, _pow2_ceil(numel_red)),
        max(1, 4096 // block_o),
    )
    n_o = _cdiv(numel_out, block_o)

    nsplit = 1
    if numel_red > 8192 and n_o < 32:
        nsplit = min(64, max(2, _pow2_ceil(_cdiv(numel_red, 4096))))
    n_iter = _cdiv(_cdiv(numel_red, nsplit), block_r)

    tile = block_o * block_r
    if tile >= 4096:
        warps = 8
    elif tile >= 1024:
        warps = 4
    elif tile >= 256:
        warps = 2
    else:
        warps = 1

    idx = tl.int64 if info["idx64"] else tl.int32
    out_dtype = out_tl
    out_shape = info["out_shape"]
    n_ops = len(ops)
    if n_ops > _MAX_OPERANDS:
        raise ValueError("einsum: at most %d operands are supported" % _MAX_OPERANDS)

    nsplit_block = min(1024, max(16, _pow2_ceil(numel_out)))
    base = dict(
        NUMEL_OUT=numel_out,
        NUMEL_RED=numel_red,
        NOUT=info["n_out"],
        NRED=info["n_red"],
        NUM_OPS=n_ops,
        OST=info["ost"],
        OSZ=info["osz"],
        RST=info["rst"],
        RSZ=info["rsz"],
        OLS=info["ols"],
        OLSZ=info["olsz"],
        RLS=info["rls"],
        RLSZ=info["rlsz"],
        BLOCK_O=block_o,
        BLOCK_R=block_r,
        IDX=idx,
        OUT_DTYPE=out_dtype,
    )
    split = nsplit > 1
    if split:
        base["SPLIT"] = True
        grid = (n_o, nsplit)
    else:
        base["SPLIT"] = False
        grid = (n_o, 1)

    def launch(ops_):
        out = torch.empty(out_shape, dtype=info["out_dtype"], device=ops_[0].device)
        args = [ops_[i] if i < n_ops else ops_[0] for i in range(_MAX_OPERANDS)]
        if split:
            ws = torch.empty(
                (nsplit, numel_out), dtype=torch.float32, device=ops_[0].device
            )
            _einsum_generic[grid](
                args[0], args[1], args[2], args[3], ws, n_iter, **base, num_warps=warps
            )
            _einsum_reduce_splits[(_cdiv(numel_out, nsplit_block),)](
                ws,
                out,
                NUMEL_OUT=numel_out,
                NSPLIT=nsplit,
                BLOCK_O=nsplit_block,
                OUT_DTYPE=out_dtype,
                num_warps=1,
            )
        else:
            _einsum_generic[grid](
                args[0], args[1], args[2], args[3], out, n_iter, **base, num_warps=warps
            )
        return out

    return launch


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def einsum(equation, *operands):
    logger.debug("GEMS_ILUVATAR EINSUM")
    ops = operands
    if len(ops) == 1 and isinstance(ops[0], (list, tuple)):
        ops = tuple(ops[0])
    if not isinstance(equation, str):
        raise TypeError("einsum: equation must be a str, got %r" % (type(equation),))
    if not ops:
        raise ValueError("einsum: at least one operand is required")

    sig = []
    for t in ops:
        sig.append((t.shape, t.stride(), t.dtype))
    key = (equation, ops[0].device, tuple(sig))

    plan = _PLAN_CACHE.get(key)
    if plan is None:
        plan = _build(equation, ops)
        if len(_PLAN_CACHE) >= _CACHE_LIMIT:
            _PLAN_CACHE.clear()
        _PLAN_CACHE[key] = plan
    return plan(ops)
