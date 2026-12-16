"""Triton implementation of aten::linalg_multi_dot.out.

Computes a matrix-chain product into a caller-owned ``out`` tensor, mirroring
``torch.linalg.multi_dot(tensors, out=out)``:

* ``out`` must have the same dtype as the inputs (the reference rejects anything
  else),
* the chain order follows the classic matrix-chain DP over effective dims,
* 1-D first/last operands are row/column matrices, so results of rank 0/1/2 occur,
* the returned object is the caller's ``out`` after an in-place resize when the
  current shape does not match the required result shape,
* non-contiguous ``out`` storage is honoured by the stores.

One Triton GEMM launch per multiplication; the last multiplication stores
directly into ``out`` so no separate copy kernel is needed.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Candidates validated as legal and numerically correct on the target backend.
# The first seven are the round-3 set that produced the best measured result;
# the rest add shorter pipelines (these K-loops are only 1-8 iterations) and
# wider output tiles, since small-GEMM time here is very tile sensitive.
_AUTOTUNE_CFGS = [
    triton.Config({"BM": 16, "BN": 16, "BK": 32}, num_warps=2),
    triton.Config({"BM": 32, "BN": 32, "BK": 64}, num_warps=2),
    triton.Config({"BM": 32, "BN": 64, "BK": 64}, num_warps=4),
    triton.Config({"BM": 64, "BN": 32, "BK": 64}, num_warps=4),
    triton.Config({"BM": 64, "BN": 64, "BK": 64}, num_warps=4),
    triton.Config({"BM": 64, "BN": 64, "BK": 64}, num_warps=8),
    triton.Config({"BM": 128, "BN": 64, "BK": 64}, num_warps=8),
    triton.Config({"BM": 32, "BN": 32, "BK": 64}, num_warps=2, num_stages=1),
    triton.Config({"BM": 64, "BN": 64, "BK": 64}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BN": 32, "BK": 64}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BN": 128, "BK": 64}, num_warps=8, num_stages=2),
    triton.Config({"BM": 128, "BN": 128, "BK": 64}, num_warps=8, num_stages=2),
    triton.Config({"BM": 128, "BN": 64, "BK": 64}, num_warps=8, num_stages=2),
]

# ---------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------


@triton.autotune(configs=_AUTOTUNE_CFGS, key=["M", "N", "K"])
@triton.jit
def _mm_contig(
    a_ptr,
    b_ptr,
    c_ptr,
    a_off,
    b_off,
    c_off,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PREC: tl.constexpr,
    CHAIN: tl.constexpr,
):
    """Contiguous row-major A(M,K) @ B(K,N) -> C(M,N) with element offsets."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N
    a_ptrs = a_ptr + a_off + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_ptr + b_off + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_mask = (k0 + offs_k) < K
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        if PREC == 0:
            acc = tl.dot(a, b, acc, input_precision="tf32x3")
        else:
            acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N
    if CHAIN == 1:
        val = acc.to(tl.float16).to(tl.float32)
    elif CHAIN == 2:
        val = acc.to(tl.bfloat16).to(tl.float32)
    else:
        val = acc
    c_ptrs = c_ptr + c_off + offs_m[:, None] * N + offs_n[None, :]
    tl.store(
        c_ptrs, val.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :]
    )


@triton.jit
def _mm_strided(
    a_ptr,
    b_ptr,
    c_ptr,
    a_off,
    b_off,
    c_off,
    M,
    N,
    K,
    sam,
    sak,
    sbk,
    sbn,
    scm,
    scn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PREC: tl.constexpr,
    CHAIN: tl.constexpr,
):
    """Fully strided A(M,K) @ B(K,N) -> C(M,N) with element offsets."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N
    a_ptrs = a_ptr + a_off + offs_m[:, None] * sam + offs_k[None, :] * sak
    b_ptrs = b_ptr + b_off + offs_k[:, None] * sbk + offs_n[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_mask = (k0 + offs_k) < K
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        if PREC == 0:
            acc = tl.dot(a, b, acc, input_precision="tf32x3")
        else:
            acc = tl.dot(a, b, acc)
        a_ptrs += BK * sak
        b_ptrs += BK * sbk
    if CHAIN == 1:
        val = acc.to(tl.float16).to(tl.float32)
    elif CHAIN == 2:
        val = acc.to(tl.bfloat16).to(tl.float32)
    else:
        val = acc
    c_ptrs = c_ptr + c_off + offs_m[:, None] * scm + offs_n[None, :] * scn
    tl.store(
        c_ptrs, val.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :]
    )


@triton.jit
def _mm_f64(
    a_ptr,
    b_ptr,
    c_ptr,
    a_off,
    b_off,
    c_off,
    M,
    N,
    K,
    sam,
    sak,
    sbk,
    sbn,
    scm,
    scn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """fp64 multiply-accumulate path (tl.dot does not accept fp64)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N
    a_ptrs = a_ptr + a_off + offs_m[:, None] * sam + offs_k[None, :] * sak
    b_ptrs = b_ptr + b_off + offs_k[:, None] * sbk + offs_n[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=tl.float64)
    for k0 in range(0, K, BK):
        k_mask = (k0 + offs_k) < K
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.sum(a[:, None, :] * tl.trans(b)[None, :, :], axis=2)
        a_ptrs += BK * sak
        b_ptrs += BK * sbk
    c_ptrs = c_ptr + c_off + offs_m[:, None] * scm + offs_n[None, :] * scn
    tl.store(
        c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :]
    )


# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------

_CHAIN_CODE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}

_OUT_DTYPE_NAME = {
    torch.float32: "float",
    torch.int64: "long int",
    torch.int32: "int",
    torch.int16: "short int",
    torch.int8: "char",
    torch.uint8: "unsigned char",
    torch.float16: "c10::Half",
    torch.bfloat16: "c10::BFloat16",
    torch.float64: "double",
    torch.bool: "bool",
}

# plan cache keyed by the tuple of effective chain dims (metadata only)
_PLANS = {}
# (dtype, plan dims, step index) -> cached CompiledKernel runner tuple or None
_FAST = {}
_MISS = object()
# [miss counter, permanently-disabled flag]
_STATE = [0, False]


def _cdiv(a, b):
    return (a + b - 1) // b


def _strides(tensors):
    out = []
    for t in tensors:
        if t.dim() == 2:
            out.append((t.stride(0), t.stride(1)))
        else:
            s = t.stride(0)
            out.append((s, s))
    return out


def _fast(pkey, idx, dt, lo, ro, do, M, N, K, prec, ccode):
    """Launch through a cached CompiledKernel for the config autotune already
    selected for this step.

    This is purely a dispatch shortcut: same kernel source, same constexprs,
    same arguments, so the produced numbers are bit-identical.  Anything
    unexpected (tuner not decided yet, unsupported API, misaligned pointers)
    leaves the caller on the ordinary launch path.
    """
    if _STATE[1]:
        return None
    k = (dt, pkey, idx)
    r = _FAST.get(k, _MISS)
    if r is _MISS:
        try:
            sd = str(dt)
            cfg = _mm_contig.cache.get((M, N, K, sd, sd, sd))
        except Exception:
            # tuner internals unusable on this build: never try again
            _STATE[1] = True
            return None
        if cfg is None:
            # autotune has not selected a config for this key yet: retry later
            _STATE[0] += 1
            if _STATE[0] > 500:
                _STATE[1] = True
            return None
        try:
            bm = cfg.kwargs["BM"]
            bn = cfg.kwargs["BN"]
            bk = cfg.kwargs["BK"]
            ce = {
                "BM": bm,
                "BN": bn,
                "BK": bk,
                "PREC": prec,
                "CHAIN": ccode,
                "num_warps": cfg.num_warps,
            }
            if cfg.num_stages is not None:
                ce["num_stages"] = cfg.num_stages
            ck = _mm_contig.fn.warmup(
                dt, dt, dt, lo, ro, do, M, N, K, grid=(1, 1, 1), **ce
            )
            r = (ck[(_cdiv(M, bm), _cdiv(N, bn), 1)], bm, bn, bk)
        except Exception:
            r = None
        _FAST[k] = r
    return r


def _blocks(M, N, K):
    BM = 16 if M <= 16 else (32 if M <= 32 else 64)
    BN = 16 if N <= 16 else (32 if N <= 32 else 64)
    BK = 16 if K <= 16 else (32 if K <= 32 else 64)
    return BM, BN, BK


def _make_plan(p):
    """Matrix-chain DP over dims p, returned as a flat post-order program."""
    n = len(p) - 1
    m = [[0] * n for _ in range(n)]
    s = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            best = None
            for k in range(i, j):
                q = m[i][k] + m[k + 1][j] + p[i] * p[k + 1] * p[j + 1]
                if best is None or q < best:
                    best = q
                    s[i][j] = k
            m[i][j] = best

    steps = []
    total = [0]

    def build(i, j):
        if i == j:
            return i, 0
        k = s[i][j]
        ls, lo = build(i, k)
        rs, ro = build(k + 1, j)
        M = p[i]
        N = p[j + 1]
        K = p[k + 1]
        off = total[0]
        total[0] += M * N
        BM, BN, BK = _blocks(M, N, K)
        # grid for the autotuned contiguous kernel is resolved from the config
        grid_auto = lambda meta, _M=M, _N=N: (
            (_M + meta["BM"] - 1) // meta["BM"],
            (_N + meta["BN"] - 1) // meta["BN"],
        )
        steps.append(
            (
                ls,
                lo,
                rs,
                ro,
                off,
                M,
                N,
                K,
                BM,
                BN,
                BK,
                _cdiv(M, BM),
                _cdiv(N, BN),
                grid_auto,
            )
        )
        return n + len(steps) - 1, off

    build(0, n - 1)
    return steps, total[0], len(steps) - 1


def linalg_multi_dot_out(tensors, *, out):
    logger.debug("GEMS_MTHREADS LINALG_MULTI_DOT_OUT")
    n = len(tensors)
    if n < 2:
        raise RuntimeError("multi_dot(): expected at least 2 tensors but got " + str(n))

    a0 = tensors[0]
    dt = a0.dtype
    odt = out.dtype
    if odt is not dt:
        raise RuntimeError(
            "multi_dot(): expected out tensor to have dtype "
            + _OUT_DTYPE_NAME.get(dt, str(dt))
            + " but got "
            + _OUT_DTYPE_NAME.get(odt, str(odt))
        )

    al = tensors[n - 1]
    s0 = a0.shape
    sl = al.shape
    if len(s0) not in (1, 2) or len(sl) not in (1, 2):
        raise RuntimeError("multi_dot(): tensors must be 1-D or 2-D")
    left_vec = len(s0) == 1
    right_vec = len(sl) == 1

    for i in range(n - 1):
        if tensors[i].shape[-1] != tensors[i + 1].shape[0]:
            raise RuntimeError(
                "multi_dot(): tensors %d and %d with shapes %s and %s cannot be multiplied"
                % (i, i + 1, list(tensors[i].shape), list(tensors[i + 1].shape))
            )

    p = [1 if left_vec else s0[0], s0[-1]]
    prev = s0[-1]
    for i in range(1, n):
        ts = tensors[i].shape
        if ts[0] != prev:
            raise RuntimeError(
                "multi_dot(): tensors %d and %d with shapes %s and %s cannot be multiplied"
                % (i - 1, i, list(tensors[i - 1].shape), list(ts))
            )
        if i < n - 1:
            prev = ts[1]
            p.append(prev)
        else:
            p.append(1 if right_vec else ts[1])
    key = tuple(p)

    plan = _PLANS.get(key)
    if plan is None:
        plan = _make_plan(key)
        _PLANS[key] = plan
    steps, bufsize, n_inter = plan

    if left_vec:
        rshape = () if right_vec else (key[n],)
    elif right_vec:
        rshape = (key[0],)
    else:
        rshape = (key[0], key[n])
    if out.shape != rshape:
        out.resize_(rshape)

    ccode = _CHAIN_CODE.get(dt)
    if ccode is None:
        if dt is torch.float64:
            ccode = 3
        else:
            raise RuntimeError("multi_dot(): unsupported input dtype " + str(dt))

    buf = torch.empty(bufsize, dtype=dt, device=a0.device) if n_inter else None
    if n_inter:
        slots = list(tensors) + [buf] * n_inter
    else:
        slots = tensors

    cont = [t.is_contiguous() for t in tensors]
    in_str = None

    prec = 0 if ccode == 0 else 1

    root = steps[n_inter]
    for idx in range(n_inter):
        st = steps[idx]
        l, lo, r, ro, do, M, N, K, BM, BN, BK, gm, gn, grid_auto = st
        nw = 4 if (BM >= 64 or BN >= 64) else 2
        a = slots[l]
        b = slots[r]
        if (l >= n or cont[l]) and (r >= n or cont[r]):
            if (a.data_ptr() | b.data_ptr() | buf.data_ptr()) & 15 == 0:
                fr = _fast(key, idx, dt, lo, ro, do, M, N, K, prec, ccode)
                if fr is not None:
                    fr[0](
                        a, b, buf, lo, ro, do, M, N, K, fr[1], fr[2], fr[3], prec, ccode
                    )
                    continue
            _mm_contig[grid_auto](
                a, b, buf, lo, ro, do, M, N, K, PREC=prec, CHAIN=ccode
            )
        else:
            if in_str is None:
                in_str = _strides(tensors)
            sam, sak = (K, 1) if l >= n else in_str[l]
            sbk, sbn = (N, 1) if r >= n else in_str[r]
            _mm_strided[(gm, gn)](
                a,
                b,
                buf,
                lo,
                ro,
                do,
                M,
                N,
                K,
                sam,
                sak,
                sbk,
                sbn,
                N,
                1,
                BM,
                BN,
                BK,
                prec,
                ccode,
                num_warps=nw,
            )

    l, lo, r, ro, _do, M, N, K, BM, BN, BK, gm, gn, grid_auto = root
    nw = 4 if (BM >= 64 or BN >= 64) else 2
    a = slots[l]
    b = slots[r]
    if ccode == 3:
        if in_str is None:
            in_str = _strides(tensors)
        sam, sak = (K, 1) if l >= n else in_str[l]
        sbk, sbn = (N, 1) if r >= n else in_str[r]
        if out.dim() == 2:
            scm, scn = out.stride(0), out.stride(1)
        elif out.dim() == 1:
            s = out.stride(0)
            scm, scn = s, s
        else:
            scm, scn = 0, 0
        _mm_f64[(gm, gn)](
            a,
            b,
            out,
            lo,
            ro,
            0,
            M,
            N,
            K,
            sam,
            sak,
            sbk,
            sbn,
            scm,
            scn,
            BM,
            BN,
            8,
            num_warps=nw,
        )
    elif out.is_contiguous() and (l >= n or cont[l]) and (r >= n or cont[r]):
        if (a.data_ptr() | b.data_ptr() | out.data_ptr()) & 15 == 0:
            fr = _fast(key, n_inter, dt, lo, ro, 0, M, N, K, prec, ccode)
            if fr is not None:
                fr[0](a, b, out, lo, ro, 0, M, N, K, fr[1], fr[2], fr[3], prec, ccode)
                return out
        _mm_contig[grid_auto](a, b, out, lo, ro, 0, M, N, K, PREC=prec, CHAIN=ccode)
    else:
        if in_str is None:
            in_str = _strides(tensors)
        if out.dim() == 2:
            scm, scn = out.stride(0), out.stride(1)
        elif out.dim() == 1:
            s = out.stride(0)
            scm, scn = s, s
        else:
            scm, scn = 0, 0
        sam, sak = (K, 1) if l >= n else in_str[l]
        sbk, sbn = (N, 1) if r >= n else in_str[r]
        _mm_strided[(gm, gn)](
            a,
            b,
            out,
            lo,
            ro,
            0,
            M,
            N,
            K,
            sam,
            sak,
            sbk,
            sbn,
            scm,
            scn,
            BM,
            BN,
            BK,
            prec,
            ccode,
            num_warps=nw,
        )
    return out
