"""Triton implementation of aten::hash_tensor (XOR reduction of widened 64-bit
bit patterns).

Widening rules (verified against aten on the target):
  * signed int8/16/32/64 -> signed extension to int64, then reinterpreted
  * float16/bfloat16/float32 -> converted to float64, then reinterpreted
  * float64 -> bit reinterpretation
  * uint8/bool -> zero extension
  * output is a uint64 tensor with the kept (non-reduced) axes

Host dispatch is memoized per (shape, strides, dim, keepdim, dtype) metadata
signature: small shapes are launch/host bound, so the repeated call path only
does one dict lookup, one output allocation and one kernel launch.
"""

import functools
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_DT_F32 = 0
_DT_F16 = 1
_DT_BF16 = 2
_DT_F64 = 3
_DT_I64 = 4
_DT_I32 = 5
_DT_I16 = 6
_DT_I8 = 7
_DT_U8 = 8
_DT_BOOL = 9

_CODE = {
    torch.float32: _DT_F32,
    torch.float16: _DT_F16,
    torch.bfloat16: _DT_BF16,
    torch.float64: _DT_F64,
    torch.int64: _DT_I64,
    torch.int32: _DT_I32,
    torch.int16: _DT_I16,
    torch.int8: _DT_I8,
    torch.uint8: _DT_U8,
    torch.bool: _DT_BOOL,
}

_ALL = "all"  # dim sentinel: reduce every axis
_empty = torch.empty
_U64 = torch.uint64


@triton.jit
def _xor_combine(a, b):
    return a ^ b


@triton.jit
def _to_u64(val, DT: tl.constexpr):
    if DT == 0 or DT == 1 or DT == 2:  # fp32/fp16/bf16 -> float64 bit pattern
        u = val.to(tl.float64).to(tl.uint64, bitcast=True)
    elif DT == 3:  # float64
        u = val.to(tl.uint64, bitcast=True)
    elif DT == 4:  # int64
        u = val.to(tl.uint64, bitcast=True)
    elif DT == 5 or DT == 6 or DT == 7:  # int32/int16/int8 -> sign extend
        u = val.to(tl.int64).to(tl.uint64, bitcast=True)
    else:  # uint8 / bool -> zero extend
        u = val.to(tl.uint64)
    return u


@triton.jit
def _trail_body(
    x_ptr,
    out_ptr,
    M,
    K,
    chunk,
    out_stride,
    DT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Contiguous logical (M, K) matrix, xor-reduce along the unit-stride axis K.

    A program owns BLOCK_M output rows and one contiguous slice of the reduction
    axis, accumulated in registers and reduced exactly once.

    For 2-byte float inputs the widened float64 pattern always has a zero low
    word (fp16 places its 10-bit mantissa at bits 42..51 and bf16 its 7-bit
    mantissa at bits 45..51, with the same alignment for subnormals, infinities
    and NaN payloads), and XOR is bitwise, so accumulating only the high word in
    uint32 and shifting once at the store is bit-identical while halving both the
    accumulator registers and the 64-bit XOR work. Masked lanes contribute the
    XOR identity because other=0 converts to a zero pattern.
    """
    pid = tl.program_id(0)
    pid_s = tl.program_id(1)

    m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mm = m < M
    base = m.to(tl.int64) * K

    ks = pid_s * chunk
    ke = tl.minimum(ks + chunk, K)

    if DT == 1 or DT == 2:
        acc32 = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.uint32)
        for k0 in range(ks, ke, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            mask = mm[:, None] & (k < ke)[None, :]
            v = tl.load(x_ptr + base[:, None] + k[None, :], mask=mask, other=0)
            u = v.to(tl.float64).to(tl.uint64, bitcast=True)
            acc32 ^= (u >> 32).to(tl.uint32)
        res32 = tl.reduce(acc32, 1, _xor_combine)
        tl.store(
            out_ptr + m * out_stride + pid_s,
            res32.to(tl.uint64) << 32,
            mask=mm,
        )
    else:
        acc = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.uint64)
        for k0 in range(ks, ke, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            mask = mm[:, None] & (k < ke)[None, :]
            v = tl.load(x_ptr + base[:, None] + k[None, :], mask=mask, other=0)
            acc ^= _to_u64(v, DT)
        res = tl.reduce(acc, 1, _xor_combine)
        tl.store(out_ptr + m * out_stride + pid_s, res, mask=mm)


@triton.jit
def _trail_kernel(
    x_ptr,
    out_ptr,
    M,
    K,
    chunk,
    out_stride,
    DT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    _trail_body(x_ptr, out_ptr, M, K, chunk, out_stride, DT, BLOCK_M, BLOCK_K)


# Bounded tile search for the work-dominated shapes only. Small shapes keep the
# fixed configuration above, because their latency is launch bound and an
# autotuner lookup would only add per-call host work.
_AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_K": bk}, num_warps=nw, num_stages=ns)
    for (bm, bk, nw, ns) in (
        (1, 256, 1, 2),
        (1, 512, 2, 2),
        (1, 512, 4, 3),
        (1, 1024, 4, 2),
        (1, 1024, 4, 3),
        (1, 1024, 4, 4),
        (1, 2048, 4, 2),
        (1, 2048, 8, 2),
        (1, 2048, 8, 3),
        (1, 2048, 8, 4),
        (1, 4096, 8, 2),
        (1, 4096, 8, 3),
        (2, 512, 4, 2),
        (2, 1024, 8, 2),
        (2, 2048, 8, 3),
        (4, 256, 4, 2),
        (4, 512, 8, 2),
        (4, 1024, 8, 3),
        (4, 2048, 8, 3),
        (4, 4096, 8, 2),
        (8, 128, 4, 2),
        (8, 256, 8, 2),
        (8, 512, 8, 2),
        (8, 1024, 8, 3),
        (8, 2048, 8, 3),
        (16, 256, 8, 2),
        (16, 512, 8, 3),
        (16, 1024, 8, 3),
    )
]


@triton.autotune(configs=_AUTOTUNE_CONFIGS, key=["M", "K", "DT"])
@triton.jit
def _trail_kernel_auto(
    x_ptr,
    out_ptr,
    M,
    K,
    chunk,
    out_stride,
    DT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    _trail_body(x_ptr, out_ptr, M, K, chunk, out_stride, DT, BLOCK_M, BLOCK_K)


@triton.jit
def _generic_kernel(
    x_ptr,
    out_ptr,
    M,
    K,
    chunk,
    out_stride,
    s0,
    s1,
    s2,
    s3,
    t0,
    t1,
    t2,
    t3,
    r0,
    r1,
    r2,
    r3,
    u0,
    u1,
    u2,
    u3,
    DT: tl.constexpr,
    TRANS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Arbitrary strides: kept axes -> M (row major, up to 4 merged runs),
    reduced axes -> K (up to 4 merged runs)."""
    pid = tl.program_id(0)
    pid_s = tl.program_id(1)

    m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mm = m < M

    q = m // s3
    i3 = m % s3
    i2 = q % s2
    q = q // s2
    i1 = q % s1
    i0 = q // s1
    base = (i0 * t0 + i1 * t1 + i2 * t2 + i3 * t3).to(tl.int64)

    ks = pid_s * chunk
    ke = tl.minimum(ks + chunk, K)

    if TRANS:
        acc = tl.zeros([BLOCK_M], dtype=tl.uint64)
        for k0 in range(ks, ke, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            qk = k // r3
            j3 = k % r3
            j2 = qk % r2
            qk = qk // r2
            j1 = qk % r1
            j0 = qk // r1
            delta = (j0 * u0 + j1 * u1 + j2 * u2 + j3 * u3).to(tl.int64)
            mask = (k < ke)[:, None] & mm[None, :]
            v = tl.load(x_ptr + base[None, :] + delta[:, None], mask=mask, other=0)
            acc ^= tl.reduce(_to_u64(v, DT), 0, _xor_combine)
        tl.store(out_ptr + m * out_stride + pid_s, acc, mask=mm)
    else:
        acc = tl.zeros([BLOCK_M], dtype=tl.uint64)
        for k0 in range(ks, ke, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            qk = k // r3
            j3 = k % r3
            j2 = qk % r2
            qk = qk // r2
            j1 = qk % r1
            j0 = qk // r1
            delta = (j0 * u0 + j1 * u1 + j2 * u2 + j3 * u3).to(tl.int64)
            mask = mm[:, None] & (k < ke)[None, :]
            v = tl.load(x_ptr + base[:, None] + delta[None, :], mask=mask, other=0)
            acc ^= tl.reduce(_to_u64(v, DT), 1, _xor_combine)
        tl.store(out_ptr + m * out_stride + pid_s, acc, mask=mm)


@triton.jit
def _combine_kernel(p_ptr, out_ptr, M, S, BLOCK_M: tl.constexpr, BLOCK_S: tl.constexpr):
    """Xor-combine S partials per output word (deterministic, no atomics)."""
    pid = tl.program_id(0)
    m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mm = m < M

    acc = tl.zeros([BLOCK_M, BLOCK_S], dtype=tl.uint64)
    for s0 in range(0, S, BLOCK_S):
        s = s0 + tl.arange(0, BLOCK_S)
        mask = mm[:, None] & (s < S)[None, :]
        v = tl.load(p_ptr + m[:, None] * S + s[None, :], mask=mask, other=0)
        acc ^= v
    tl.store(out_ptr + m, tl.reduce(acc, 1, _xor_combine), mask=mm)


_SM_CACHE = {}


def _sm_count(device):
    key = str(device)
    n = _SM_CACHE.get(key)
    if n is None:
        try:
            n = int(torch.cuda.get_device_properties(device).multi_processor_count)
        except Exception:
            n = 32
        _SM_CACHE[key] = n
    return n


def _prod(seq):
    r = 1
    for v in seq:
        r *= v
    return r


def _merge(dims, shape, strides):
    """Merge original-order dims into runs of [size, stride] (unit stride last)."""
    runs = []
    for i in dims:
        s = shape[i]
        if s == 1:
            continue
        t = strides[i]
        if runs and runs[-1][1] == t * s:
            runs[-1] = (runs[-1][0] * s, t)
        else:
            runs.append((s, t))
    return runs


def _split(m_tiles, K, chunk_hint, device):
    """Split factor over the reduction axis, capped by available work."""
    if m_tiles >= 1024 or K < 8192:
        return 1
    target = _sm_count(device) * 8
    if m_tiles >= target:
        return 1
    s = target // m_tiles
    s = min(s, (K + chunk_hint - 1) // chunk_hint)
    return max(1, s)


# ---------------------------------------------------------------- slow paths


def _slow_trail_split(x, out_shape, M, K, s, code, bk, chunk):
    out = _empty(out_shape, dtype=_U64, device=x.device)
    part = _empty(M * s, dtype=_U64, device=x.device)
    _trail_kernel[(M, s)](
        x, part, M, K, chunk, s, code, 1, bk, num_warps=4, num_stages=2
    )
    _combine_kernel[(triton.cdiv(M, 32),)](
        part, out, M, s, 32, min(triton.next_power_of_2(s), 1024), num_warps=4
    )
    return out


def _slow_generic(x, out_shape, M, K, bm, bk, trans, runs, code, s, chunk):
    out = _empty(out_shape, dtype=_U64, device=x.device)
    m_tiles = (M + bm - 1) // bm
    if s > 1:
        part = _empty(M * s, dtype=_U64, device=x.device)
        _generic_kernel[(m_tiles, s)](
            x,
            part,
            M,
            K,
            chunk,
            s,
            *runs,
            code,
            trans,
            bm,
            bk,
            num_warps=4,
            num_stages=2,
        )
        _combine_kernel[(triton.cdiv(M, 32),)](
            part, out, M, s, 32, min(triton.next_power_of_2(s), 1024), num_warps=4
        )
    else:
        _generic_kernel[(m_tiles, 1)](
            x,
            out,
            M,
            K,
            K,
            1,
            *runs,
            code,
            trans,
            bm,
            bk,
            num_warps=4,
            num_stages=2,
        )
    return out


def _alloc_only(x, out_shape):
    return _empty(out_shape, dtype=_U64, device=x.device)


# ------------------------------------------------------------ plan resolution


def _plan(x, dk, keepdim):
    """Resolve the whole dispatch for one metadata signature.

    Returns either a 5-tuple (out_shape, kernel, grid, args, kwargs) for the
    one-launch fast path, or a callable taking x and returning the output.
    """
    shape = x.shape
    nd = x.ndim
    numel = x.numel()
    code = _CODE[x.dtype]

    if nd == 0:
        return ((), _trail_kernel, (1, 1), (1, 1, 1, 1, code, 1, 1), {"num_warps": 1})

    if dk is _ALL:
        kept = ()
        rset = set(range(nd))
    elif type(dk) is int:
        rset = {dk % nd}
        kept = tuple(i for i in range(nd) if i not in rset)
    else:
        rset = set(d % nd for d in dk)
        kept = tuple(i for i in range(nd) if i not in rset)

    if keepdim:
        out_shape = tuple((1 if i in rset else shape[i]) for i in range(nd))
    else:
        out_shape = tuple(shape[i] for i in kept)
    if _prod(out_shape) == 0:
        return functools.partial(_alloc_only, out_shape=out_shape)

    if len(kept) == 0:
        if x.is_contiguous():
            K = numel
            bk = max(32, min(triton.next_power_of_2(K), 1024))
            nw = 1 if bk <= 128 else 4
            s = _split(1, K, 8192, x.device)
            if s == 1:
                return (
                    out_shape,
                    _trail_kernel,
                    (1, 1),
                    (1, K, K, 1, code, 1, bk),
                    {"num_warps": nw, "num_stages": 2},
                )
            chunk = (K + s - 1) // s
            return functools.partial(
                _slow_trail_split,
                out_shape=out_shape,
                M=1,
                K=K,
                s=s,
                code=code,
                bk=bk,
                chunk=chunk,
            )
        red = tuple(range(nd))
    else:
        if x.is_contiguous():
            fr = nd - len(rset)
            red = tuple(sorted(rset))
            if (len(rset) == 1 and red[0] == nd - 1) or red == tuple(range(fr, nd)):
                K = _prod(shape[fr:])
                M = numel // K
                if numel >= 500000 and K >= 64:
                    grid = lambda meta, _M=M: (
                        (_M + meta["BLOCK_M"] - 1) // meta["BLOCK_M"],
                        1,
                    )
                    return (
                        out_shape,
                        _trail_kernel_auto,
                        grid,
                        (M, K, K, 1, code),
                        {},
                    )
                bk = max(32, min(triton.next_power_of_2(K), 1024))
                nw = 1 if bk <= 128 else 4
                s = _split(M, K, bk, x.device)
                if s == 1:
                    return (
                        out_shape,
                        _trail_kernel,
                        (M, 1),
                        (M, K, K, 1, code, 1, bk),
                        {"num_warps": nw, "num_stages": 2},
                    )
                chunk = (K + s - 1) // s
                return functools.partial(
                    _slow_trail_split,
                    out_shape=out_shape,
                    M=M,
                    K=K,
                    s=s,
                    code=code,
                    bk=bk,
                    chunk=chunk,
                )
        red = tuple(sorted(rset))

    # ---- generic strided path ----
    strides = x.stride()
    kept_runs = _merge(kept, shape, strides)
    red_runs = _merge(red, shape, strides)
    if len(kept_runs) > 4 or len(red_runs) > 4:
        raise NotImplementedError("hash_tensor: too many non-mergeable axes")

    M = _prod([r[0] for r in kept_runs])
    K = _prod([r[0] for r in red_runs])
    kept_runs += [(1, 0)] * (4 - len(kept_runs))
    red_runs += [(1, 0)] * (4 - len(red_runs))
    kept_unit = any(t == 1 and s > 1 for s, t in kept_runs)
    red_unit = any(t == 1 and s > 1 for s, t in red_runs)
    trans = 1 if (kept_unit and not red_unit) else 0

    bm = min(triton.next_power_of_2(M), 64)
    bk = max(1, min(triton.next_power_of_2(K), 64))
    m_tiles = (M + bm - 1) // bm
    s = _split(m_tiles, K, bk, x.device)
    runs = (
        kept_runs[0][0],
        kept_runs[1][0],
        kept_runs[2][0],
        kept_runs[3][0],
        kept_runs[0][1],
        kept_runs[1][1],
        kept_runs[2][1],
        kept_runs[3][1],
        red_runs[0][0],
        red_runs[1][0],
        red_runs[2][0],
        red_runs[3][0],
        red_runs[0][1],
        red_runs[1][1],
        red_runs[2][1],
        red_runs[3][1],
    )
    chunk = (K + s - 1) // s
    return functools.partial(
        _slow_generic,
        out_shape=out_shape,
        M=M,
        K=K,
        bm=bm,
        bk=bk,
        trans=trans,
        runs=runs,
        code=code,
        s=s,
        chunk=chunk,
    )


# ------------------------------------------------------------------- entry


_PLANS = {}


def hash_tensor(x, dim=None, keepdim=False, mode=0):
    logger.debug("GEMS_METAX HASH_TENSOR")
    if mode != 0:
        raise RuntimeError("Unknown hash_tensor mode: %r" % (mode,))

    ty = type(dim)
    if ty is int:
        dk = dim
    elif ty is list:
        n = len(dim)
        dk = dim[0] if n == 1 else (_ALL if n == 0 else tuple(dim))
    elif dim is None:
        dk = _ALL
    else:
        dk = tuple(dim) if len(dim) else _ALL

    key = (x.shape, x.stride(), dk, keepdim, x.dtype)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _PLANS[key] = _plan(x, dk, keepdim)

    if type(plan) is tuple:
        out_shape, kern, grid, args, kw = plan
        out = _empty(out_shape, dtype=_U64, device=x.device)
        kern[grid](x, out, *args, **kw)
        return out
    return plan(x)
