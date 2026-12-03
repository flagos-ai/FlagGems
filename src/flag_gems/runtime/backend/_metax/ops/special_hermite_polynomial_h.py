"""Physicists' Hermite polynomial H_n(x) as a fused Triton elementwise kernel.

Contract mirrored from the FlagGems reference:
  * x must be a float32 / float64 tensor (other dtypes raise ValueError).
  * n may be a Tensor (broadcastable against x) or a Python int/float.
    Degrees outside [0, 9] raise ValueError.
  * result dtype == x.dtype, shape == broadcast(x.shape, n.shape).

Per-call host cost dominates small inputs, so the wrapper is metadata-only and
the launch path is kept minimal:
  * `_k_deg`     scalar (host-known) degree: no n traffic and no device sync.
  * `_k_uni`     n.numel() == 1 (0-dim degree tensor): one scalar n load.
  * `_k_vec`     per-lane degree, x and n both dense over the same shape.
  * `_k_vec_big` same, for large exactly-divisible sizes: unmasked, no integer
                 scalar arguments, with evict-first load hints and a streaming
                 store because none of the traffic is ever re-read.
  * `_k_strided` rank<=8 stride decomposition (broadcast / non-contiguous).

Out-of-range tensor degrees are detected inside the compute kernel by a
predicated 4-byte store into a small int32 scratch flag, replacing the
reference's n.to(int32) materialization plus two min/max reduction passes. The
flag is output-independent scratch state: it is always zero on entry and is
re-zeroed on the (cold) violation branch before the ValueError is raised.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_MAXRANK = 8
_BIG = 1 << 20  # autotuned path threshold (elements)

# device index -> 1-element int32 scratch flag, always zero at call entry
_FLAGS = {}


def _flag_for(device):
    idx = device.index
    if idx is None:
        idx = torch.cuda.current_device() if device.type == "cuda" else 0
    flag = _FLAGS.get(idx)
    if flag is None:
        flag = torch.zeros(1, dtype=torch.int32, device=device)
        _FLAGS[idx] = flag
    return flag


@triton.jit
def _h_all(x):
    """H_0(x) .. H_9(x) via the three-term recurrence (in x's precision)."""
    two_x = 2.0 * x
    h0 = 0.0 * x + 1.0
    h1 = two_x
    h2 = two_x * h1 - 2.0 * h0
    h3 = two_x * h2 - 4.0 * h1
    h4 = two_x * h3 - 6.0 * h2
    h5 = two_x * h4 - 8.0 * h3
    h6 = two_x * h5 - 10.0 * h4
    h7 = two_x * h6 - 12.0 * h5
    h8 = two_x * h7 - 14.0 * h6
    h9 = two_x * h8 - 16.0 * h7
    return h0, h1, h2, h3, h4, h5, h6, h7, h8, h9


@triton.jit
def _pick_deg(nq, h0, h1, h2, h3, h4, h5, h6, h7, h8, h9):
    """Select H_nq from the precomputed series (branch free)."""
    r = tl.where(nq == 0, h0, h1)
    r = tl.where(nq == 1, h1, r)
    r = tl.where(nq == 2, h2, r)
    r = tl.where(nq == 3, h3, r)
    r = tl.where(nq == 4, h4, r)
    r = tl.where(nq == 5, h5, r)
    r = tl.where(nq == 6, h6, r)
    r = tl.where(nq == 7, h7, r)
    r = tl.where(nq == 8, h8, r)
    r = tl.where(nq == 9, h9, r)
    return r


@triton.jit
def _k_deg(
    x_ptr,
    out_ptr,
    numel,
    deg,
    EVEN: tl.constexpr,
    I64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if I64:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        offs = tl.max_contiguous(
            tl.multiple_of(pid * BLOCK + tl.arange(0, BLOCK), BLOCK), BLOCK
        )
    if EVEN:
        x = tl.load(x_ptr + offs)
    else:
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    h0, h1, h2, h3, h4, h5, h6, h7, h8, h9 = _h_all(x)
    res = _pick_deg(deg, h0, h1, h2, h3, h4, h5, h6, h7, h8, h9)
    if EVEN:
        tl.store(out_ptr + offs, res)
    else:
        tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _k_uni(
    x_ptr,
    n_ptr,
    out_ptr,
    flag_ptr,
    numel,
    EVEN: tl.constexpr,
    I64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if I64:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        offs = tl.max_contiguous(
            tl.multiple_of(pid * BLOCK + tl.arange(0, BLOCK), BLOCK), BLOCK
        )
    if EVEN:
        x = tl.load(x_ptr + offs)
    else:
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    nq = tl.load(n_ptr).to(tl.int32)
    h0, h1, h2, h3, h4, h5, h6, h7, h8, h9 = _h_all(x)
    res = _pick_deg(nq, h0, h1, h2, h3, h4, h5, h6, h7, h8, h9)
    if EVEN:
        tl.store(out_ptr + offs, res)
    else:
        tl.store(out_ptr + offs, res, mask=mask)

    bad = ((nq < 0) | (nq > 9)) & (tl.arange(0, BLOCK) == 0)
    tl.store(flag_ptr + tl.zeros([BLOCK], tl.int32), 1, mask=bad)


@triton.jit
def _k_vec(
    x_ptr,
    n_ptr,
    out_ptr,
    flag_ptr,
    numel,
    EVEN: tl.constexpr,
    I64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if I64:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        offs = tl.max_contiguous(
            tl.multiple_of(pid * BLOCK + tl.arange(0, BLOCK), BLOCK), BLOCK
        )
    if EVEN:
        x = tl.load(x_ptr + offs)
        nq = tl.load(n_ptr + offs).to(tl.int32)
    else:
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        nq = tl.load(n_ptr + offs, mask=mask, other=0).to(tl.int32)

    h0, h1, h2, h3, h4, h5, h6, h7, h8, h9 = _h_all(x)
    res = _pick_deg(nq, h0, h1, h2, h3, h4, h5, h6, h7, h8, h9)
    bad = (nq < 0) | (nq > 9)
    if EVEN:
        tl.store(out_ptr + offs, res)
    else:
        tl.store(out_ptr + offs, res, mask=mask)
        bad = bad & mask
    tl.store(flag_ptr + tl.zeros([BLOCK], tl.int32), 1, mask=bad)


@triton.jit
def _k_vec_big(x_ptr, n_ptr, out_ptr, flag_ptr):
    # Caller guarantees numel % 512 == 0 and numel < 2**31, so the bounds mask
    # and the integer index scalars are compiled away; the call site carries
    # nothing but the four buffers. Block granularity is what is left to vary:
    # 512 elements over 2 warps keeps the proven 4 elements (16 B) per thread
    # and the same elements-per-thread ratio, but doubles the program count.
    pid = tl.program_id(0)
    offs = tl.max_contiguous(tl.multiple_of(pid * 512 + tl.arange(0, 512), 512), 512)
    x = tl.load(x_ptr + offs, eviction_policy="evict_first")
    nq = tl.load(n_ptr + offs, eviction_policy="evict_first").to(tl.int32)

    h0, h1, h2, h3, h4, h5, h6, h7, h8, h9 = _h_all(x)
    res = _pick_deg(nq, h0, h1, h2, h3, h4, h5, h6, h7, h8, h9)
    # no element of x, n or out is ever re-read, so keep the streaming traffic
    # out of the way of the (tiny) fraction of L2 that is still useful
    tl.store(out_ptr + offs, res, cache_modifier=".cs", eviction_policy="evict_first")
    tl.store(flag_ptr + tl.zeros([512], tl.int32), 1, mask=(nq < 0) | (nq > 9))


@triton.jit
def _k_strided(
    x_ptr,
    n_ptr,
    out_ptr,
    flag_ptr,
    numel,
    deg,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    xs5,
    xs6,
    xs7,
    ns0,
    ns1,
    ns2,
    ns3,
    ns4,
    ns5,
    ns6,
    ns7,
    HAS_N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel

    rem = offs.to(tl.int64)
    xoff = tl.zeros([BLOCK], tl.int64)
    noff = tl.zeros([BLOCK], tl.int64)
    shapes = [s7, s6, s5, s4, s3, s2, s1, s0]
    xsts = [xs7, xs6, xs5, xs4, xs3, xs2, xs1, xs0]
    nsts = [ns7, ns6, ns5, ns4, ns3, ns2, ns1, ns0]
    # literal 8 == _MAXRANK: a jit body may not read a plain module global
    for j in tl.static_range(8):
        sz = shapes[j]
        idx = rem % sz
        rem = rem // sz
        xoff += idx * xsts[j]
        noff += idx * nsts[j]

    x = tl.load(x_ptr + xoff, mask=mask, other=0.0)
    h0, h1, h2, h3, h4, h5, h6, h7, h8, h9 = _h_all(x)

    if HAS_N:
        nq = tl.load(n_ptr + noff, mask=mask, other=0).to(tl.int32)
    else:
        nq = deg

    res = _pick_deg(nq, h0, h1, h2, h3, h4, h5, h6, h7, h8, h9)
    tl.store(out_ptr + offs, res, mask=mask)

    if HAS_N:
        bad = ((nq < 0) | (nq > 9)) & mask
        tl.store(flag_ptr + tl.zeros([BLOCK], tl.int32), 1, mask=bad)


def _cfg(numel):
    """(BLOCK, num_warps) for a 1-D elementwise launch; grid = cdiv(numel, BLOCK)."""
    if numel >= 1024:
        return 1024, 4
    block = 64
    while block < numel:
        block <<= 1
    return block, 1 if block <= 128 else 2


def _eff_strides(t, shape_out):
    """Effective (broadcast) strides of t over shape_out; 0 for broadcast dims."""
    r = len(shape_out)
    ts = t.shape
    st = t.stride()
    off = r - len(ts)
    res = [0] * r
    for i in range(r):
        j = i - off
        if j < 0:
            res[i] = 0
        elif ts[j] == 1 and shape_out[i] != 1:
            res[i] = 0
        else:
            res[i] = st[j]
    return res


def _is_flat(shape_out, strides):
    """True when strides describe a dense row-major layout of shape_out."""
    exp = 1
    for i in range(len(shape_out) - 1, -1, -1):
        s = shape_out[i]
        if s == 1:
            continue
        if strides[i] != exp:
            return False
        exp *= s
    return True


_DEG_MSG = "special_hermite_polynomial_h only supports n in [0, 9], got n="


def _strided(x, n, out, flag, numel, deg, has_n, shape_out):
    r = len(shape_out)
    if r > _MAXRANK:
        raise ValueError("special_hermite_polynomial_h: rank > 8 is not supported")
    pad = [1] * (_MAXRANK - r)
    shp = pad + list(shape_out)
    xsp = pad + _eff_strides(x, shape_out)
    nsp = pad + (_eff_strides(n, shape_out) if has_n else [0] * r)
    _k_strided[((numel + 1023) // 1024,)](
        x,
        n if has_n else x,
        out,
        flag,
        numel,
        deg,
        *shp,
        *xsp,
        *nsp,
        HAS_N=has_n,
        BLOCK=1024,
        num_warps=4,
    )


def _deg_path(x, deg):
    if x.is_contiguous():
        numel = x.numel()
        out = torch.empty_like(x)
        if numel == 0:
            return out
        block, warps = _cfg(numel)
        _k_deg[((numel + block - 1) // block,)](
            x,
            out,
            numel,
            deg,
            numel % block == 0,
            numel >= 2**31,
            block,
            num_warps=warps,
        )
        return out

    shape_out = x.shape
    out = torch.empty(shape_out, dtype=x.dtype, device=x.device)
    numel = out.numel()
    if numel == 0:
        return out
    _strided(x, None, out, out, numel, deg, False, shape_out)
    return out


def _tensor_path(x, n):
    if x.shape == n.shape and x.is_contiguous() and n.is_contiguous():
        numel = x.numel()
        out = torch.empty_like(x)
        if numel == 0:
            return out
        flag = _flag_for(x.device)
        if numel == 1:
            block, warps = _cfg(numel)
            _k_uni[((numel + block - 1) // block,)](
                x,
                n,
                out,
                flag,
                numel,
                True,
                False,
                block,
                num_warps=warps,
            )
        elif numel >= _BIG and (numel & 511) == 0 and numel < 2**31:
            _k_vec_big[(numel >> 9,)](x, n, out, flag, num_warps=2)
        else:
            block, warps = _cfg(numel)
            _k_vec[((numel + block - 1) // block,)](
                x,
                n,
                out,
                flag,
                numel,
                numel % block == 0,
                numel >= 2**31,
                block,
                num_warps=warps,
            )
    else:
        shape_out = torch.broadcast_shapes(x.shape, n.shape)
        out = torch.empty(shape_out, dtype=x.dtype, device=x.device)
        numel = out.numel()
        if numel == 0:
            return out
        flag = _flag_for(x.device)
        xs = _eff_strides(x, shape_out)
        if (
            n.numel() == 1
            and tuple(shape_out) == tuple(x.shape)
            and _is_flat(shape_out, xs)
        ):
            block, warps = _cfg(numel)
            _k_uni[((numel + block - 1) // block,)](
                x,
                n,
                out,
                flag,
                numel,
                numel % block == 0,
                numel >= 2**31,
                block,
                num_warps=warps,
            )
        elif _is_flat(shape_out, xs) and _is_flat(
            shape_out, _eff_strides(n, shape_out)
        ):
            block, warps = _cfg(numel)
            _k_vec[((numel + block - 1) // block,)](
                x,
                n,
                out,
                flag,
                numel,
                numel % block == 0,
                numel >= 2**31,
                block,
                num_warps=warps,
            )
        else:
            _strided(x, n, out, flag, numel, 0, True, shape_out)

    if flag.item() != 0:
        flag.zero_()
        raise ValueError(_DEG_MSG + "a tensor with out-of-range degree")
    return out


def special_hermite_polynomial_h(x, n):
    logger.debug("GEMS_METAX SPECIAL_HERMITE_POLYNOMIAL_H")
    """H_n(x) for physicists' Hermite polynomials."""
    if not isinstance(x, torch.Tensor):
        raise ValueError("First argument must be a tensor")
    if x.dtype is torch.float32 or x.dtype is torch.float64:
        pass
    else:
        raise ValueError(f"Unsupported dtype {x.dtype}")

    if n.__class__ is torch.Tensor:
        return _tensor_path(x, n)
    if isinstance(n, (int, float)):
        deg = int(n)
        if deg < 0 or deg > 9:
            raise ValueError(_DEG_MSG + str(n))
        return _deg_path(x, deg)
    if isinstance(n, torch.Tensor):
        return _tensor_path(x, n)
    raise ValueError("n must be a Tensor, int, or float")
