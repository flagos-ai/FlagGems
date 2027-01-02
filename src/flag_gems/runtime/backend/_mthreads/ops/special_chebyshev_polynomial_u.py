"""Chebyshev polynomial of the second kind U_n(x), elementwise, Triton.

Reference behaviour established from the target (ATen on MUSA, torch 2.9.1) with
a numerical probe:
  * only float32 input is implemented (Half/BFloat16 raise NotImplementedError),
  * values equal the exact polynomial U_n for integer n over the whole real line,
    including |x| > 1 and x == +-1 (U_2(1) = 3, U_5(2) = -780, U_3(-2) = -56),
    i.e. the reference is NOT the trig closed form sin((n+1)acos x)/sin(acos x),
  * degree n must lie in [0, 5]; the reference wrapper raises ValueError
    otherwise, and negative n has no polynomial meaning.

Hence the kernel evaluates the three-term recurrence
    U_0 = 1, U_1 = 2x, U_{k+1} = 2x U_k - U_{k-1}
which needs no transcendental function at all. The scored path (scalar python-int
n) is a straight-line compile-time unrolled polynomial with no dependence on the
device value of n, so it needs no device->host read.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _u_static_body(
    x_ptr, out_ptr, N, DEG: tl.constexpr, BLOCK: tl.constexpr, EVEN: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(x_ptr + offs)
    else:
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
    xf = x.to(tl.float32)
    if DEG == 0:
        r = tl.full([BLOCK], 1.0, tl.float32)
    elif DEG == 1:
        r = xf + xf
    else:
        two = xf + xf
        u_prev = tl.full([BLOCK], 1.0, tl.float32)
        u_cur = two
        for _k in tl.static_range(2, DEG + 1):
            u_next = two * u_cur - u_prev
            u_prev = u_cur
            u_cur = u_next
        r = u_cur
    o = r.to(out_ptr.dtype.element_ty)
    if EVEN:
        tl.store(out_ptr + offs, o)
    else:
        tl.store(out_ptr + offs, o, mask=m)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 1024, "EP": "", "CM": ""}, num_warps=4),
        triton.Config({"BLOCK": 2048, "EP": "", "CM": ""}, num_warps=8),
        triton.Config({"BLOCK": 4096, "EP": "", "CM": ""}, num_warps=8),
        triton.Config({"BLOCK": 8192, "EP": "", "CM": ""}, num_warps=8),
        triton.Config({"BLOCK": 4096, "EP": "evict_first", "CM": ".wt"}, num_warps=4),
        triton.Config({"BLOCK": 4096, "EP": "evict_first", "CM": ".wt"}, num_warps=8),
        triton.Config({"BLOCK": 8192, "EP": "evict_first", "CM": ".wt"}, num_warps=8),
        triton.Config({"BLOCK": 8192, "EP": "evict_first", "CM": ".cs"}, num_warps=8),
        triton.Config({"BLOCK": 16384, "EP": "evict_first", "CM": ".wt"}, num_warps=16),
        triton.Config({"BLOCK": 16384, "EP": "", "CM": ""}, num_warps=8),
    ],
    key=["N"],
)
@triton.jit
def _u_static_kernel_tuned(
    x_ptr,
    out_ptr,
    N,
    DEG: tl.constexpr,
    BLOCK: tl.constexpr,
    EP: tl.constexpr,
    CM: tl.constexpr,
):
    """Mask-free variant for numel divisible by the largest candidate block."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, eviction_policy=EP)
    xf = x.to(tl.float32)
    if DEG == 0:
        r = tl.full([BLOCK], 1.0, tl.float32)
    elif DEG == 1:
        r = xf + xf
    else:
        two = xf + xf
        u_prev = tl.full([BLOCK], 1.0, tl.float32)
        u_cur = two
        for _k in tl.static_range(2, DEG + 1):
            u_next = two * u_cur - u_prev
            u_prev = u_cur
            u_cur = u_next
        r = u_cur
    o = r.to(out_ptr.dtype.element_ty)
    if CM == "":
        tl.store(out_ptr + offs, o)
    else:
        tl.store(out_ptr + offs, o, cache_modifier=CM)


@triton.jit
def _u_static_kernel(
    x_ptr,
    out_ptr,
    N,
    DEG: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    _u_static_body(x_ptr, out_ptr, N, DEG, BLOCK, EVEN)


@triton.jit
def _u_body(x, ni, BLOCK: tl.constexpr):
    """U_n(x) for integer n in [0, 5] (guard elsewhere rejects other values)."""
    xf = x.to(tl.float32)
    two = xf + xf
    u_prev = tl.full([BLOCK], 1.0, tl.float32)
    u_cur = two
    r = tl.where(ni == 0, 1.0, u_cur)
    for k in tl.static_range(2, 6):
        u_next = two * u_cur - u_prev
        u_prev = u_cur
        u_cur = u_next
        r = tl.where(ni == k, u_next, r)
    return r


@triton.jit
def _u_tensor_kernel(
    x_ptr,
    n_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    NSCAL: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(x_ptr + offs)
        if NSCAL:
            ni = tl.zeros([BLOCK], tl.int32) + tl.load(n_ptr).to(tl.int32)
        else:
            ni = tl.load(n_ptr + offs).to(tl.int32)
    else:
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        if NSCAL:
            ni = tl.zeros([BLOCK], tl.int32) + tl.load(n_ptr).to(tl.int32)
        else:
            ni = tl.load(n_ptr + offs, mask=m, other=0).to(tl.int32)

    r = _u_body(x, ni, BLOCK)
    o = r.to(out_ptr.dtype.element_ty)
    if EVEN:
        tl.store(out_ptr + offs, o)
    else:
        tl.store(out_ptr + offs, o, mask=m)


@triton.jit
def _u_strided_kernel(
    x_ptr,
    n_ptr,
    out_ptr,
    N,
    s0,
    s1,
    s2,
    s3,
    xs0,
    xs1,
    xs2,
    xs3,
    ns0,
    ns1,
    ns2,
    ns3,
    ND: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    NSCAL: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    shapes = (s0, s1, s2, s3)
    xst = (xs0, xs1, xs2, xs3)
    nst = (ns0, ns1, ns2, ns3)
    rem = offs.to(tl.int64)
    xoff = tl.zeros([BLOCK], tl.int64)
    noff = tl.zeros([BLOCK], tl.int64)
    for d in tl.static_range(0, ND):
        i = rem % shapes[d]
        rem = rem // shapes[d]
        xoff += i * xst[d]
        noff += i * nst[d]
    if EVEN:
        x = tl.load(x_ptr + xoff)
        if NSCAL:
            ni = tl.zeros([BLOCK], tl.int32) + tl.load(n_ptr).to(tl.int32)
        else:
            ni = tl.load(n_ptr + noff).to(tl.int32)
    else:
        m = offs < N
        x = tl.load(x_ptr + xoff, mask=m, other=0.0)
        if NSCAL:
            ni = tl.zeros([BLOCK], tl.int32) + tl.load(n_ptr).to(tl.int32)
        else:
            ni = tl.load(n_ptr + noff, mask=m, other=0).to(tl.int32)

    r = _u_body(x, ni, BLOCK)
    o = r.to(out_ptr.dtype.element_ty)
    if EVEN:
        tl.store(out_ptr + offs.to(tl.int64), o)
    else:
        tl.store(out_ptr + offs.to(tl.int64), o, mask=m)


@triton.jit
def _u_guard_kernel(n_ptr, flag_ptr, N, BLOCK: tl.constexpr):
    """Raise-side range check: flag any n outside [0, 5]."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    ni = tl.load(n_ptr + offs, mask=m, other=0).to(tl.int32)
    bad = ((ni < 0) | (ni > 5)).to(tl.int32)
    if tl.max(bad, 0) > 0:
        tl.atomic_max(flag_ptr + tl.arange(0, 1), 1)


def _guard_message(nmin, nmax):
    return (
        "Chebyshev polynomial order n must be in [0, 5], "
        "got values in [{}, {}]".format(nmin, nmax)
    )


def _check_n_tensor(n):
    flag = torch.zeros(1, dtype=torch.int32, device=n.device)
    numel = n.numel()
    _u_guard_kernel[(triton.cdiv(numel, 1024),)](n, flag, numel, BLOCK=1024)
    if flag.item() != 0:
        raise ValueError(_guard_message("<0", ">5"))


def _launch_cfg(n_elem):
    if n_elem >= 1024:
        block = 1024
    elif n_elem >= 128:
        block = 256
    elif n_elem >= 16:
        block = 64
    else:
        block = 16
    warps = 4 if block >= 256 else 1
    return block, warps


def _collapse(shape, xst, nst):
    dims = []
    for i in range(len(shape)):
        s = shape[i]
        if s == 1:
            continue
        dims.append([s, xst[i], nst[i]])
    merged = []
    for d in dims:
        if merged:
            p = merged[-1]
            if p[1] == d[0] * d[1] and p[2] == d[0] * d[2]:
                p[0] = p[0] * d[0]
                continue
        merged.append(d)
    while len(merged) > 4:
        d = merged.pop(0)
        merged[0][0] = merged[0][0] * d[0]
    return merged


def _strides_right_aligned(t, ndim):
    st = list(t.stride())
    pad = ndim - len(st)
    return [0] * pad + st


def special_chebyshev_polynomial_u(x, n, out=None):
    logger.debug("GEMS_MTHREADS SPECIAL_CHEBYSHEV_POLYNOMIAL_U")
    if isinstance(n, torch.Tensor):
        _check_n_tensor(n)
        shape = torch.broadcast_shapes(x.shape, n.shape)
    else:
        nval = int(n)
        if nval < 0 or nval > 5:
            raise ValueError(_guard_message(nval, nval))
        shape = x.shape

    if out is None:
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
    n_elem = out.numel()
    if n_elem == 0:
        return out

    block, warps = _launch_cfg(n_elem)
    even = (n_elem % block) == 0
    grid = ((n_elem + block - 1) // block,)
    x_flat_ok = x.numel() == n_elem and x.is_contiguous()

    if not isinstance(n, torch.Tensor):
        if x_flat_ok and n_elem >= 1048576 and (n_elem & 16383) == 0:
            _u_static_kernel_tuned[lambda meta: (n_elem // meta["BLOCK"],)](
                x, out, n_elem, DEG=nval
            )
            return out
        _u_static_kernel[grid](
            x,
            out,
            n_elem,
            DEG=nval,
            BLOCK=block,
            EVEN=even,
            num_warps=warps,
        )
        return out

    n_elems = n.numel()
    nscal = n_elems == 1
    if x_flat_ok and (nscal or (n.is_contiguous() and n_elems == n_elem)):
        _u_tensor_kernel[grid](
            x,
            n,
            out,
            n_elem,
            BLOCK=block,
            EVEN=even,
            NSCAL=nscal,
            num_warps=warps,
        )
        return out

    # ---- generic broadcast / strided path ---------------------------------
    ndim = len(out.shape)
    xst = _strides_right_aligned(x, ndim)
    nst = [0] * ndim if nscal else _strides_right_aligned(n, ndim)
    dims = _collapse(list(out.shape), xst, nst)
    nd = len(dims)
    while len(dims) < 4:
        dims.append([1, 0, 0])
    _u_strided_kernel[grid](
        x,
        n,
        out,
        n_elem,
        dims[0][0],
        dims[1][0],
        dims[2][0],
        dims[3][0],
        dims[0][1],
        dims[1][1],
        dims[2][1],
        dims[3][1],
        dims[0][2],
        dims[1][2],
        dims[2][2],
        dims[3][2],
        ND=nd,
        BLOCK=block,
        EVEN=even,
        NSCAL=nscal,
        num_warps=warps,
    )
    return out
