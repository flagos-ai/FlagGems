"""Triton implementation of ``torch.special.chebyshev_polynomial_t``.

The reference (ATen ``chebyshev_polynomial_t_forward``) is a branch chain:

    if n < 0:                       return 0
    if |x| == 1:                    return 1 if (x > 0 or n even) else -1
    if n > 6 and |x| < 1:           return cos(n * acos(x))
    if n == 0:                      return 1
    if n == 1:                      return x
    p, q = 1, x
    k = 2
    while k <= n and not isnan(q):  r = (x + x) * q - p; p = q; q = r; k += 1
    return r                        # uninitialised (=> NaN) when the loop never runs

``n`` reaches the kernel truncated toward zero (``static_cast<int64_t>``), so a
non-integral or negative degree is handled by the same chain.  The kernels below
reproduce that chain, preserving the ATen evaluation *order* so the rounding of
every branch matches the reference.

Two evaluation forms are provided for the same chain:

* ``_cheb_t_eval_scalar`` - the degree is uniform over the whole launch (Python
  int, or a single-element tensor).  Every branch becomes a uniform scalar
  branch, so the closed form (and its transcendentals) is not even executed for
  the small degrees that dominate real use, and the common degrees 2..5 are
  emitted as straight-line FMAs.
* ``_cheb_t_eval_tensor`` - the degree varies per element, so each step is a
  masked select and every branch is evaluated before selecting.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

try:  # math builtins live in tl.math on the flagtree/metax backend
    _acos = tl.math.acos
    _cos = tl.math.cos
except AttributeError:  # pragma: no cover - fallback for other Triton builds
    from triton.language.extra import libdevice as _libdevice

    _acos = _libdevice.acos
    _cos = _libdevice.cos

_BLOCK = 1024
_UNROLL = 4
_ELEMS = _BLOCK * _UNROLL
_NUM_WARPS = 4
_MAX_GROUPS = 8

# Bounded configuration search, applied only to the large shapes where kernel
# time dominates.  Round 4 measured this list as non-flat (167.8M: 931.6 ->
# 901.1 us), so elements-per-program and warps are a real lever there; every
# entry is legal for the same body (no in-place accumulation, no reset hook).
# The launch-bound shapes keep the smaller fixed single-path kernel instead,
# because there the round-4 in-kernel full/tail branch cost ~0.5 us each.
_AUTOTUNE_MIN_ELEMS = 1 << 19
# Shapes below the autotune threshold are launch bound (round 7 measured the
# per-call floor dropping ~2 us when the compiled instance went from 16 live
# values per thread to 2), so they all use one small fixed instance.
_TINY_BLOCK = 512
_CONFIGS = [
    triton.Config({"BLOCK": 1024, "UNROLL": 1}, num_warps=4),
    triton.Config({"BLOCK": 512, "UNROLL": 2}, num_warps=4),
    triton.Config({"BLOCK": 1024, "UNROLL": 2}, num_warps=4),
    triton.Config({"BLOCK": 1024, "UNROLL": 4}, num_warps=4),
    triton.Config({"BLOCK": 1024, "UNROLL": 2}, num_warps=8),
    triton.Config({"BLOCK": 2048, "UNROLL": 2}, num_warps=8),
]

_DTYPE_NAME = {
    torch.float16: "Half",
    torch.bfloat16: "BFloat16",
    torch.complex64: "ComplexFloat",
    torch.complex128: "ComplexDouble",
    torch.float64: "Double",
    torch.int8: "Char",
    torch.int16: "Short",
    torch.int32: "Int",
    torch.int64: "Long",
    torch.uint8: "Byte",
    torch.bool: "Bool",
}

_INT_DTYPES = frozenset(
    [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool]
)


class _UnsupportedDtype(ValueError, NotImplementedError):
    """Compute dtype not implemented by this kernel."""

    def __init__(self, dtype):
        name = _DTYPE_NAME.get(dtype, str(dtype).replace("torch.", ""))
        super().__init__(
            "chebyshev_polynomial_t only supports float32/float64 tensors; "
            "\"chebyshev_polynomial_t_cuda\" not implemented for '{}'".format(name)
        )


@triton.jit
def _cheb_t_eval_scalar(x, ns):
    """T_ns(x) with a degree that is uniform across the launch."""
    zero = tl.zeros_like(x)  # not x*0: that would be NaN for |x| = inf
    one = zero + 1.0
    two_x = x + x

    t2 = two_x * x - one
    if ns == 2:
        res = t2
    elif ns == 3:
        res = two_x * t2 - x
    elif ns == 4:
        res = two_x * (two_x * t2 - x) - t2
    elif ns == 5:
        t3 = two_x * t2 - x
        res = two_x * (two_x * t3 - t2) - t3
    else:
        # degrees 0/1, negative degrees and degrees >= 6 fall back to the loop
        p = one
        q = x
        r = zero * float("nan")
        for k in range(2, ns + 1):
            r = two_x * q - p
            p = q
            q = r
        res = r
        if ns > 6:
            closed = _cos(ns.to(x.dtype) * _acos(x))
            res = tl.where(tl.abs(x) < 1.0, closed, res)
        res = tl.where(ns == 0, one, tl.where(ns == 1, x, res))

    # |x| == 1 has priority over the degree branches (but not over ns < 0)
    boundary = tl.where(ns % 2 == 0, one, zero - one)
    boundary = tl.where(x > 0.0, one, boundary)
    res = tl.where(tl.abs(x) == 1.0, boundary, res)
    return tl.where(ns < 0, zero, res)


@triton.jit
def _cheb_t_eval_tensor(x, n_int):
    """T_n(x) with a per-element degree, mirroring ATen's masked select chain."""
    zero = tl.zeros_like(x)  # not x*0: that would be NaN for |x| = inf
    one = zero + 1.0
    nan = zero * float("nan")
    two_x = x + x

    # Recurrence T_k = 2x*T_{k-1} - T_{k-2}; unrolled for the common degrees.
    p = one
    q = x
    r = nan
    for k in tl.static_range(2, 6):
        act = k <= n_int
        rr = two_x * q - p
        p = tl.where(act, q, p)
        q = tl.where(act, rr, q)
        r = tl.where(act, rr, r)

    # The recurrence must run to n for every lane except those served by the
    # closed form (n > 6 with |x| < 1); degree 6 itself always needs it.
    need = (n_int >= 6) & ~((n_int > 6) & (tl.abs(x) < 1.0))
    kmax = tl.max(tl.where(need, n_int, 0))
    kmax = tl.minimum(kmax, 1 << 20).to(tl.int32)
    for k in range(6, kmax + 1):
        act = k <= n_int
        rr = two_x * q - p
        p = tl.where(act, q, p)
        q = tl.where(act, rr, q)
        r = tl.where(act, rr, r)

    res = tl.where(n_int == 0, one, tl.where(n_int == 1, x, r))

    in_domain = tl.abs(x) < 1.0
    closed_sel = (n_int > 6) & in_domain
    closed = _cos(n_int.to(x.dtype) * _acos(x))
    res = tl.where(closed_sel, closed, res)

    at_one = tl.abs(x) == 1.0
    boundary = tl.where(n_int % 2 == 0, one, zero - one)
    boundary = tl.where(x > 0.0, one, boundary)
    res = tl.where(at_one, boundary, res)

    res = tl.where(n_int < 0, zero, res)
    return res


@triton.jit
def _cheb_t_flat_scalar_kernel(
    x_ptr,
    n_ptr,
    out_ptr,
    numel,
    n_host,
    N_MODE: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
    UNROLL: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * (BLOCK * UNROLL)
    if N_MODE == 0:
        ns = tl.load(n_ptr).to(tl.int32)
    else:
        ns = n_host
    for i in tl.static_range(UNROLL):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
        if EVEN:
            x = tl.load(x_ptr + offs)
            tl.store(out_ptr + offs, _cheb_t_eval_scalar(x, ns))
        else:
            mask = offs < numel
            x = tl.load(x_ptr + offs, mask=mask, other=0.0)
            tl.store(out_ptr + offs, _cheb_t_eval_scalar(x, ns), mask=mask)


@triton.jit
def _cheb_t_flat_scalar_kernel_tuned(
    x_ptr,
    n_ptr,
    out_ptr,
    numel,
    n_host,
    N_MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    UNROLL: tl.constexpr,
):
    # Same body, but the tail decision is a uniform per-program branch so any
    # (BLOCK, UNROLL) from _CONFIGS is legal: full programs take the unmasked
    # path, only the ragged last program pays for bounds predicates.
    pid = tl.program_id(0)
    base = pid * (BLOCK * UNROLL)
    if N_MODE == 0:
        ns = tl.load(n_ptr).to(tl.int32)
    else:
        ns = n_host
    if base + BLOCK * UNROLL <= numel:
        for i in tl.static_range(UNROLL):
            offs = base + i * BLOCK + tl.arange(0, BLOCK)
            offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
            x = tl.load(x_ptr + offs)
            tl.store(out_ptr + offs, _cheb_t_eval_scalar(x, ns))
    else:
        for i in tl.static_range(UNROLL):
            offs = base + i * BLOCK + tl.arange(0, BLOCK)
            offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
            mask = offs < numel
            x = tl.load(x_ptr + offs, mask=mask, other=0.0)
            tl.store(out_ptr + offs, _cheb_t_eval_scalar(x, ns), mask=mask)


_cheb_t_flat_scalar_kernel_tuned = triton.autotune(configs=_CONFIGS, key=["numel"])(
    _cheb_t_flat_scalar_kernel_tuned
)


@triton.jit
def _cheb_t_flat_tensor_kernel(
    x_ptr,
    n_ptr,
    out_ptr,
    numel,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
    UNROLL: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * (BLOCK * UNROLL)
    for i in tl.static_range(UNROLL):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
        if EVEN:
            x = tl.load(x_ptr + offs)
            n_int = tl.load(n_ptr + offs).to(tl.int32)
            tl.store(out_ptr + offs, _cheb_t_eval_tensor(x, n_int))
        else:
            mask = offs < numel
            x = tl.load(x_ptr + offs, mask=mask, other=0.0)
            n_int = tl.load(n_ptr + offs, mask=mask, other=0).to(tl.int32)
            tl.store(out_ptr + offs, _cheb_t_eval_tensor(x, n_int), mask=mask)


@triton.jit
def _cheb_t_strided_kernel(
    x_ptr,
    n_ptr,
    out_ptr,
    numel,
    n_host,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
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
    N_MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    idx = offs
    xoff = tl.zeros([BLOCK], tl.int32)
    noff = tl.zeros([BLOCK], tl.int32)

    c = idx % d0
    idx = idx // d0
    xoff += c * xs0
    noff += c * ns0
    c = idx % d1
    idx = idx // d1
    xoff += c * xs1
    noff += c * ns1
    c = idx % d2
    idx = idx // d2
    xoff += c * xs2
    noff += c * ns2
    c = idx % d3
    idx = idx // d3
    xoff += c * xs3
    noff += c * ns3
    c = idx % d4
    idx = idx // d4
    xoff += c * xs4
    noff += c * ns4
    c = idx % d5
    idx = idx // d5
    xoff += c * xs5
    noff += c * ns5
    c = idx % d6
    idx = idx // d6
    xoff += c * xs6
    noff += c * ns6
    c = idx % d7
    idx = idx // d7
    xoff += c * xs7
    noff += c * ns7

    x = tl.load(x_ptr + xoff, mask=mask, other=0.0)
    if N_MODE == 2:
        n_int = n_host + tl.zeros([BLOCK], tl.int32)
    elif N_MODE == 0:
        n_int = tl.load(n_ptr).to(tl.int32) + tl.zeros([BLOCK], tl.int32)
    else:
        n_int = tl.load(n_ptr + noff, mask=mask, other=0).to(tl.int32)
    res = _cheb_t_eval_tensor(x, n_int)
    tl.store(out_ptr + offs, res, mask=mask)


def _broadcast_strides(t, out_shape):
    """Per-output-dim strides of ``t`` under broadcasting (metadata only)."""
    rank = len(out_shape)
    strides = [0] * rank
    t_shape = t.shape
    j = len(t_shape) - 1
    for i in range(rank - 1, -1, -1):
        if j >= 0:
            if t_shape[j] != 1:
                strides[i] = t.stride(j)
            j -= 1
    return strides


def _groups(out_shape, x_strides, n_strides):
    """Merge trailing dims into flat groups: (size, x_stride, n_stride)."""
    groups = []
    for i in range(len(out_shape) - 1, -1, -1):
        size = out_shape[i]
        xs = x_strides[i]
        ns = n_strides[i]
        if groups:
            g_size, g_xs, g_ns = groups[-1]
            if xs == g_xs * g_size and ns == g_ns * g_size:
                groups[-1] = (g_size * size, g_xs, g_ns)
                continue
        groups.append((size, xs, ns))
    return groups


def special_chebyshev_polynomial_t(x, n):
    logger.debug("GEMS_METAX SPECIAL_CHEBYSHEV_POLYNOMIAL_T")
    """Chebyshev polynomial of the first kind T_n(x), elementwise."""
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    xt = x.dtype
    if xt != torch.float32 and xt != torch.float64:
        raise _UnsupportedDtype(xt)

    is_tensor_n = isinstance(n, torch.Tensor)
    if is_tensor_n:
        nd = n.dtype
        if nd != xt and nd not in _INT_DTYPES:
            raise _UnsupportedDtype(nd)
        if n.numel() == 1:
            n_mode = 0
            out_shape = x.shape
        elif n.shape == x.shape and n.is_contiguous():
            n_mode = 1
            out_shape = x.shape
        else:
            n_mode = 1
            out_shape = torch.broadcast_shapes(x.shape, n.shape)
        n_host = 0
    elif isinstance(n, (int, float)):
        n_mode = 2
        n_host = int(n)
        out_shape = x.shape
    else:
        raise _UnsupportedDtype(type(n))

    if out_shape is x.shape:
        out = torch.empty_like(x)
        fast = x.is_contiguous()
    else:
        out = torch.empty(out_shape, dtype=xt, device=x.device)
        fast = x.shape == out_shape and x.is_contiguous()
    numel = out.numel()
    if numel == 0:
        return out

    if fast and (n_mode != 1 or (n.shape == out_shape and n.is_contiguous())):
        nptr = x if n_mode == 2 else n
        if n_mode == 1:
            _cheb_t_flat_tensor_kernel[((numel + _ELEMS - 1) // _ELEMS,)](
                x,
                n,
                out,
                numel,
                numel % _ELEMS == 0,
                _BLOCK,
                _UNROLL,
                num_warps=_NUM_WARPS,
            )
        elif numel >= _AUTOTUNE_MIN_ELEMS:
            _cheb_t_flat_scalar_kernel_tuned[
                lambda meta: (
                    (numel + meta["BLOCK"] * meta["UNROLL"] - 1)
                    // (meta["BLOCK"] * meta["UNROLL"]),
                )
            ](x, nptr, out, numel, n_host, n_mode)
        else:
            # Launch-bound shapes: a one-tile instance keeps the compiled
            # kernel (registers/code size) minimal, which round 7 measured as
            # the dominant per-call cost below the autotune threshold.
            _cheb_t_flat_scalar_kernel[((numel + _TINY_BLOCK - 1) // _TINY_BLOCK,)](
                x,
                nptr,
                out,
                numel,
                n_host,
                n_mode,
                numel % _TINY_BLOCK == 0,
                _TINY_BLOCK,
                1,
                num_warps=_NUM_WARPS,
            )
        return out

    x_strides = _broadcast_strides(x, out_shape)
    if is_tensor_n:
        n_strides = _broadcast_strides(n, out_shape)
        n_ptr = n
    else:
        n_strides = [0] * len(out_shape)
        n_ptr = x
    groups = _groups(out_shape, x_strides, n_strides)
    if len(groups) > _MAX_GROUPS:
        groups = groups[: _MAX_GROUPS - 1] + [groups[-1]]
    dims = [1] * _MAX_GROUPS
    xs = [0] * _MAX_GROUPS
    ns = [0] * _MAX_GROUPS
    for i, (size, gx, gn) in enumerate(groups):
        dims[i] = size
        xs[i] = gx
        ns[i] = gn

    _cheb_t_strided_kernel[(triton.cdiv(numel, _BLOCK),)](
        x,
        n_ptr,
        out,
        numel,
        n_host,
        dims[0],
        dims[1],
        dims[2],
        dims[3],
        dims[4],
        dims[5],
        dims[6],
        dims[7],
        xs[0],
        xs[1],
        xs[2],
        xs[3],
        xs[4],
        xs[5],
        xs[6],
        xs[7],
        ns[0],
        ns[1],
        ns[2],
        ns[3],
        ns[4],
        ns[5],
        ns[6],
        ns[7],
        N_MODE=n_mode,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
    return out
