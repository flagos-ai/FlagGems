"""In-place elementwise greater-than: aten::greater_ (Tensor and Scalar overloads).

Semantics reproduced (see Definition):
  * writes 0/1 into ``self`` **in self's dtype**, returns the same object/storage,
  * ``other`` may be a broadcastable tensor, a 0-dim tensor or a Python scalar,
  * the compare is evaluated at ``self.dtype`` (in-place op -> TensorIterator casts
    ``other`` down to ``self.dtype`` before comparing),
  * non-broadcastable shapes raise RuntimeError before anything is written,
  * numel == 0 returns immediately (no launch).

Layout strategy (metadata only, no framework compute, no copies):
  * equal shape + both contiguous  -> 1-D flat kernel (the timed path),
  * otherwise a broadcast/strided 2-D kernel: dims are filtered, permuted so the
    smallest ``self`` stride is innermost, and adjacent dims are merged so the
    launch is fully coalesced on the innermost axis,
  * the destination is always ``self``'s own storage, written through its real
    strides, so no allocation happens at all.
"""

import logging
import math

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_FLAT_BLOCK = 1024
_FLAT_WARPS = 4
_MAX_LEAD = 7
_I32_MAX = 2147483647

_INT_LIMITS = {
    torch.int8: (-128, 127),
    torch.uint8: (0, 255),
    torch.int16: (-32768, 32767),
    torch.int32: (-2147483648, 2147483647),
    torch.int64: (-(2**63), 2**63 - 1),
}

_STRIDED_CACHE = {}
_STRIDED_CACHE_MAX = 256

# Compiled flat kernels, keyed by (device, dtype of self, dtype of other, numel).
# The numel is part of the key because Triton specialises integer args on
# "== 1" and "divisible by 16"; keeping the exact numel guarantees the cached
# binary is the one compiled for this specialisation class.
# The value is the compiled kernel's bound runner (grid already fixed), so the
# timed path performs no argument binding / cache-key work at all.
_FLAT_KERNELS = {}
_FLAT_KERNEL_MAX = 512


# --------------------------------------------------------------------------- #
# kernels
# --------------------------------------------------------------------------- #
@triton.jit
def _gt_flat(a_ptr, b_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask).to(a.dtype)
    tl.store(a_ptr + offs, tl.where(a > b, 1, 0).to(a.dtype), mask=mask)


@triton.jit(do_not_specialize=["val"])
def _gt_flat_scalar(a_ptr, val, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask)
    b = val.to(a.dtype)
    tl.store(a_ptr + offs, tl.where(a > b, 1, 0).to(a.dtype), mask=mask)


@triton.jit
def _gt_strided(
    a_ptr,
    b_ptr,
    L,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    x0,
    x1,
    x2,
    x3,
    x4,
    x5,
    x6,
    y0,
    y1,
    y2,
    y3,
    y4,
    y5,
    y6,
    sal,
    sbl,
    ND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    oa = tl.zeros((), dtype=tl.int64)
    ob = tl.zeros((), dtype=tl.int64)
    if ND > 0:
        q = r % d0
        r = r // d0
        oa += q.to(tl.int64) * x0
        ob += q.to(tl.int64) * y0
    if ND > 1:
        q = r % d1
        r = r // d1
        oa += q.to(tl.int64) * x1
        ob += q.to(tl.int64) * y1
    if ND > 2:
        q = r % d2
        r = r // d2
        oa += q.to(tl.int64) * x2
        ob += q.to(tl.int64) * y2
    if ND > 3:
        q = r % d3
        r = r // d3
        oa += q.to(tl.int64) * x3
        ob += q.to(tl.int64) * y3
    if ND > 4:
        q = r % d4
        r = r // d4
        oa += q.to(tl.int64) * x4
        ob += q.to(tl.int64) * y4
    if ND > 5:
        q = r % d5
        r = r // d5
        oa += q.to(tl.int64) * x5
        ob += q.to(tl.int64) * y5
    if ND > 6:
        q = r % d6
        oa += q.to(tl.int64) * x6
        ob += q.to(tl.int64) * y6

    pos = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = pos < L
    ap = a_ptr + oa + pos * sal
    bp = b_ptr + ob + pos * sbl
    a = tl.load(ap, mask=mask)
    b = tl.load(bp, mask=mask).to(a.dtype)
    tl.store(ap, tl.where(a > b, 1, 0).to(a.dtype), mask=mask)


@triton.jit(do_not_specialize=["val"])
def _gt_strided_scalar(
    a_ptr,
    val,
    L,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    x0,
    x1,
    x2,
    x3,
    x4,
    x5,
    x6,
    sal,
    ND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    oa = tl.zeros((), dtype=tl.int64)
    if ND > 0:
        q = r % d0
        r = r // d0
        oa += q.to(tl.int64) * x0
    if ND > 1:
        q = r % d1
        r = r // d1
        oa += q.to(tl.int64) * x1
    if ND > 2:
        q = r % d2
        r = r // d2
        oa += q.to(tl.int64) * x2
    if ND > 3:
        q = r % d3
        r = r // d3
        oa += q.to(tl.int64) * x3
    if ND > 4:
        q = r % d4
        r = r // d4
        oa += q.to(tl.int64) * x4
    if ND > 5:
        q = r % d5
        r = r // d5
        oa += q.to(tl.int64) * x5
    if ND > 6:
        q = r % d6
        oa += q.to(tl.int64) * x6

    pos = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = pos < L
    ap = a_ptr + oa + pos * sal
    a = tl.load(ap, mask=mask)
    b = val.to(a.dtype)
    tl.store(ap, tl.where(a > b, 1, 0).to(a.dtype), mask=mask)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _cdiv(x, y):
    return (x + y - 1) // y


def _byte_view(t):
    """bool tensors are compared through an int8 alias (identical 0/1 bytes)."""
    if t.dtype == torch.bool:
        try:
            return t.view(torch.int8)
        except RuntimeError:
            return t
    return t


def _bcast_error(a, b):
    try:
        shape = list(torch.broadcast_shapes(a.shape, b.shape))
    except Exception:  # noqa: BLE001
        shape = None
    if shape is None:
        return RuntimeError(
            "output with shape %s doesn't match the broadcast shape" % (list(a.shape),)
        )
    return RuntimeError(
        "output with shape %s doesn't match the broadcast shape %s"
        % (list(a.shape), shape)
    )


def _dims_of(a, b):
    """(size, stride_a, stride_b) for every self dim of size > 1.

    Validates that the broadcast result equals self.shape (an in-place op may not
    expand self) and raises RuntimeError otherwise.
    """
    ash = a.shape
    bsh = b.shape
    na = len(ash)
    nb = len(bsh)
    if nb > na:
        raise _bcast_error(a, b)
    ast = a.stride()
    bst = b.stride()
    dims = []
    for i in range(na):
        size = ash[i]
        j = i - (na - nb)
        if j < 0:
            sz_b = 1
            st_b = 0
        else:
            sz_b = bsh[j]
            st_b = bst[j] if sz_b != 1 else 0
        if sz_b == size:
            if size == 1:
                continue
        elif sz_b == 1:
            st_b = 0
        else:
            raise _bcast_error(a, b)
        dims.append((size, ast[i], st_b))
    return dims


def _merge(dims):
    out = list(dims)
    i = 0
    while i < len(out) - 1:
        s0, a0, b0 = out[i]
        s1, a1, b1 = out[i + 1]
        if a0 == a1 * s1 and b0 == b1 * s1:
            out[i : i + 2] = [(s0 * s1, a1, b1)]
            if i > 0:
                i -= 1
        else:
            i += 1
    return out


def _plan(a, b):
    """(L, R, leading, sal, sbl) or None for an empty tensor."""
    dims = _dims_of(a, b)
    n = a.numel()
    if n == 0:
        return None
    dims.sort(key=lambda d: d[1])
    inner = dims[0]
    rest = dims[1:]
    rest.sort(key=lambda d: -d[1])
    merged = _merge(rest + [inner])
    lead = merged[:-1]
    last = merged[-1]
    rows = 1
    for d in lead:
        rows *= d[0]
    return (last[0], rows, lead, last[1], last[2])


def _block_for(length, cap):
    if length >= cap:
        return cap
    blk = 32
    while blk < length:
        blk <<= 1
    return blk if blk < cap else cap


def _warps_for(block):
    if block >= 512:
        return 4
    if block >= 256:
        return 2
    return 1


def _pad7(seq):
    out = list(seq)
    while len(out) < _MAX_LEAD:
        out.append(0)
    return out


def _launch_strided(a, b, plan):
    L, rows, lead, sal, sbl = plan
    block = _block_for(L, _FLAT_BLOCK)
    sizes = _pad7([d[0] for d in lead])
    sas = _pad7([d[1] for d in lead])
    sbs = _pad7([d[2] for d in lead])
    _gt_strided[(rows, _cdiv(L, block))](
        a,
        b,
        L,
        *sizes,
        *sas,
        *sbs,
        sal,
        sbl,
        ND=len(lead),
        BLOCK=block,
        num_warps=_warps_for(block),
    )


def _launch_strided_scalar(a, val, plan):
    L, rows, lead, sal, _sbl = plan
    block = _block_for(L, _FLAT_BLOCK)
    sizes = _pad7([d[0] for d in lead])
    sas = _pad7([d[1] for d in lead])
    _gt_strided_scalar[(rows, _cdiv(L, block))](
        a,
        val,
        L,
        *sizes,
        *sas,
        sal,
        ND=len(lead),
        BLOCK=block,
        num_warps=_warps_for(block),
    )


def _peel(a, b):
    """Ranks above 8 are peeled in Python (never hit in practice, always correct)."""
    n0 = a.shape[0]
    same_rank = b.dim() == a.dim()
    for i in range(n0):
        ai = a.select(0, i)
        if same_rank:
            if b.shape[0] == n0:
                bi = b.select(0, i)
            elif b.shape[0] == 1:
                bi = b.squeeze(0)
            else:  # pragma: no cover - validated earlier
                raise _bcast_error(a, b)
        else:
            bi = b
        _run_tensor(ai, bi)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def _launch_flat(a, b, n):
    """Launch the flat kernel through its already-compiled bound runner.

    The first call for a given (device, dtype, dtype, numel) goes through
    Triton's JIT binding once; afterwards only the compiled kernel's runner is
    invoked, which removes the per-call argument binding, specialisation and
    cache-key work from the timed path.

    Note: this backend's C launcher expects one positional slot per declared
    kernel parameter *including* constexpr parameters, so ``BLOCK`` is passed
    along with the runtime arguments (the launcher ignores its value).
    """
    key = (a.device, a.dtype, b.dtype, n)
    runner = _FLAT_KERNELS.get(key)
    if runner is not None:
        runner(a, b, n, _FLAT_BLOCK)
        return
    grid = ((n + _FLAT_BLOCK - 1) // _FLAT_BLOCK,)
    kernel = _gt_flat[grid](a, b, n, BLOCK=_FLAT_BLOCK, num_warps=_FLAT_WARPS)
    if kernel is not None and len(_FLAT_KERNELS) < _FLAT_KERNEL_MAX:
        if not hasattr(kernel, "run"):  # pragma: no cover - unexpected future API
            return
        _FLAT_KERNELS[key] = kernel[(grid[0], 1, 1)]


def _run_tensor(a, b):
    n = a.numel()
    if n == 0:
        _dims_of(a, b)  # still validate broadcast before returning
        return
    if n <= _I32_MAX and a.dim() <= 8:
        if a.is_contiguous() and b.is_contiguous() and a.shape == b.shape:
            if a.dtype == torch.bool or b.dtype == torch.bool:
                a = _byte_view(a)
                b = _byte_view(b)
            _launch_flat(a, b, n)
            return
        key = (a.shape, a.stride(), b.shape, b.stride())
        plan = _STRIDED_CACHE.get(key)
        if plan is None:
            plan = _plan(a, b)
            if len(_STRIDED_CACHE) < _STRIDED_CACHE_MAX:
                _STRIDED_CACHE[key] = plan
        if plan is None:
            return
        if len(plan[2]) > _MAX_LEAD:
            _peel(a, b)
            return
        _launch_strided(_byte_view(a), _byte_view(b), plan)
        return
    if a.dim() > 8:
        _peel(a, b)
        return
    # oversized (numel > 2**31): strided kernel keeps int64 index arithmetic
    plan = _plan(a, b)
    if plan is None:
        return
    if len(plan[2]) > _MAX_LEAD:
        _peel(a, b)
        return
    _launch_strided(_byte_view(a), _byte_view(b), plan)


def _scalar_threshold(a_dtype, v):
    """Reproduce torch's scalar handling as an exact integer threshold.

    ``self`` holds only 0/1 (bool) or integers, so ``self > v`` equals an integer
    compare against a clamped threshold.  Torch keeps the scalar's numeric value
    for a bool/integer operand (``True > 0.5`` and ``True > -3`` are evaluated
    numerically, not after a bool cast), and a float scalar behaves like its floor
    for an integer operand.  Clamping stops the in-kernel cast from wrapping for
    out-of-range scalars; NaN compares false against everything.
    """
    if a_dtype == torch.bool:
        lo, hi = 0, 1
        if isinstance(v, float):
            if v != v:
                return hi
            v = math.floor(v)
        # bool is compared through an int8 alias, so -1 (always true) is in range
        return hi if v > hi else (lo - 1 if v < lo else v)
    limits = _INT_LIMITS.get(a_dtype)
    if limits is None:
        return v  # floating point self keeps the value and casts in the kernel
    lo, hi = limits
    if isinstance(v, float):
        if v != v:
            return hi
        v = math.floor(v)
    return hi if v > hi else (lo if v < lo else v)


def _run_scalar(a, v):
    v = _scalar_threshold(a.dtype, v)
    target = _byte_view(a)
    n = a.numel()
    if n == 0:
        return
    if n <= _I32_MAX and a.dim() <= 8:
        if a.is_contiguous():
            _gt_flat_scalar[(_cdiv(n, _FLAT_BLOCK),)](
                target, v, n, BLOCK=_FLAT_BLOCK, num_warps=_FLAT_WARPS
            )
            return
        key = (a.shape, a.stride(), "s")
        plan = _STRIDED_CACHE.get(key)
        if plan is None:
            plan = _scalar_plan(a)
            if len(_STRIDED_CACHE) < _STRIDED_CACHE_MAX:
                _STRIDED_CACHE[key] = plan
        if plan is None:
            return
        if len(plan[2]) > _MAX_LEAD:
            _peel_scalar(a, v)
            return
        _launch_strided_scalar(target, v, plan)
        return
    if a.dim() > 8:
        _peel_scalar(a, v)
        return
    plan = _scalar_plan(a)
    if plan is None:
        return
    if len(plan[2]) > _MAX_LEAD:
        _peel_scalar(a, v)
        return
    _launch_strided_scalar(target, v, plan)


def _scalar_plan(a):
    dims = [(sz, st, 0) for sz, st in zip(a.shape, a.stride()) if sz > 1]
    if a.numel() == 0:
        return None
    dims.sort(key=lambda d: d[1])
    inner = dims[0]
    rest = dims[1:]
    rest.sort(key=lambda d: -d[1])
    merged = _merge(rest + [inner])
    lead = merged[:-1]
    last = merged[-1]
    rows = 1
    for d in lead:
        rows *= d[0]
    return (last[0], rows, lead, last[1], 0)


def _peel_scalar(a, v):
    for i in range(a.shape[0]):
        _run_scalar(a.select(0, i), v)


def greater_(self, other):
    logger.debug("GEMS_METAX GREATER_INPLACE")
    # Hot path: equal-shape contiguous tensor operands (the timed path).  Kept
    # inline, with the runner looked up from metadata only, so a repeated call
    # does no JIT binding and no allocation at all.
    if type(other) is torch.Tensor:
        n = self.numel()
        if (
            n
            and n <= _I32_MAX
            and self.is_contiguous()
            and other.is_contiguous()
            and self.shape == other.shape
        ):
            runner = _FLAT_KERNELS.get((self.device, self.dtype, other.dtype, n))
            if runner is not None:
                if self.dtype == torch.bool or other.dtype == torch.bool:
                    runner(_byte_view(self), _byte_view(other), n, _FLAT_BLOCK)
                else:
                    runner(self, other, n, _FLAT_BLOCK)
                return self
        _run_tensor(self, other)
        return self
    if isinstance(other, torch.Tensor):  # tensor subclass
        _run_tensor(self, other)
        return self
    if not isinstance(other, (int, float, bool)):
        other = float(other)
    _run_scalar(self, other)
    return self
