"""Special Chebyshev polynomial of the first kind, written into `out`.

Reference semantics (settled by probing the target reference):
  * the degree n is truncated toward zero to an integer k,
  * k < 0 -> 0.0, k == 0 -> 1.0, k == 1 -> x,
  * k >= 2 -> T_k(x) = 2*x*T_{k-1}(x) - T_{k-2}(x), valid for every real x, so
    |x| > 1 continues analytically instead of producing NaN,
  * arithmetic runs in float32 (float64 when the result dtype is float64) and
    only the store is cast to the output dtype.

The host side keeps a small plan cache: for repeated calls with the same tensor
metadata it skips dtype promotion / broadcast analysis / Triton's per-launch
binder and goes straight to the precompiled launcher.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- device math


@triton.jit
def _cheb_core(xf, d, dmax):
    """T_d(x) for integer degrees held in `d`; lanes with d < 0 give 0.0."""
    neg = d < 0
    d = tl.maximum(d, 0)
    zero = xf * 0.0
    one = zero + 1.0
    p0 = one
    p1 = xf
    cur = tl.where(d == 1, p1, p0)
    k = 2
    while k <= dmax:
        p2 = 2.0 * xf * p1 - p0
        p0 = p1
        p1 = p2
        cur = tl.where(d == k, p2, cur)
        k += 1
    return tl.where(neg, zero, cur)


# ------------------------------------------------------------- flat kernel
# XM: 0 = contiguous x with numel == N, 1 = single-element x, 2 = python scalar
# NM: 0 = contiguous n with numel == N, 1 = single-element n, 2 = python scalar
@triton.jit
def _cheb_flat_kernel(
    x_ptr,
    n_ptr,
    out_ptr,
    N,
    DVAL,
    XVAL,
    XM: tl.constexpr,
    NM: tl.constexpr,
    F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    if XM == 0:
        x = tl.load(x_ptr + offs, mask=mask, other=0)
    elif XM == 1:
        x = tl.load(x_ptr)
    else:
        x = XVAL
    if F64:
        xf = x.to(tl.float64)
    else:
        xf = x.to(tl.float32)

    if NM == 0:
        d = tl.load(n_ptr + offs, mask=mask, other=0).to(tl.int32)
        dmax = tl.max(d, axis=0)
    elif NM == 1:
        d = tl.load(n_ptr).to(tl.int32)
        dmax = d
    else:
        d = DVAL
        dmax = d

    res = _cheb_core(xf, d, dmax)
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


# Bounded configuration search for the streaming regime only. Mid-size inputs
# keep the static mapping in _launch_params, so this cannot slow the
# launch-bound workloads down, and no SM-count / clock-derived constant is used.
_AUTO_MIN_ELEM = 1 << 24
_cheb_flat_auto = triton.autotune(
    configs=[
        triton.Config({"BLOCK": 1024}, num_warps=4),
        triton.Config({"BLOCK": 1024}, num_warps=8),
        triton.Config({"BLOCK": 2048}, num_warps=4),
        triton.Config({"BLOCK": 2048}, num_warps=8),
        triton.Config({"BLOCK": 4096}, num_warps=4),
        triton.Config({"BLOCK": 4096}, num_warps=8),
    ],
    key=["N"],
)(_cheb_flat_kernel)


# --------------------------------------------------- general (strided) kernel
@triton.jit
def _cheb_bcast_kernel(
    x_ptr,
    n_ptr,
    out_ptr,
    N,
    DVAL,
    XVAL,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    xs5,
    ns0,
    ns1,
    ns2,
    ns3,
    ns4,
    ns5,
    os0,
    os1,
    os2,
    os3,
    os4,
    os5,
    XM: tl.constexpr,
    NM: tl.constexpr,
    OM: tl.constexpr,
    F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    rem = offs
    c5 = rem % d5
    rem = rem // d5
    c4 = rem % d4
    rem = rem // d4
    c3 = rem % d3
    rem = rem // d3
    c2 = rem % d2
    rem = rem // d2
    c1 = rem % d1
    c0 = rem // d1

    if XM == 3:
        xi = c5 * xs5 + c4 * xs4 + c3 * xs3 + c2 * xs2 + c1 * xs1 + c0 * xs0
        x = tl.load(x_ptr + xi, mask=mask, other=0)
    elif XM == 0:
        x = tl.load(x_ptr + offs, mask=mask, other=0)
    elif XM == 1:
        x = tl.load(x_ptr)
    else:
        x = XVAL
    if F64:
        xf = x.to(tl.float64)
    else:
        xf = x.to(tl.float32)

    if NM == 3:
        ni = c5 * ns5 + c4 * ns4 + c3 * ns3 + c2 * ns2 + c1 * ns1 + c0 * ns0
        d = tl.load(n_ptr + ni, mask=mask, other=0).to(tl.int32)
        dmax = tl.max(d, axis=0)
    elif NM == 0:
        d = tl.load(n_ptr + offs, mask=mask, other=0).to(tl.int32)
        dmax = tl.max(d, axis=0)
    elif NM == 1:
        d = tl.load(n_ptr).to(tl.int32)
        dmax = d
    else:
        d = DVAL
        dmax = d

    res = _cheb_core(xf, d, dmax)
    if OM == 0:
        oi = offs
    else:
        oi = c5 * os5 + c4 * os4 + c3 * os3 + c2 * os2 + c1 * os1 + c0 * os0
    tl.store(out_ptr + oi, res.to(out_ptr.dtype.element_ty), mask=mask)


# ------------------------------------------------------------------- wrapper

_PAD = 6

_CAST_NAME = {
    torch.int8: "Char",
    torch.uint8: "Byte",
    torch.int16: "Short",
    torch.int32: "Int",
    torch.int64: "Long",
    torch.bool: "Bool",
}

# metadata -> (precompiled launcher, numel)
_PLANS = {}
_RUNNER_ERROR = ""


def _trunc_int(v):
    """Truncate a python scalar degree toward zero, saturated to int32."""
    i = int(v)
    if i > 2147483647:
        i = 2147483647
    elif i < -2147483648:
        i = -2147483648
    return i


def _pad_strides(t, out_shape):
    """Zero-copy expanded view strides, right-padded to _PAD entries."""
    if t.numel() == 1:
        return [0] * _PAD
    view = t.expand(out_shape) if tuple(t.shape) != tuple(out_shape) else t
    st = list(view.stride())
    if len(st) > _PAD:
        raise RuntimeError(
            "chebyshev_polynomial_t: broadcast rank above %d is unsupported" % _PAD
        )
    return [0] * (_PAD - len(st)) + st


def _launch_params(n_elem):
    if n_elem <= 1024:
        return 128, 1
    if n_elem <= 1 << 15:
        return 512, 4
    if n_elem < 1 << 19:
        return 1024, 4
    return 2048, 4


def _make_plan(fn, grid, args, tail, kwargs):
    """Build a direct launcher for an already compiled kernel (best effort).

    `args` are the runtime arguments in signature order, `tail` the trailing
    constexpr values (the launcher's C side parses but ignores them), `kwargs`
    the warmup options. Returns a reusable launch tuple, or None when this
    build's private launch layout rejects the call (then the normal Triton path
    is used). Registered launch hooks are captured and passed through, so any
    launch instrumentation still observes every launch.
    """
    global _RUNNER_ERROR
    try:
        import triton.knobs as _knobs
        from triton.runtime import driver as _driver

        ck = fn.warmup(*args, grid=grid, **kwargs)
        if hasattr(ck, "result"):
            ck = ck.result()
        launcher = ck.run
        func = ck.function
        packed = ck.packed_metadata
        get_stream = _driver.active.get_current_stream
        dev = _driver.active.get_current_device()
        enter = _knobs.runtime.launch_enter_hook
        exit_ = _knobs.runtime.launch_exit_hook
        full = list(args) + list(tail)
        if enter is None:
            lm = None
        else:
            lm = ck.launch_metadata(grid, get_stream(dev), *full)
        # one validating launch: proves the layout and is numerically idempotent
        launcher(grid[0], 1, 1, get_stream(dev), func, packed, lm, enter, exit_, *full)
        return (launcher, func, packed, get_stream, dev, lm, enter, exit_)
    except Exception as exc:  # noqa: BLE001 - fall back to the normal launcher
        _RUNNER_ERROR = type(exc).__name__ + ": " + str(exc)[:400]
        return None


def special_chebyshev_polynomial_t_out(x, n, *, out=None):
    logger.debug("GEMS_METAX SPECIAL_CHEBYSHEV_POLYNOMIAL_T_OUT")
    # ---- repeated-call fast path: identical metadata, contiguous, flat ----
    if out is not None and x.__class__ is torch.Tensor:
        if n.__class__ is torch.Tensor:
            try:
                plan = _PLANS.get(
                    (0, x.dtype, x.shape, n.dtype, n.shape, out.dtype, out.shape)
                )
            except TypeError:
                plan = None
            if (
                plan is not None
                and out.is_contiguous()
                and x.is_contiguous()
                and n.is_contiguous()
            ):
                try:
                    # plan = (launcher, func, packed, get_stream, dev, lm,
                    #         enter, exit, grid, kernel_args)
                    plan[0](
                        plan[8],
                        1,
                        1,
                        plan[3](plan[4]),
                        plan[1],
                        plan[2],
                        plan[5],
                        plan[6],
                        plan[7],
                        x,
                        n,
                        out,
                        *plan[9],
                    )
                    return out
                except Exception:
                    pass
        else:
            try:
                plan = _PLANS.get((1, x.dtype, x.shape, n, out.dtype, out.shape))
            except TypeError:
                plan = None
            if plan is not None and out.is_contiguous() and x.is_contiguous():
                try:
                    # scalar degree: its pointer slot is never dereferenced
                    plan[0](
                        plan[8],
                        1,
                        1,
                        plan[3](plan[4]),
                        plan[1],
                        plan[2],
                        plan[5],
                        plan[6],
                        plan[7],
                        x,
                        out,
                        out,
                        *plan[9],
                    )
                    return out
                except Exception:
                    pass
    return _run_general(x, n, out)


def _run_general(x, n, out):
    x_is_t = isinstance(x, torch.Tensor)
    n_is_t = isinstance(n, torch.Tensor)
    out_is_t = out is not None

    # ---- result dtype (python numbers do not promote the tensor side) ----
    if x_is_t:
        xdt = x.dtype
    else:
        xdt = torch.float64 if isinstance(x, float) else torch.int64
    if n_is_t:
        ndt = n.dtype
    else:
        ndt = torch.float64 if isinstance(n, float) else torch.int64
    x_acc = xdt if (x_is_t and xdt.is_floating_point) else torch.get_default_dtype()
    n_acc = ndt if (n_is_t and ndt.is_floating_point) else torch.get_default_dtype()
    if x_is_t and n_is_t:
        res_dtype = torch.promote_types(x_acc, n_acc)
    elif x_is_t:
        res_dtype = x_acc
    elif n_is_t:
        res_dtype = n_acc
    else:
        res_dtype = torch.get_default_dtype()

    # ---- broadcast output shape (metadata only) ----
    if x_is_t and n_is_t:
        xs_, ns_ = x.shape, n.shape
        out_shape = xs_ if xs_ == ns_ else torch.broadcast_shapes(xs_, ns_)
    elif x_is_t:
        out_shape = x.shape
    elif n_is_t:
        out_shape = n.shape
    else:
        out_shape = torch.Size(())

    n_elem = 1
    for s in out_shape:
        n_elem *= s

    # ---- output buffer ----
    if out is None:
        dev = x.device if x_is_t else n.device
        out = torch.empty(out_shape, dtype=res_dtype, device=dev)
        out_mode = 0
    else:
        if not out.is_floating_point():
            raise RuntimeError(
                "result type Float can't be cast to the desired output type "
                + _CAST_NAME.get(out.dtype, "Int")
            )
        if out.shape != out_shape:
            out.resize_(out_shape)
        out_mode = 0 if out.is_contiguous() else 3

    # ---- operand modes ----
    if x_is_t:
        if x.numel() == 1:
            xs_mode = 1
        elif tuple(x.shape) == tuple(out_shape) and x.is_contiguous():
            xs_mode = 0
        else:
            xs_mode = 3
    else:
        xs_mode = 2

    if n_is_t:
        if n.numel() == 1:
            ns_mode = 1
        elif tuple(n.shape) == tuple(out_shape) and n.is_contiguous():
            ns_mode = 0
        else:
            ns_mode = 3
    else:
        ns_mode = 2

    f64 = res_dtype == torch.float64
    block, warps = _launch_params(n_elem)
    grid = ((n_elem + block - 1) // block,)

    x_arg = x if x_is_t else out
    n_arg = n if n_is_t else out
    xval = 0.0 if x_is_t else float(x)
    dval = 0 if n_is_t else _trunc_int(n)

    flat = xs_mode != 3 and ns_mode != 3 and out_mode == 0

    if flat:
        if n_elem >= _AUTO_MIN_ELEM:
            # streaming regime: let the bounded search pick the geometry
            _cheb_flat_auto[
                lambda meta: ((n_elem + meta["BLOCK"] - 1) // meta["BLOCK"],)
            ](
                x_arg,
                n_arg,
                out,
                n_elem,
                dval,
                xval,
                XM=xs_mode,
                NM=ns_mode,
                F64=f64,
            )
        else:
            _cheb_flat_kernel[grid](
                x_arg,
                n_arg,
                out,
                n_elem,
                dval,
                xval,
                XM=xs_mode,
                NM=ns_mode,
                F64=f64,
                BLOCK=block,
                num_warps=warps,
            )
    else:
        xs_str = _pad_strides(x, out_shape)
        if xs_mode != 3:
            xs_str = [0] * _PAD
        ns_str = _pad_strides(n, out_shape)
        if ns_mode != 3:
            ns_str = [0] * _PAD
        os_str = _pad_strides(out, out_shape)
        if out_mode != 3:
            os_str = [0] * _PAD
        oshape = [1] * (_PAD - len(out_shape)) + list(out_shape)
        _cheb_bcast_kernel[grid](
            x_arg,
            n_arg,
            out,
            n_elem,
            dval,
            xval,
            *oshape,
            *xs_str,
            *ns_str,
            *os_str,
            XM=xs_mode,
            NM=ns_mode,
            OM=out_mode,
            F64=f64,
            BLOCK=block,
            num_warps=warps,
        )

    # ---- memoize a direct launcher when the flat configuration repeats ----
    if flat and x_is_t and out_is_t and n_elem < _AUTO_MIN_ELEM:
        tail = (xs_mode, ns_mode, f64, block)
        plan = _make_plan(
            _cheb_flat_kernel,
            grid,
            (x_arg, n_arg, out, n_elem, dval, xval),
            tail,
            dict(XM=xs_mode, NM=ns_mode, F64=f64, BLOCK=block, num_warps=warps),
        )
        if plan is not None:
            if n_is_t:
                key = (0, x.dtype, x.shape, n.dtype, n.shape, out.dtype, out.shape)
            else:
                key = (1, x.dtype, x.shape, n, out.dtype, out.shape)
            _PLANS[key] = (
                plan[0],
                plan[1],
                plan[2],
                plan[3],
                plan[4],
                plan[5],
                plan[6],
                plan[7],
                grid[0],
                (n_elem, dval, xval) + tail,
            )
    return out
