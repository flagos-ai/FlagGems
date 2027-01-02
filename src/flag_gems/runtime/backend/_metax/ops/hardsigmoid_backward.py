"""hardsigmoid_backward as a self-contained Triton operator.

out[i] = (self[i] > -3 && self[i] < 3) ? grad_output[i] * (1/6) : 0
over the broadcast shape of the two inputs, out-of-place.

The dominant cost of this operator is DRAM streaming (2 reads + 1 write), which
the kernel already saturates; for small tensors the per-call launch/dispatch
cost dominates instead, so the contiguous same-shape path keeps a per-key cache
of the compiled Triton kernel launcher and skips JIT argument binding.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_MAX_DIMS = 8
_BLOCK = 1024
_WARPS = 4
_LAUNCH_CACHE = {}
_FLOAT_DTYPES = frozenset((torch.float16, torch.bfloat16, torch.float32, torch.float64))
_INT64_MIN = 1 << 31


@triton.jit
def _hsb_core(g, s, FP64: tl.constexpr):
    if FP64:
        gc = g.to(tl.float64)
        sc = s.to(tl.float64)
        res = tl.where((sc > -3.0) & (sc < 3.0), gc * 0.16666667163372039794921875, 0.0)
    else:
        gc = g.to(tl.float32)
        sc = s.to(tl.float32)
        res = tl.where((sc > -3.0) & (sc < 3.0), gc * 0.16666667, 0.0)
    return res


@triton.jit
def _hsb_flat(
    g_ptr, s_ptr, o_ptr, n, BLOCK: tl.constexpr, FP64: tl.constexpr, INT64: tl.constexpr
):
    pid = tl.program_id(0)
    if INT64:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(g_ptr + offs, mask=m, other=0.0)
    s = tl.load(s_ptr + offs, mask=m, other=0.0)
    res = _hsb_core(g, s, FP64)
    tl.store(o_ptr + offs, res.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _hsb_strided(
    g_ptr,
    s_ptr,
    o_ptr,
    C,
    g_cl,
    s_cl,
    g_s1,
    g_s2,
    g_s3,
    g_s4,
    g_s5,
    g_s6,
    g_s7,
    s_s1,
    s_s2,
    s_s3,
    s_s4,
    s_s5,
    s_s6,
    s_s7,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
    FP64: tl.constexpr,
):
    pid_r = tl.program_id(0)
    r = pid_r
    go = 0
    so = 0
    if NDIM >= 2:
        q = r % d1
        r = r // d1
        go += q * g_s1
        so += q * s_s1
    if NDIM >= 3:
        q = r % d2
        r = r // d2
        go += q * g_s2
        so += q * s_s2
    if NDIM >= 4:
        q = r % d3
        r = r // d3
        go += q * g_s3
        so += q * s_s3
    if NDIM >= 5:
        q = r % d4
        r = r // d4
        go += q * g_s4
        so += q * s_s4
    if NDIM >= 6:
        q = r % d5
        r = r // d5
        go += q * g_s5
        so += q * s_s5
    if NDIM >= 7:
        q = r % d6
        r = r // d6
        go += q * g_s6
        so += q * s_s6
    if NDIM >= 8:
        q = r % d7
        r = r // d7
        go += q * g_s7
        so += q * s_s7

    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cols < C
    g = tl.load(g_ptr + go + cols * g_cl, mask=m, other=0.0)
    s = tl.load(s_ptr + so + cols * s_cl, mask=m, other=0.0)
    res = _hsb_core(g, s, FP64)
    tl.store(o_ptr + pid_r * C + cols, res.to(o_ptr.dtype.element_ty), mask=m)


def _aligned_strides(t, ndim):
    """Right-aligned stride list of length ndim, 0 for broadcast / missing dims."""
    pad = ndim - t.dim()
    out = [0] * pad
    for i in range(t.dim()):
        if t.shape[i] == 1:
            out.append(0)
        else:
            out.append(t.stride(i))
    return out


def _build_launcher(key, g, s, out, n):
    """Compile (once per key) and cache the direct launcher of the flat kernel."""
    block = _BLOCK
    fp64 = g.dtype == torch.float64
    int64 = n >= _INT64_MIN
    gx = (n + block - 1) // block
    handle = _hsb_flat[(gx,)](g, s, out, n, block, fp64, int64, num_warps=_WARPS)
    runner = None
    if handle is not None and hasattr(handle, "__getitem__"):
        try:
            runner = handle[(gx, 1, 1)]
        except Exception:
            runner = None
    entry = (runner, block, fp64, int64, gx)
    _LAUNCH_CACHE[key] = entry
    return entry


def _run_general(g, s):
    out_shape = torch.broadcast_shapes(g.shape, s.shape)
    out_dtype = torch.promote_types(g.dtype, s.dtype)
    out = torch.empty(out_shape, dtype=out_dtype, device=g.device)

    n = 1
    for d in out_shape:
        n *= int(d)
    if n == 0:
        return out

    ndim = len(out_shape)
    fp64 = (g.dtype == torch.float64) or (s.dtype == torch.float64)

    if (
        ndim <= _MAX_DIMS
        and g.shape == out_shape
        and s.shape == out_shape
        and g.is_contiguous()
        and s.is_contiguous()
    ):
        block = _BLOCK
        grid = ((n + block - 1) // block,)
        _hsb_flat[grid](g, s, out, n, block, fp64, n >= _INT64_MIN, num_warps=_WARPS)
        return out

    if ndim > _MAX_DIMS:
        raise RuntimeError("hardsigmoid_backward: too many dimensions")

    gst = _aligned_strides(g, ndim)
    sst = _aligned_strides(s, ndim)
    C = int(out_shape[-1])
    R = n // C
    row_dims = [
        int(out_shape[ndim - 1 - k]) if ndim - 1 - k >= 0 else 1 for k in range(1, 8)
    ]
    row_g = [int(gst[ndim - 1 - k]) if ndim - 1 - k >= 0 else 0 for k in range(1, 8)]
    row_s = [int(sst[ndim - 1 - k]) if ndim - 1 - k >= 0 else 0 for k in range(1, 8)]
    g_cl = int(gst[-1])
    s_cl = int(sst[-1])

    block = _BLOCK
    grid = (R, (C + block - 1) // block)
    _hsb_strided[grid](
        g,
        s,
        out,
        C,
        g_cl,
        s_cl,
        row_g[0],
        row_g[1],
        row_g[2],
        row_g[3],
        row_g[4],
        row_g[5],
        row_g[6],
        row_s[0],
        row_s[1],
        row_s[2],
        row_s[3],
        row_s[4],
        row_s[5],
        row_s[6],
        row_dims[0],
        row_dims[1],
        row_dims[2],
        row_dims[3],
        row_dims[4],
        row_dims[5],
        row_dims[6],
        NDIM=ndim,
        BLOCK=block,
        FP64=fp64,
        num_warps=_WARPS,
    )
    return out


def hardsigmoid_backward(grad_output, self):
    logger.debug("GEMS_METAX HARDSIGMOID_BACKWARD")
    g = grad_output
    s = self
    if (
        g.shape == s.shape
        and g.dtype == s.dtype
        and g.is_contiguous()
        and s.is_contiguous()
    ):
        n = g.numel()
        if g.dtype not in _FLOAT_DTYPES:
            return _run_general(g, s)
        out = torch.empty_like(g)
        if n == 0:
            return out
        key = (
            n,
            g.dtype,
            ((g.data_ptr() & 15) == 0)
            | (((s.data_ptr() & 15) == 0) << 1)
            | (((out.data_ptr() & 15) == 0) << 2),
        )
        entry = _LAUNCH_CACHE.get(key)
        if entry is None:
            entry = _build_launcher(key, g, s, out, n)
        runner = entry[0]
        if runner is None:
            _hsb_flat[(entry[4],)](
                g, s, out, n, entry[1], entry[2], entry[3], num_warps=_WARPS
            )
        else:
            runner(g, s, out, n, entry[1], entry[2], entry[3])
        return out
    return _run_general(g, s)
