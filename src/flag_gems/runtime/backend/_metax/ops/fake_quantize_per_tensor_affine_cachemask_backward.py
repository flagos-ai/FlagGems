"""Triton implementation of fake_quantize_per_tensor_affine_cachemask_backward.

out[i] = grad[i] * mask[i]   (mask is a cached bool tensor promoted to grad.dtype)

Semantics preserved exactly:
  * mask == True  -> out is bit-identical to grad (multiply by 1.0 is exact)
  * mask == False -> out is grad * 0.0 in IEEE arithmetic: a *signed* zero with
    the sign of grad for finite grad, and NaN for inf/nan grad.
    The magnitude comes from the real multiply (so inf*0 -> NaN propagates),
    while the sign bit is taken from grad, because the backend compiler may
    ignore signed zeros (fast-math nsz) on a plain float multiply.
    tl.where(mask, g, 0.0) is NOT used: it would lose -0.0 and NaN.

The op is a pure elementwise stream (9 B/elem fp32, 5 B/elem fp16/bf16).  Large
shapes are bound by DRAM bandwidth, so the tile/warp configuration is searched
with a small bounded autotune list for them; shapes small enough to be dominated
by the fixed per-call launch cost keep a frozen 1024-element tile with no
constexpr argument and no launch options, so that no tuning/option bookkeeping
can add host work to the launch-bound workloads.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Size threshold between the launch-bound path and the bandwidth-bound path.
_AUTO_MIN = 262144  # 2**18 elements

_DEV = -1  # last device index verified to be the current device

_CONFIGS = [
    triton.Config({"BLOCK": block}, num_warps=warps)
    for block in (1024, 2048, 4096, 8192)
    for warps in (4, 8)
]


@triton.jit
def _mul_flat_kernel(g_ptr, m_ptr, o_ptr, n_elements):
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    active = offs < n_elements
    g = tl.load(g_ptr + offs, mask=active)
    k = tl.load(m_ptr + offs, mask=active)
    gf = g.to(tl.float32)
    mag = (gf * k.to(tl.float32)).to(tl.int32, bitcast=True)
    sgn = gf.to(tl.int32, bitcast=True)
    out = ((sgn & -2147483648) | (mag & 2147483647)).to(tl.float32, bitcast=True)
    tl.store(o_ptr + offs, out.to(g.dtype), mask=active)


@triton.autotune(configs=_CONFIGS, key=["n_elements", "DT"])
@triton.jit
def _mul_tuned_kernel(
    g_ptr, m_ptr, o_ptr, n_elements, DT: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    active = offs < n_elements
    g = tl.load(g_ptr + offs, mask=active)
    k = tl.load(m_ptr + offs, mask=active)
    gf = g.to(tl.float32)
    mag = (gf * k.to(tl.float32)).to(tl.int32, bitcast=True)
    sgn = gf.to(tl.int32, bitcast=True)
    out = ((sgn & -2147483648) | (mag & 2147483647)).to(tl.float32, bitcast=True)
    tl.store(o_ptr + offs, out.to(g.dtype), mask=active)


def _to_contig(t):
    """Zero-copy: permute `t` into a contiguous view; return (view, perm)."""
    nd = t.dim()
    if t.is_contiguous():
        return t, tuple(range(nd))
    dims = [d for d in range(nd) if t.size(d) != 1]
    dims.sort(key=lambda d: t.stride(d), reverse=True)
    expected = 1
    for d in reversed(dims):
        if t.stride(d) != expected:
            raise NotImplementedError(
                "fake_quantize_per_tensor_affine_cachemask_backward: unsupported "
                "non-dense input layout"
            )
        expected *= t.size(d)
    perm = tuple(dims + [d for d in range(nd) if t.size(d) == 1])
    view = t.permute(perm)
    return view, perm


def _launch(g, m, out, n):
    if n >= _AUTO_MIN:
        dt = 0 if g.dtype == torch.float32 else 1
        _mul_tuned_kernel[lambda meta: ((n + meta["BLOCK"] - 1) // meta["BLOCK"],)](
            g, m, out, n, DT=dt
        )
    elif n <= 8192:
        # Launch-bound shapes: a single-warp launch is the leanest possible
        # block, which is all the work of <= 8192 elements needs.
        _mul_flat_kernel[((n + 1023) >> 10,)](g, m, out, n, num_warps=1)
    else:
        _mul_flat_kernel[((n + 1023) >> 10,)](g, m, out, n)


def fake_quantize_per_tensor_affine_cachemask_backward(grad, mask):
    logger.debug("GEMS_METAX FAKE_QUANTIZE_PER_TENSOR_AFFINE_CACHEMASK_BACKWARD")
    global _DEV
    n = grad.numel()
    if n == 0:
        return torch.empty_like(grad)

    if grad.is_contiguous() and mask.is_contiguous() and grad.shape == mask.shape:
        out = torch.empty_like(grad)
        dev = grad.get_device()
        if dev == _DEV:
            _launch(grad, mask, out, n)
        else:
            _DEV = -1
            if dev == torch.cuda.current_device():
                _launch(grad, mask, out, n)
            else:
                with torch.cuda.device(grad.device):
                    _launch(grad, mask, out, n)
            _DEV = dev
        return out

    # Rare path: identical shapes but a non-contiguous (dense) layout.
    view_g, perm_g = _to_contig(grad)
    view_m, perm_m = _to_contig(mask)
    if perm_g != perm_m:
        raise NotImplementedError(
            "fake_quantize_per_tensor_affine_cachemask_backward: grad and mask "
            "have incompatible memory layouts"
        )
    flat_out = torch.empty(view_g.shape, dtype=grad.dtype, device=grad.device)
    m = view_g.numel()
    with torch.cuda.device(grad.device):
        _launch(view_g, view_m, flat_out, m)
    inv = tuple(sorted(range(len(perm_g)), key=lambda i: perm_g[i]))
    return flat_out.permute(inv)
