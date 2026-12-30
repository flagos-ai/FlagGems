import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def _next_pow2(v):
    if v <= 1:
        return 1
    return 1 << (int(v) - 1).bit_length()


@triton.jit
def _vander_flat_float_kernel(
    x_ptr,
    out_ptr,
    total,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    CBITS: tl.constexpr,
    CDTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    row = offs // N
    col = offs % N
    # one vector load covers BLOCK // N consecutive rows
    xv = tl.load(x_ptr + row, mask=mask, other=0.0).to(CDTYPE)

    # x ** col by exponentiation by squaring, bit b of col driven by the per-row
    # factor x**(2**b); no division by x, so x == 0 and negative x are exact
    acc = tl.full([BLOCK], 1.0, dtype=CDTYPE)
    base = xv
    e = col
    for _ in tl.static_range(CBITS):
        bit = (e & 1) == 1
        acc = tl.where(bit, acc * base, acc)
        base = base * base
        e = e >> 1

    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _vander_flat_int_kernel(
    x_ptr,
    out_ptr,
    total,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    CBITS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    row = offs // N
    col = offs % N
    xv = tl.load(x_ptr + row, mask=mask, other=0).to(tl.int64)

    acc = tl.full([BLOCK], 1, dtype=tl.int64)
    base = xv
    e = col
    for _ in tl.static_range(CBITS):
        bit = (e & 1) == 1
        acc = tl.where(bit, acc * base, acc)
        base = base * base
        e = e >> 1

    tl.store(out_ptr + offs, acc, mask=mask)


# (total, N) -> (num_warps, cbits, block); depends only on the shapes
_CFG_CACHE = {}


def _launch_cfg(total, N):
    cfg = _CFG_CACHE.get((total, N))
    if cfg is None:
        block = min(1024, _next_pow2(max(256, total)))
        cfg = (max(1, min(4, block // 128)), (N - 1).bit_length(), block)
        _CFG_CACHE[(total, N)] = cfg
    return cfg


def linalg_vander(x, N=None):
    logger.debug("GEMS_KUNLUNXIN LINALG_VANDER")
    if x.dim() == 0:
        raise RuntimeError("N must be greater than 1.")

    n = x.shape[-1]
    N = n if N is None else int(N)
    dt = x.dtype
    is_float = dt.is_floating_point
    # integer inputs are promoted to int64 exactly like the reference
    out_dtype = (
        dt if (is_float or dt.is_complex) else torch.promote_types(dt, torch.int64)
    )

    out = torch.empty(tuple(x.shape[:-1]) + (n, N), dtype=out_dtype, device=x.device)

    M = x.numel()
    if M == 0 or N <= 0:
        return out

    total = M * N
    num_warps, cbits, block = _launch_cfg(total, N)
    grid = ((total + block - 1) // block,)
    # both kernels address the buffers flat from element 0, so the contiguous
    # input and the freshly allocated output can be passed as they are
    xf = x if x.is_contiguous() else x.reshape(-1)

    if is_float:
        _vander_flat_float_kernel[grid](
            xf,
            out,
            total,
            N,
            BLOCK=block,
            CBITS=cbits,
            CDTYPE=tl.float64 if dt == torch.float64 else tl.float32,
            num_warps=num_warps,
        )
    else:
        _vander_flat_int_kernel[grid](
            xf,
            out,
            total,
            N,
            BLOCK=block,
            CBITS=cbits,
            num_warps=num_warps,
        )
    return out
