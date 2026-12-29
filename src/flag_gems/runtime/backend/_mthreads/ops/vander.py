import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_F16 = torch.float16
_BF16 = torch.bfloat16
_F32 = torch.float32
_F64 = torch.float64
_BOOL = torch.bool

_INT64 = torch.int64

_CFGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=nw)
    for (bm, bn, nw) in (
        (1, 64, 1),
        (1, 64, 2),
        (1, 128, 1),
        (1, 128, 2),
        (1, 128, 4),
        (1, 256, 2),
        (1, 256, 4),
        (1, 256, 8),
        (1, 512, 2),
        (1, 512, 4),
        (1, 512, 8),
        (1, 512, 16),
        (2, 128, 1),
        (2, 128, 2),
        (2, 256, 2),
        (2, 256, 4),
        (2, 256, 8),
        (2, 512, 8),
        (2, 512, 16),
        (2, 64, 1),
        (2, 64, 2),
        (4, 128, 2),
        (4, 128, 4),
        (4, 256, 8),
        (4, 64, 1),
        (8, 128, 4),
        (8, 256, 4),
        (16, 128, 4),
        (16, 64, 2),
    )
]


@triton.autotune(configs=_CFGS, key=["M", "N", "itemsize"])
@triton.jit
def _vander_widen(
    x_ptr,
    out_ptr,
    M,
    N,
    x_stride,
    nbits: tl.constexpr,
    itemsize,
    INCREASING: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rows < M
    mask_n = cols < N

    if INCREASING:
        e = cols
    else:
        e = (N - 1) - cols
    e = tl.where(mask_n, e, 0)

    base = tl.load(x_ptr + rows * x_stride, mask=mask_m, other=1.0).to(tl.float32)
    acc = tl.full((BLOCK_M, BLOCK_N), 1.0, dtype=tl.float32)

    # Square-and-multiply: this reproduces the reference's integer-exponent power
    # bit-exactly, while the stride-1 axis keeps the broadcast base a row vector.
    for _ in range(0, nbits):
        acc = tl.where((e & 1) != 0, acc * base[:, None], acc)
        base = base * base
        e = e >> 1

    off = rows[:, None] * N + cols[None, :]
    tl.store(out_ptr + off, acc.to(OUT_DTYPE), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _vander_wide64(
    x_ptr,
    out_ptr,
    M,
    N,
    x_stride,
    nbits: tl.constexpr,
    INCREASING: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rows < M
    mask_n = cols < N

    if INCREASING:
        e = cols
    else:
        e = (N - 1) - cols
    e = tl.where(mask_n, e, 0)

    base = tl.load(x_ptr + rows * x_stride, mask=mask_m, other=1.0).to(tl.float64)
    acc = tl.full((BLOCK_M, BLOCK_N), 1.0, dtype=tl.float64)

    for _ in range(0, nbits):
        acc = tl.where((e & 1) != 0, acc * base[:, None], acc)
        base = base * base
        e = e >> 1

    off = rows[:, None] * N + cols[None, :]
    tl.store(
        out_ptr + off,
        acc.to(OUT_DTYPE),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _vander_int(
    x_ptr,
    out_ptr,
    M,
    N,
    x_stride,
    nbits: tl.constexpr,
    INCREASING: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rows < M
    mask_n = cols < N

    if INCREASING:
        e = cols
    else:
        e = (N - 1) - cols
    e = tl.where(mask_n, e, 0)

    base = tl.load(x_ptr + rows * x_stride, mask=mask_m, other=0).to(tl.int64)
    acc = tl.full((BLOCK_M, BLOCK_N), 1, dtype=tl.int64)

    # Integer multiply is associative modulo 2**64, so square-and-multiply is
    # bit-identical to the reference's wrapping integer power.
    for _ in range(0, nbits):
        acc = tl.where((e & 1) != 0, acc * base[:, None], acc)
        base = base * base
        e = e >> 1

    off = rows[:, None] * N + cols[None, :]
    tl.store(out_ptr + off, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _vander_cplx(
    xr_ptr,
    xi_ptr,
    outr_ptr,
    outi_ptr,
    out_stride0,
    M,
    N,
    xr_stride,
    xi_stride,
    nbits: tl.constexpr,
    INCREASING: tl.constexpr,
    IS_DOUBLE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rows < M
    mask_n = cols < N

    if INCREASING:
        e = cols
    else:
        e = (N - 1) - cols
    e = tl.where(mask_n, e, 0)

    if IS_DOUBLE:
        br = tl.load(xr_ptr + rows * xr_stride, mask=mask_m, other=0.0).to(tl.float64)
        bi = tl.load(xi_ptr + rows * xi_stride, mask=mask_m, other=0.0).to(tl.float64)
        ar = tl.full((BLOCK_M, BLOCK_N), 1.0, dtype=tl.float64)
        ai = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        br = tl.load(xr_ptr + rows * xr_stride, mask=mask_m, other=0.0).to(tl.float32)
        bi = tl.load(xi_ptr + rows * xi_stride, mask=mask_m, other=0.0).to(tl.float32)
        ar = tl.full((BLOCK_M, BLOCK_N), 1.0, dtype=tl.float32)
        ai = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, nbits):
        sel = ((e & 1) != 0)[None, :]
        nr = ar * br[:, None] - ai * bi[:, None]
        ni = ar * bi[:, None] + ai * br[:, None]
        ar = tl.where(sel, nr, ar)
        ai = tl.where(sel, ni, ai)
        nbr = br * br - bi * bi
        nbi = br * bi + bi * br
        br = nbr
        bi = nbi
        e = e >> 1

    # out.real / out.imag are stride-2 views of the freshly allocated buffer.
    off = rows[:, None] * out_stride0 + cols[None, :] * 2
    mask = mask_m[:, None] & mask_n[None, :]
    tl.store(outr_ptr + off, ar, mask=mask)
    tl.store(outi_ptr + off, ai, mask=mask)


# dtype -> (kernel, output tl dtype). Looked up once per call instead of running a
# chain of isinstance/promote_types checks on the host.
_FLOAT_ENTRY = {
    torch.float16: (_vander_widen, tl.float16),
    torch.bfloat16: (_vander_widen, tl.bfloat16),
    torch.float32: (_vander_widen, tl.float32),
    torch.float64: (_vander_wide64, tl.float64),
}
_COMPLEX_ENTRY = {
    torch.complex64: False,
    torch.complex128: True,
}


def vander(x, N=None, increasing=False):
    logger.debug("GEMS_MTHREADS VANDER")
    if x.dim() != 1:
        raise RuntimeError("x must be a one-dimensional tensor.")
    M = x.shape[0]
    if N is None:
        N = M
    elif N < 0:
        raise RuntimeError("N must be non-negative.")
    N = int(N)

    dtype = x.dtype

    ent = _FLOAT_ENTRY.get(dtype)
    if ent is not None:
        out = torch.empty((M, N), dtype=dtype, device=x.device)
        if M == 0 or N == 0:
            return out
        kern, odt = ent
        nb = (N - 1).bit_length() if N > 1 else 0
        if kern is _vander_widen:
            # The tile shape comes from the autotune config.
            kern[
                lambda meta: (
                    -(-M // meta["BLOCK_M"]),
                    -(-N // meta["BLOCK_N"]),
                )
            ](x, out, M, N, x.stride(0), nb, x.itemsize, bool(increasing), odt)
            return out
        if N > 64:
            bn = 128
            bm = 8
        elif N > 32:
            bn = 64
            bm = 16
        elif N > 16:
            bn = 32
            bm = 32
        else:
            bn = 16
            bm = 64
        if bm > M:
            bm = 1 << (M - 1).bit_length() if M > 1 else 1
        warps = 4 if bm * bn > 512 else 2
        kern[(-(-M // bm), -(-N // bn))](
            x,
            out,
            M,
            N,
            x.stride(0),
            nb,
            bool(increasing),
            odt,
            bm,
            bn,
            num_warps=warps,
        )
        return out

    is_double = _COMPLEX_ENTRY.get(dtype)
    if is_double is not None:
        out = torch.empty((M, N), dtype=dtype, device=x.device)
        if M == 0 or N == 0:
            return out
        xr = x.real
        xi = x.imag
        orr = out.real
        oii = out.imag
        if N > 64:
            bn = 128
            bm = 8
        elif N > 32:
            bn = 64
            bm = 16
        elif N > 16:
            bn = 32
            bm = 32
        else:
            bn = 16
            bm = 64
        if bm > M:
            bm = 1 << (M - 1).bit_length() if M > 1 else 1
        warps = 4 if bm * bn > 512 else 2
        nb = (N - 1).bit_length() if N > 1 else 0
        _vander_cplx[(-(-M // bm), -(-N // bn))](
            xr,
            xi,
            orr,
            oii,
            orr.stride(0),
            M,
            N,
            xr.stride(0),
            xi.stride(0),
            nb,
            bool(increasing),
            is_double,
            bm,
            bn,
            num_warps=warps,
        )
        return out

    # bool / narrow integers promote to int64, matching ATen.
    out = torch.empty((M, N), dtype=_INT64, device=x.device)
    if M == 0 or N == 0:
        return out
    xin = x.view(torch.uint8) if dtype is _BOOL else x
    if N > 64:
        bn = 128
        bm = 8
    elif N > 32:
        bn = 64
        bm = 16
    elif N > 16:
        bn = 32
        bm = 32
    else:
        bn = 16
        bm = 64
    if bm > M:
        bm = 1 << (M - 1).bit_length() if M > 1 else 1
    warps = 4 if bm * bn > 512 else 2
    nb = (N - 1).bit_length() if N > 1 else 0
    _vander_int[(-(-M // bm), -(-N // bn))](
        xin,
        out,
        M,
        N,
        xin.stride(0),
        nb,
        bool(increasing),
        bm,
        bn,
        num_warps=warps,
    )
    return out
