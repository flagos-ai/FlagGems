"""Stable real/complex variance using single-output reductions on EVAS."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

from .gather import _word_buffer

logger = logging.getLogger(__name__)


@triton.jit
def _load(x, offsets, mask, KIND: tl.constexpr):
    if KIND[0] == "complex64":
        real = tl.load(x + offsets, mask, other=0)
        imag = tl.load(x + KIND[1] + offsets, mask, other=0)
    elif KIND[0] == "complex32":
        bits = tl.load(x + offsets, mask, other=0).to(tl.uint32)
        real = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        imag = (bits >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    else:
        real = tl.load(x + offsets, mask, other=0).to(tl.float32)
        imag = tl.full(real.shape, 0, tl.float32)
    return real, imag


@triton.jit
def _finite(x):
    return (x <= 3.4028234663852886e38) & (x >= -3.4028234663852886e38)


@triton.jit
def _origin(x):
    # An infinite anchor must not turn an otherwise infinite mean into NaN.
    return tl.where(_finite(x), x, 0.0)


@triton.jit
def _anchor(real, imag):
    # Power-of-two scaling is exact and prevents finite x - anchor overflow.
    # Below this threshold the anchor is smaller than half an ULP at FLT_MAX.
    real, imag = _origin(real), _origin(imag)
    large = (real > 2.0**100) | (real < -(2.0**100))
    large |= (imag > 2.0**100) | (imag < -(2.0**100))
    scale = tl.where(large, 2.0**-100, 1.0)
    return real * scale, imag * scale, scale


@triton.jit
def _average_delta(value, indices, N: tl.constexpr, AXIS: tl.constexpr):
    total = tl.sum(value, AXIS)
    weighted = tl.sum(value / N, AXIS)
    average = tl.where(_finite(total), total / N, weighted)
    # Welford's next update after an infinity produces a NaN mean. A lone
    # infinity at the final position has no subsequent update.
    bad = tl.sum(((indices < N - 1) & ~_finite(value)).to(tl.int32), AXIS) > 0
    return tl.where(bad, float("nan"), average)


@triton.jit
def _preferred_mean(origin, centered, direct, scale):
    # The shifted sum keeps small perturbations; the original sum avoids
    # subtracting nearly equal large numbers when the true mean is near zero.
    bound = tl.where(origin >= 0, origin / 16, -origin / 16)
    value = tl.where((-bound < centered) & (centered < bound), direct, centered)
    return value / scale


@triton.jit
def _variance_value(raw, weighted_large, denominator, scale, inverse):
    # Keep the unscaled path for tiny squares. The second path scales before
    # squaring and weights before summing, then STD takes sqrt before rescaling.
    normal = tl.where(denominator > 0, raw * inverse, raw / denominator)
    large = tl.where(denominator > 0, weighted_large, weighted_large / denominator)
    finite = _finite(raw)
    value = tl.where(finite, normal, large)
    factor = tl.where(finite, 1.0, 2.0**66) / scale
    return value, factor


@triton.jit
def _store_mean(mean, rows, real, imag, mask, KIND: tl.constexpr):
    if mean is not None:
        if KIND[0] == "complex64":
            tl.store(mean + rows * 2, real.to(tl.int32, bitcast=True), mask)
            tl.store(mean + rows * 2 + 1, imag.to(tl.int32, bitcast=True), mask)
        elif KIND[0] == "complex32":
            lo = real.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)
            hi = imag.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)
            tl.store(mean + rows, lo | (hi << 16), mask)
        else:
            tl.store(mean + rows, real, mask)


@libentry()
@triton.jit
def _pack(
    x,
    out,
    shape: tl.constexpr,
    strides: tl.constexpr,
    count: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lanes = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    remaining = lanes
    source = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coordinate = remaining % shape[axis]
        remaining //= shape[axis]
        source += coordinate * strides[axis]
    for word in tl.static_range(WORDS):
        value = tl.load(x + source * WORDS + word, lanes < count, other=0)
        tl.store(out + lanes * WORDS + word, value, lanes < count)


@libentry()
@triton.jit
def _planar(x, out, count: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    real = tl.load(x + offsets * 2, offsets < count, other=0)
    imag = tl.load(x + offsets * 2 + 1, offsets < count, other=0)
    tl.store(out + offsets, real.to(tl.float32, bitcast=True), offsets < count)
    tl.store(out + count + offsets, imag.to(tl.float32, bitcast=True), offsets < count)


@libentry()
@triton.jit
def _empty(var, mean, M: tl.constexpr, KIND: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    nan = tl.full((BLOCK,), float("nan"), tl.float32)
    tl.store(var + rows, nan, rows < M)
    _store_mean(mean, rows, nan, nan, rows < M, KIND)


@libentry()
@triton.jit
def _fused(
    x,
    var,
    mean,
    M: tl.constexpr,
    N: tl.constexpr,
    denominator,
    inverse,
    KIND: tl.constexpr,
    STD: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    ar, ai = _load(x, rows * N, row_mask, KIND)
    if N == 1:
        result = tl.where(
            (denominator > 0) & _finite(ar) & _finite(ai), 0.0, float("nan")
        )
        mr, mi = ar, ai
    else:
        origin_r, origin_i, scale = _anchor(ar, ai)
        columns = tl.arange(0, COLS)
        mask = row_mask[:, None] & (columns[None, :] < N)
        xr, xi = _load(x, rows[:, None] * N + columns[None, :], mask, KIND)
        dr = tl.where(mask, xr * scale[:, None] - origin_r[:, None], 0.0)
        di = tl.where(mask, xi * scale[:, None] - origin_i[:, None], 0.0)
        delta_r = _average_delta(dr, columns[None, :], N, 1)
        delta_i = _average_delta(di, columns[None, :], N, 1)
        cr = tl.where(mask, dr - delta_r[:, None], 0.0)
        ci = tl.where(mask, di - delta_i[:, None], 0.0)
        big_r = tl.where(mask, dr * (2.0**-66) - delta_r[:, None] * (2.0**-66), 0.0)
        big_i = tl.where(mask, di * (2.0**-66) - delta_i[:, None] * (2.0**-66), 0.0)
        raw = tl.sum(cr * cr + ci * ci, 1)
        big = tl.sum((big_r * big_r + big_i * big_i) * inverse, 1)
        result, factor = _variance_value(raw, big, denominator, scale, inverse)
        direct_r = _average_delta(
            tl.where(mask, xr * scale[:, None], 0.0), columns[None, :], N, 1
        )
        direct_i = _average_delta(
            tl.where(mask, xi * scale[:, None], 0.0), columns[None, :], N, 1
        )
        mr = _preferred_mean(origin_r, origin_r + delta_r, direct_r, scale)
        mi = _preferred_mean(origin_i, origin_i + delta_i, direct_i, scale)
        if STD:
            result = tl.sqrt(result) * factor
        else:
            result = (result * factor) * factor
    tl.store(var + rows, result, row_mask)
    _store_mean(mean, rows, mr, mi, row_mask, KIND)


@libentry()
@triton.jit
def _partials(
    x,
    part_r,
    part_i,
    mean_r,
    mean_i,
    direct_r,
    direct_i,
    inverse,
    M: tl.constexpr,
    N: tl.constexpr,
    CHUNKS: tl.constexpr,
    KIND: tl.constexpr,
    CENTERED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0) * 2 + tl.arange(0, 2)
    row, chunk = pid // CHUNKS, pid % CHUNKS
    active = pid < M * CHUNKS
    columns = chunk[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    mask = active[:, None] & (columns < N)
    ar, ai = _load(x, row * N, active, KIND)
    xr, xi = _load(x, row[:, None] * N + columns, mask, KIND)
    origin_r, origin_i, scale = _anchor(ar, ai)
    dr = xr * scale[:, None] - origin_r[:, None]
    di = xi * scale[:, None] - origin_i[:, None]
    if CENTERED:
        delta_r = tl.load(mean_r + row, active, other=0)
        delta_i = tl.full((2,), 0, tl.float32)
        cr = tl.where(mask, dr - delta_r[:, None], 0.0)
        ci = tl.full((2, BLOCK), 0, tl.float32)
        if KIND[0] != "real":
            delta_i = tl.load(mean_i + row, active, other=0)
            ci = tl.where(mask, di - delta_i[:, None], 0.0)
        tl.store(part_r + pid, tl.sum(cr * cr + ci * ci, 1), active)
        big_r = tl.where(mask, dr * (2.0**-66) - delta_r[:, None] * (2.0**-66), 0.0)
        big_i = tl.where(mask, di * (2.0**-66) - delta_i[:, None] * (2.0**-66), 0.0)
        big = tl.sum((big_r * big_r + big_i * big_i) * inverse, 1)
        tl.store(part_i + pid, big, active)
    else:
        tl.store(
            part_r + pid, _average_delta(tl.where(mask, dr, 0.0), columns, N, 1), active
        )
        if KIND[0] != "real":
            tl.store(
                part_i + pid,
                _average_delta(tl.where(mask, di, 0.0), columns, N, 1),
                active,
            )
        if direct_r is not None:
            tl.store(
                direct_r + pid,
                _average_delta(tl.where(mask, xr * scale[:, None], 0.0), columns, N, 1),
                active,
            )
            if KIND[0] != "real":
                tl.store(
                    direct_i + pid,
                    _average_delta(
                        tl.where(mask, xi * scale[:, None], 0.0), columns, N, 1
                    ),
                    active,
                )


@libentry()
@triton.jit
def _mean_delta(
    x,
    part_r,
    part_i,
    direct_r,
    direct_i,
    delta_r,
    delta_i,
    mean,
    M: tl.constexpr,
    N: tl.constexpr,
    CHUNKS: tl.constexpr,
    KIND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * 2 + tl.arange(0, 2)
    active = row < M
    lanes = tl.arange(0, BLOCK)
    acc_r = tl.zeros((2, BLOCK), tl.float32)
    acc_i = tl.zeros((2, BLOCK), tl.float32)
    sum_r = tl.zeros((2, BLOCK), tl.float32)
    sum_i = tl.zeros((2, BLOCK), tl.float32)
    for start in range(0, CHUNKS, BLOCK):
        index = start + lanes
        mask = active[:, None] & (index[None, :] < CHUNKS)
        offsets = row[:, None] * CHUNKS + index[None, :]
        acc_r += tl.load(part_r + offsets, mask, other=0)
        if KIND[0] != "real":
            acc_i += tl.load(part_i + offsets, mask, other=0)
        if mean is not None:
            sum_r += tl.load(direct_r + offsets, mask, other=0)
            if KIND[0] != "real":
                sum_i += tl.load(direct_i + offsets, mask, other=0)
    dr, di = tl.sum(acc_r, 1), tl.sum(acc_i, 1)
    tl.store(delta_r + row, dr, active)
    if KIND[0] != "real":
        tl.store(delta_i + row, di, active)
    ar, ai = _load(x, row * N, active, KIND)
    origin_r, origin_i, scale = _anchor(ar, ai)
    if mean is not None:
        mr = _preferred_mean(origin_r, origin_r + dr, tl.sum(sum_r, 1), scale)
        mi = _preferred_mean(origin_i, origin_i + di, tl.sum(sum_i, 1), scale)
        _store_mean(mean, row, mr, mi, active, KIND)


@libentry()
@triton.jit
def _finish(
    x,
    part,
    part_large,
    var,
    M: tl.constexpr,
    N: tl.constexpr,
    CHUNKS: tl.constexpr,
    denominator,
    inverse,
    KIND: tl.constexpr,
    STD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * 2 + tl.arange(0, 2)
    active = row < M
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros((2, BLOCK), tl.float32)
    acc_large = tl.zeros((2, BLOCK), tl.float32)
    for start in range(0, CHUNKS, BLOCK):
        index = start + lanes
        mask = active[:, None] & (index[None, :] < CHUNKS)
        offsets = row[:, None] * CHUNKS + index[None, :]
        acc += tl.load(part + offsets, mask, other=0)
        acc_large += tl.load(part_large + offsets, mask, other=0)
    ar, ai = _load(x, row * N, active, KIND)
    _, _, scale = _anchor(ar, ai)
    result, factor = _variance_value(
        tl.sum(acc, 1), tl.sum(acc_large, 1), denominator, scale, inverse
    )
    if STD:
        result = tl.sqrt(result) * factor
    else:
        result = (result * factor) * factor
    tl.store(var + row, result, active)


def _geometry(x, dim, keepdim):
    dims = [] if dim is None else [dim] if isinstance(dim, int) else list(dim)
    rank = max(x.ndim, 1)
    if any(not -rank <= axis < rank for axis in dims):
        raise IndexError("variance dimension out of range")
    normalized = [axis % rank for axis in dims]
    if len(set(normalized)) != len(normalized):
        raise RuntimeError("variance dimension appears multiple times")
    axes = tuple(sorted(normalized)) if dims and x.ndim else tuple(range(x.ndim))
    outer = tuple(axis for axis in range(x.ndim) if axis not in axes)
    M = math.prod(x.shape[axis] for axis in outer)
    N = math.prod(x.shape[axis] for axis in axes)
    shape = (
        tuple(1 if axis in axes else size for axis, size in enumerate(x.shape))
        if keepdim
        else tuple(x.shape[axis] for axis in outer)
    )
    return M, N, outer + axes, shape


def _values(tensor):
    return (
        _word_buffer(tensor, max(tensor.element_size() // 4, 1))
        if tensor.is_complex()
        else tensor
    )


def _variance(x, dim, correction, keepdim, *, std=False, return_mean=False):
    if x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.complex32,
        torch.complex64,
    ):
        raise NotImplementedError(
            "EVAS variance supports float16, bfloat16, float32 and their complex types"
        )
    M, N, order, shape = _geometry(x, dim, keepdim)
    real_dtype = {torch.complex32: torch.float16, torch.complex64: torch.float32}.get(
        x.dtype, x.dtype
    )
    result = torch.empty(shape, dtype=real_dtype, device=x.device)
    mean = torch.empty(shape, dtype=x.dtype, device=x.device) if return_mean else None
    kind = (str(x.dtype).split(".")[-1] if x.is_complex() else "real", M * N)
    mean_arg = _values(mean) if mean is not None else None
    if M == 0:
        return (result, mean) if return_mean else result
    if N == 0:
        _empty[(triton.cdiv(M, 512),)](
            result, mean_arg, M, kind, 512, num_warps=1, num_stages=1
        )
        return (result, mean) if return_mean else result
    denominator = max(0.0, N - (1.0 if correction is None else float(correction)))
    inverse = 1.0 / denominator if denominator > 0 else 1.0
    packed = x
    expected_stride = 1
    dense = True
    for size, stride in zip(reversed(x.shape), reversed(x.stride())):
        if size > 1 and stride != expected_stride:
            dense = False
        expected_stride *= size
    if order != tuple(range(x.ndim)) or not dense:
        packed = torch.empty((M, N), dtype=x.dtype, device=x.device)
        words = max(x.element_size() // 4, 1)
        _pack[(triton.cdiv(x.numel(), 512),)](
            _word_buffer(x, words),
            _word_buffer(packed, words),
            tuple(x.shape[axis] for axis in order),
            tuple(x.stride()[axis] for axis in order),
            x.numel(),
            WORDS=words,
            BLOCK=512,
            num_warps=1,
            num_stages=1,
        )
    if x.dtype == torch.complex64:
        # SDK two-dimensional copies cannot deinterleave stride-two columns.
        # Unpack in one dimension while retaining both native allocation owners.
        values = torch.empty((2, M * N), dtype=torch.float32, device=x.device)
        _planar[(triton.cdiv(M * N, 512),)](
            _values(packed), values, M * N, 512, num_warps=1, num_stages=1
        )
    else:
        values = _values(packed)
    if N <= 512:
        _fused[(triton.cdiv(M, 32),)](
            values,
            result,
            mean_arg,
            M,
            N,
            denominator,
            inverse,
            kind,
            std,
            32,
            max(2, triton.next_power_of_2(N)),
            num_warps=1,
            num_stages=1,
        )
    else:
        chunks = triton.cdiv(N, 1024)
        part_r = torch.empty((M, chunks), dtype=torch.float32, device=x.device)
        part_i = torch.empty_like(part_r)
        # Reuse part_i for the scaled variance after the mean stage. Optional
        # direct means are reduced in parallel, including global reductions.
        direct_r = torch.empty_like(part_r) if return_mean else None
        direct_i = torch.empty_like(part_r) if return_mean and x.is_complex() else None
        delta_r = torch.empty((M,), dtype=torch.float32, device=x.device)
        delta_i = torch.empty_like(delta_r) if x.is_complex() else None
        _partials[(triton.cdiv(M * chunks, 2),)](
            values,
            part_r,
            part_i,
            None,
            None,
            direct_r,
            direct_i,
            inverse,
            M,
            N,
            chunks,
            kind,
            False,
            1024,
            num_warps=1,
            num_stages=1,
        )
        _mean_delta[(triton.cdiv(M, 2),)](
            values,
            part_r,
            part_i,
            direct_r,
            direct_i,
            delta_r,
            delta_i,
            mean_arg,
            M,
            N,
            chunks,
            kind,
            1024,
            num_warps=1,
            num_stages=1,
        )
        _partials[(triton.cdiv(M * chunks, 2),)](
            values,
            part_r,
            part_i,
            delta_r,
            delta_i,
            None,
            None,
            inverse,
            M,
            N,
            chunks,
            kind,
            True,
            1024,
            num_warps=1,
            num_stages=1,
        )
        _finish[(triton.cdiv(M, 2),)](
            values,
            part_r,
            part_i,
            result,
            M,
            N,
            chunks,
            denominator,
            inverse,
            kind,
            std,
            1024,
            num_warps=1,
            num_stages=1,
        )
    return (result, mean) if return_mean else result


def _legacy(x, dim, correction, keepdim, op):
    if x.requires_grad and torch.is_grad_enabled():
        # Legacy overloads are composite operators without generated backward
        # kernels. Delegate to the correction overload, which preserves AD.
        return getattr(torch.ops.aten, op).correction(
            x, dim, correction=correction, keepdim=keepdim
        )
    return _variance(
        x, dim, correction, keepdim, std=op == "std", return_mean=op == "var_mean"
    )


def var(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_EVAS VAR")
    if isinstance(dim, bool):
        correction, dim = int(dim), None
    return _legacy(x, dim, correction, keepdim, "var")


def var_correction(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_EVAS VAR_CORRECTION")
    return _variance(x, dim, correction, keepdim)


def var_dim(x, dim=None, unbiased=True, keepdim=False, *, correction=None):
    logger.debug("GEMS_EVAS VAR_DIM")
    return _legacy(
        x, dim, int(unbiased) if correction is None else correction, keepdim, "var"
    )


def std(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_EVAS STD")
    if isinstance(dim, bool):
        correction, dim = int(dim), None
    return _variance(x, dim, correction, keepdim, std=True)


def std_dim(x, dim=None, unbiased=True, keepdim=False):
    logger.debug("GEMS_EVAS STD_DIM")
    return _legacy(x, dim, int(unbiased), keepdim, "std")


def std_default(x, unbiased=True):
    logger.debug("GEMS_EVAS STD_DEFAULT")
    return _legacy(x, None, int(unbiased), False, "std")


def var_mean(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_EVAS VAR_MEAN")
    if isinstance(dim, bool):
        correction, dim = int(dim), None
    return _variance(x, dim, correction, keepdim, return_mean=True)


def var_mean_dim(x, dim=None, unbiased=True, keepdim=False):
    logger.debug("GEMS_EVAS VAR_MEAN_DIM")
    return _legacy(x, dim, int(unbiased), keepdim, "var_mean")


def var_mean_default(x, unbiased=True):
    logger.debug("GEMS_EVAS VAR_MEAN_DEFAULT")
    return _legacy(x, None, int(unbiased), False, "var_mean")
