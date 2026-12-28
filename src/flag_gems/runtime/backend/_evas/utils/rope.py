"""Ordinary Triton RoPE math; no EVAS language or native operation is needed."""

import triton
import triton.language as tl


@triton.jit
def rotate_pairs(x, coefficients, interleaved: tl.constexpr = False):
    """Rotate rank-three input with packed [M, N] cosine/sine coefficients.

    Input is [M, batch, N] for interleaved pairs and [batch, M, N] for
    split-half pairs. Low-precision inputs use FP32 intermediates and the
    result retains the input shape and dtype.
    """
    tl.static_assert(len(x.shape) == 3 and len(coefficients.shape) == 2)
    width: tl.constexpr = x.shape[2]
    half: tl.constexpr = width // 2
    tl.static_assert(width >= 2 and width % 2 == 0)
    tl.static_assert(coefficients.shape[1] == width)
    tl.static_assert(
        coefficients.shape[0] == (x.shape[0] if interleaved else x.shape[1])
    )
    dtype: tl.constexpr = (
        tl.float64
        if x.dtype == tl.float64 or coefficients.dtype == tl.float64
        else tl.float32
    )
    offsets = tl.arange(0, x.numel)
    column = offsets % width
    if interleaved:
        row = offsets // (x.shape[1] * width)
        partner = offsets ^ 1
        coefficient = column // 2
        first = column % 2 == 0
    else:
        row = (offsets // width) % x.shape[1]
        first = column < half
        partner = tl.where(first, offsets + half, offsets - half)
        coefficient = column % half
    packed = tl.reshape(coefficients, (coefficients.numel,)).to(dtype)
    cosine = tl.gather(packed, row * width + coefficient, 0)
    sine = tl.gather(packed, row * width + coefficient + half, 0)
    values = tl.reshape(x, (x.numel,)).to(dtype)
    other = tl.gather(values, partner, 0)
    result = values * cosine + other * tl.where(first, -sine, sine)
    return tl.reshape(result.to(x.dtype), x.shape)
