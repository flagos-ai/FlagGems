# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime

logger = logging.getLogger(__name__)

# The register-resident Stockham / Bluestein fast paths are tuned and
# validated on Iluvatar BI-V150; other backends keep their existing kernels.
_FAST_FFT_ENABLED = runtime.device.vendor_name == "iluvatar"


# Host-side twiddle tables for the register-resident radix-2 Stockham kernel.
# Keys are (N, is_f64, device) so a table is uploaded once and reused across
# calls.
_FFT_TWIDDLE_CACHE: dict = {}


def _fft_stockham_tables(N: int, is_f64: bool, device):
    """Return (cos, sin) tables of length N // 2 for a length-N FFT.

    ``cos[j] = cos(-2*pi*j/N)`` and ``sin[j] = sin(-2*pi*j/N)`` are computed in
    float64 on the host (device float64 trig is not reliable on all backends)
    and cast to the compute dtype.
    """
    key = (N, is_f64, device)
    tables = _FFT_TWIDDLE_CACHE.get(key)
    if tables is not None:
        return tables
    half = max(N // 2, 1)
    j = torch.arange(half, dtype=torch.float64)
    ang = (-2.0 * 3.14159265358979323846 / N) * j
    dt = torch.float64 if is_f64 else torch.float32
    cos_t = torch.cos(ang).to(dt).contiguous().to(device)  # allow-torch-compute
    sin_t = torch.sin(ang).to(dt).contiguous().to(device)  # allow-torch-compute
    tables = (cos_t, sin_t)
    _FFT_TWIDDLE_CACHE[key] = tables
    return tables


@triton.jit
def _fft_stockham_stages(
    re, im, cos_ptr, sin_ptr, N: tl.constexpr, LOG2_N: tl.constexpr
):
    """Radix-2 decimation-in-frequency Stockham stages on a register-resident row.

    ``cos_ptr``/``sin_ptr`` hold ``cos(-2*pi*j/N)``/``sin(-2*pi*j/N)`` for
    ``j in [0, N/2)``.  The output is left in bit-reversed order; callers
    naturalise it with :func:`_fft_bitrev_permute`.
    """
    for s in tl.static_range(LOG2_N):
        r3 = tl.reshape(re, (1 << s, 2, N >> (s + 1)))
        i3 = tl.reshape(im, (1 << s, 2, N >> (s + 1)))
        a_re, b_re = tl.split(tl.permute(r3, (0, 2, 1)))
        a_im, b_im = tl.split(tl.permute(i3, (0, 2, 1)))
        u_re = a_re + b_re
        u_im = a_im + b_im
        d_re = a_re - b_re
        d_im = a_im - b_im
        j = tl.arange(0, N >> (s + 1))
        tw_idx = j << s
        wr = tl.load(cos_ptr + tw_idx)[None, :]
        wi = tl.load(sin_ptr + tw_idx)[None, :]
        v_re = d_re * wr - d_im * wi
        v_im = d_re * wi + d_im * wr
        re = tl.reshape(tl.permute(tl.join(u_re, v_re), (0, 2, 1)), (N,))
        im = tl.reshape(tl.permute(tl.join(u_im, v_im), (0, 2, 1)), (N,))
    return re, im


@triton.jit
def _fft_bitrev_permute(re, im, N: tl.constexpr, LOG2_N: tl.constexpr):
    """Reorder a bit-reversed Stockham output into natural frequency order.

    Uses an ``LOG2_N``-dimensional tensor reshape + axis reversal, which lowers
    to a single shared-memory layout conversion instead of a scatter/gather
    through global memory, keeping the following store contiguous.
    """
    if LOG2_N == 2:
        r = tl.reshape(re, (2, 2))
        r = tl.permute(r, (1, 0))
        re = tl.reshape(r, (N,))
        i = tl.reshape(im, (2, 2))
        i = tl.permute(i, (1, 0))
        im = tl.reshape(i, (N,))
    elif LOG2_N == 3:
        r = tl.reshape(re, (2, 2, 2))
        r = tl.permute(r, (2, 1, 0))
        re = tl.reshape(r, (N,))
        i = tl.reshape(im, (2, 2, 2))
        i = tl.permute(i, (2, 1, 0))
        im = tl.reshape(i, (N,))
    elif LOG2_N == 4:
        r = tl.reshape(re, (2, 2, 2, 2))
        r = tl.permute(r, (3, 2, 1, 0))
        re = tl.reshape(r, (N,))
        i = tl.reshape(im, (2, 2, 2, 2))
        i = tl.permute(i, (3, 2, 1, 0))
        im = tl.reshape(i, (N,))
    elif LOG2_N == 5:
        r = tl.reshape(re, (2, 2, 2, 2, 2))
        r = tl.permute(r, (4, 3, 2, 1, 0))
        re = tl.reshape(r, (N,))
        i = tl.reshape(im, (2, 2, 2, 2, 2))
        i = tl.permute(i, (4, 3, 2, 1, 0))
        im = tl.reshape(i, (N,))
    elif LOG2_N == 6:
        r = tl.reshape(re, (2, 2, 2, 2, 2, 2))
        r = tl.permute(r, (5, 4, 3, 2, 1, 0))
        re = tl.reshape(r, (N,))
        i = tl.reshape(im, (2, 2, 2, 2, 2, 2))
        i = tl.permute(i, (5, 4, 3, 2, 1, 0))
        im = tl.reshape(i, (N,))
    elif LOG2_N == 7:
        r = tl.reshape(re, (2, 2, 2, 2, 2, 2, 2))
        r = tl.permute(r, (6, 5, 4, 3, 2, 1, 0))
        re = tl.reshape(r, (N,))
        i = tl.reshape(im, (2, 2, 2, 2, 2, 2, 2))
        i = tl.permute(i, (6, 5, 4, 3, 2, 1, 0))
        im = tl.reshape(i, (N,))
    elif LOG2_N == 8:
        r = tl.reshape(re, (2, 2, 2, 2, 2, 2, 2, 2))
        r = tl.permute(r, (7, 6, 5, 4, 3, 2, 1, 0))
        re = tl.reshape(r, (N,))
        i = tl.reshape(im, (2, 2, 2, 2, 2, 2, 2, 2))
        i = tl.permute(i, (7, 6, 5, 4, 3, 2, 1, 0))
        im = tl.reshape(i, (N,))
    elif LOG2_N == 9:
        r = tl.reshape(re, (2, 2, 2, 2, 2, 2, 2, 2, 2))
        r = tl.permute(r, (8, 7, 6, 5, 4, 3, 2, 1, 0))
        re = tl.reshape(r, (N,))
        i = tl.reshape(im, (2, 2, 2, 2, 2, 2, 2, 2, 2))
        i = tl.permute(i, (8, 7, 6, 5, 4, 3, 2, 1, 0))
        im = tl.reshape(i, (N,))
    elif LOG2_N == 10:
        r = tl.reshape(re, (2, 2, 2, 2, 2, 2, 2, 2, 2, 2))
        r = tl.permute(r, (9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
        re = tl.reshape(r, (N,))
        i = tl.reshape(im, (2, 2, 2, 2, 2, 2, 2, 2, 2, 2))
        i = tl.permute(i, (9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
        im = tl.reshape(i, (N,))
    elif LOG2_N == 11:
        r = tl.reshape(re, (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2))
        r = tl.permute(r, (10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
        re = tl.reshape(r, (N,))
        i = tl.reshape(im, (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2))
        i = tl.permute(i, (10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
        im = tl.reshape(i, (N,))
    elif LOG2_N == 12:
        r = tl.reshape(re, (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2))
        r = tl.permute(r, (11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
        re = tl.reshape(r, (N,))
        i = tl.reshape(im, (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2))
        i = tl.permute(i, (11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
        im = tl.reshape(i, (N,))
    return re, im


# Host-side cache for Bluestein precomputations, keyed by (N, P, device).
_BLUESTEIN_CACHE: dict = {}


def _bluestein_tables(N: int, P: int, device):
    """Return tables for a length-P Bluestein transform of a length-N signal.

    The returned tuple is ``(cos_p, sin_p, wcos, wsin, b_re, b_im)``:
    ``cos_p``/``sin_p`` are the length-P Stockham twiddles, ``wcos``/``wsin``
    hold ``exp(-i*pi*m^2/N)`` for ``m in [0, N)``, and ``(b_re, b_im)`` is the
    length-P spectrum of the circular chirp kernel.
    """
    key = (N, P, device)
    tables = _BLUESTEIN_CACHE.get(key)
    if tables is not None:
        return tables
    cos_p, sin_p = _fft_stockham_tables(P, False, device)
    m = torch.arange(N, dtype=torch.float64)
    wang = torch.remainder(-math.pi * m * m / N, 2.0 * math.pi)  # allow-torch-compute
    wcos_f = torch.cos(wang)  # allow-torch-compute
    wsin_f = torch.sin(wang)  # allow-torch-compute
    wcos = wcos_f.to(torch.float32).contiguous().to(device)
    wsin = wsin_f.to(torch.float32).contiguous().to(device)
    b = torch.zeros(P, dtype=torch.complex128)
    for d in range(-(N - 1), N):
        ang = math.fmod(math.pi * d * d / N, 2.0 * math.pi)
        b[d % P] = complex(math.cos(ang), math.sin(ang))
    B = torch.fft.fft(b)  # allow-torch-compute
    b_re = B.real.to(torch.float32).contiguous().to(device)
    b_im = B.imag.to(torch.float32).contiguous().to(device)
    tables = (cos_p, sin_p, wcos, wsin, b_re, b_im)
    _BLUESTEIN_CACHE[key] = tables
    return tables


@triton.jit
def _r2c_stockham_fast_kernel(
    x_ptr,
    out_ptr,
    cos_ptr,
    sin_ptr,
    scale,
    dbl,
    B,
    N: tl.constexpr,
    K: tl.constexpr,
    LOG2_N: tl.constexpr,
    STRIDED: tl.constexpr,
    DO_DBL: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    """One program per row real-input FFT for power-of-two ``N``.

    The input is viewed as ``(A, N, B)`` (row-major); when ``STRIDED`` the
    transform axis is not the innermost one and elements are gathered with a
    stride of ``B``.  The output is the onesided complex spectrum of shape
    ``(A, K, B)`` with DC/Nyquist imaginary parts zeroed; ``DO_DBL`` doubles
    bins ``1 <= k < dbl`` to fuse ATen's ``_fft_c2r`` backward doubling.
    """
    row = tl.program_id(0)
    if STRIDED:
        a = row // B
        b = row - a * B
        in_base = a * (N * B) + b
        out_base = a * (K * B) + b
        in_step = B
        out_step = B
    else:
        in_base = row * N
        out_base = row * K
        in_step = 1
        out_step = 1

    offs = tl.arange(0, N)
    re = tl.load(x_ptr + in_base + offs * in_step).to(tl.float32)
    im = tl.zeros([N], dtype=tl.float32)
    re, im = _fft_stockham_stages(re, im, cos_ptr, sin_ptr, N, LOG2_N)
    re, im = _fft_bitrev_permute(re, im, N, LOG2_N)
    im = tl.where((offs == 0) | ((offs * 2) == N), 0.0, im)
    if DO_DBL:
        dblm = (offs >= 1) & (offs < dbl)
        re = tl.where(dblm, re * 2.0, re)
        im = tl.where(dblm, im * 2.0, im)
    if HAS_SCALE:
        re = re * scale
        im = im * scale
    kmask = offs < K
    optr = out_ptr + 2 * out_base + 2 * offs * out_step
    tl.store(optr, re, mask=kmask)
    tl.store(optr + 1, im, mask=kmask)


@triton.jit
def _r2c_bluestein_kernel(
    x_ptr,
    out_ptr,
    cos_p_ptr,
    sin_p_ptr,
    wcos_ptr,
    wsin_ptr,
    b_re_ptr,
    b_im_ptr,
    scale,
    N_r,
    K_r,
    dbl,
    B,
    P: tl.constexpr,
    LOG2_P: tl.constexpr,
    STRIDED: tl.constexpr,
    DO_DBL: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    """One program per row Bluestein real-input FFT for arbitrary ``N_r``.

    ``P`` is a power of two with ``P >= 2*N_r - 1``.  Computes the same
    onesided output (with optional scaling and backward doubling) as
    :func:`_r2c_stockham_fast_kernel` for non-power-of-two transform lengths.
    """
    row = tl.program_id(0)
    if STRIDED:
        a = row // B
        b = row - a * B
        in_base = a * (N_r * B) + b
        out_base = a * (K_r * B) + b
        in_step = B
        out_step = B
    else:
        in_base = row * N_r
        out_base = row * K_r
        in_step = 1
        out_step = 1

    offs = tl.arange(0, P)
    mvalid = offs < N_r
    xm = tl.load(x_ptr + in_base + offs * in_step, mask=mvalid, other=0.0).to(
        tl.float32
    )
    wcr = tl.load(wcos_ptr + offs, mask=mvalid, other=1.0)
    wsi = tl.load(wsin_ptr + offs, mask=mvalid, other=0.0)
    re = tl.where(mvalid, xm * wcr, 0.0)
    im = tl.where(mvalid, xm * wsi, 0.0)
    re, im = _fft_stockham_stages(re, im, cos_p_ptr, sin_p_ptr, P, LOG2_P)
    re, im = _fft_bitrev_permute(re, im, P, LOG2_P)
    br = tl.load(b_re_ptr + offs)
    bi = tl.load(b_im_ptr + offs)
    cr = re * br - im * bi
    ci = re * bi + im * br
    # IFFT(C) = conj(FFT(conj(C))) / P
    re, im = _fft_stockham_stages(cr, -ci, cos_p_ptr, sin_p_ptr, P, LOG2_P)
    re, im = _fft_bitrev_permute(re, im, P, LOG2_P)
    re = re / P
    im = -im / P
    kvalid = offs < K_r
    wkc = tl.load(wcos_ptr + offs, mask=kvalid, other=1.0)
    wks = tl.load(wsin_ptr + offs, mask=kvalid, other=0.0)
    xr = re * wkc - im * wks
    xi = re * wks + im * wkc
    is_nyq = (offs * 2) == N_r
    xi = tl.where((offs == 0) | is_nyq, 0.0, xi)
    if DO_DBL:
        dblm = kvalid & (offs >= 1) & (offs < dbl)
        xr = tl.where(dblm, xr * 2.0, xr)
        xi = tl.where(dblm, xi * 2.0, xi)
    if HAS_SCALE:
        xr = xr * scale
        xi = xi * scale
    optr = out_ptr + 2 * out_base + 2 * offs * out_step
    tl.store(optr, xr, mask=kvalid)
    tl.store(optr + 1, xi, mask=kvalid)


@triton.jit
def _r2c_stockham_kernel(
    x_ptr,
    out_ptr,
    cos_ptr,
    sin_ptr,
    scale,
    N: tl.constexpr,
    K: tl.constexpr,
    LOG2_N: tl.constexpr,
    IS_F64: tl.constexpr,
    ONESIDED: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    """Single-program-per-row radix-2 Stockham FFT of a real row.

    The row is loaded once into registers, transformed in place through
    LOG2_N unrolled butterfly stages, then scattered into the K output bins
    in natural order.  Keeping the whole row in registers avoids the
    global-memory round trips and repeated trig calls of the tiled direct-DFT
    path for small power-of-two lengths.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + offs)
    if IS_F64:
        re = x.to(tl.float64)
        im = tl.zeros([N], dtype=tl.float64)
    else:
        re = x.to(tl.float32)
        im = tl.zeros([N], dtype=tl.float32)

    for s in tl.static_range(LOG2_N):
        # Decimation-in-frequency Stockham stage: pairs (a, b) are the halves
        # of each length-M sub-transform, M = N >> s.
        r3 = tl.reshape(re, (1 << s, 2, N >> (s + 1)))
        i3 = tl.reshape(im, (1 << s, 2, N >> (s + 1)))
        a_re, b_re = tl.split(tl.permute(r3, (0, 2, 1)))
        a_im, b_im = tl.split(tl.permute(i3, (0, 2, 1)))
        u_re = a_re + b_re
        u_im = a_im + b_im
        d_re = a_re - b_re
        d_im = a_im - b_im
        j = tl.arange(0, N >> (s + 1))
        tw_idx = j << s
        wr = tl.load(cos_ptr + tw_idx)[None, :]
        wi = tl.load(sin_ptr + tw_idx)[None, :]
        v_re = d_re * wr - d_im * wi
        v_im = d_re * wi + d_im * wr
        re = tl.reshape(tl.permute(tl.join(u_re, v_re), (0, 2, 1)), (N,))
        im = tl.reshape(tl.permute(tl.join(u_im, v_im), (0, 2, 1)), (N,))

    # The Stockham output is in bit-reversed order; scatter bin ``i`` to
    # natural position ``rev(i)`` (bit reversal is its own inverse).
    rev = tl.zeros([N], dtype=tl.int32)
    for b in tl.static_range(LOG2_N):
        rev = (rev << 1) | ((offs >> b) & 1)
    kmask = rev < K
    if ONESIDED:
        even = (N % 2) == 0
        is_nyq = (rev * 2) == N
        im = tl.where((rev == 0) | (even & is_nyq), 0.0, im)
    if HAS_SCALE:
        re = re * scale
        im = im * scale
    base = out_ptr + row * 2 * K
    tl.store(base + 2 * rev, re, mask=kmask)
    tl.store(base + 2 * rev + 1, im, mask=kmask)


@triton.jit
def _r2c_lastdim_kernel(
    x_ptr,
    out_ptr,
    N,
    K,
    scale,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_F64: tl.constexpr,
):
    pid = tl.program_id(0)
    nk = tl.cdiv(K, BLOCK_K)
    row = pid // nk
    k_tile = pid % nk

    k_offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K

    acc_dtype = tl.float64 if IS_F64 else tl.float32
    acc_re = tl.zeros([BLOCK_K], dtype=acc_dtype)
    acc_im = tl.zeros([BLOCK_K], dtype=acc_dtype)

    inv_n = (-2.0 * 3.14159265358979323846) / N
    k_f = k_offs.to(acc_dtype)

    row_in = x_ptr + row * N
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        x_vals = tl.load(row_in + n_offs, mask=n_mask, other=0.0).to(acc_dtype)
        n_f = n_offs.to(acc_dtype)
        angles = (k_f[:, None] * n_f[None, :]) * inv_n
        c = tl.cos(angles)
        s = tl.sin(angles)
        acc_re += tl.sum(x_vals[None, :] * c, axis=1)
        acc_im += tl.sum(x_vals[None, :] * s, axis=1)

    scale_v = tl.full([BLOCK_K], scale, dtype=acc_dtype)
    acc_re = acc_re * scale_v
    acc_im = acc_im * scale_v

    row_out = out_ptr + row * K * 2
    tl.store(row_out + k_offs * 2, acc_re, mask=k_mask)
    tl.store(row_out + k_offs * 2 + 1, acc_im, mask=k_mask)


@triton.jit
def _c2c_fft_lastdim_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_F64: tl.constexpr,
):
    pid = tl.program_id(0)
    nk = tl.cdiv(N, BLOCK_K)
    row = pid // nk
    k_tile = pid % nk

    k_offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < N

    acc_dtype = tl.float64 if IS_F64 else tl.float32
    acc_re = tl.zeros([BLOCK_K], dtype=acc_dtype)
    acc_im = tl.zeros([BLOCK_K], dtype=acc_dtype)

    inv_n = (-2.0 * 3.14159265358979323846) / N
    k_f = k_offs.to(acc_dtype)

    row_in = x_ptr + row * N * 2
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        x_re = tl.load(row_in + n_offs * 2, mask=n_mask, other=0.0).to(acc_dtype)
        x_im = tl.load(row_in + n_offs * 2 + 1, mask=n_mask, other=0.0).to(acc_dtype)
        n_f = n_offs.to(acc_dtype)
        angles = (k_f[:, None] * n_f[None, :]) * inv_n
        c = tl.cos(angles)
        s = tl.sin(angles)
        acc_re += tl.sum(x_re[None, :] * c - x_im[None, :] * s, axis=1)
        acc_im += tl.sum(x_re[None, :] * s + x_im[None, :] * c, axis=1)

    row_out = out_ptr + row * N * 2
    tl.store(row_out + k_offs * 2, acc_re, mask=k_mask)
    tl.store(row_out + k_offs * 2 + 1, acc_im, mask=k_mask)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# Largest power-of-two transform length that the register-resident Stockham
# kernel handles.  It beats the tiled direct-DFT fallback across this whole
# range (by an order of magnitude for large batches); beyond it the per-program
# register footprint grows too large and the streaming tiled kernel wins.
_STOCKHAM_MAX_N = 4096


def _run_r2c_lastdim(x: torch.Tensor, onesided: bool, scale: float) -> torch.Tensor:
    N = x.shape[-1]
    K = N // 2 + 1 if onesided else N
    is_f64 = x.dtype == torch.float64
    fdt = torch.float64 if is_f64 else torch.float32
    out_shape = list(x.shape[:-1]) + [K]
    if x.numel() == 0:
        cplx_dt = torch.complex128 if is_f64 else torch.complex64
        return torch.empty(out_shape, dtype=cplx_dt, device=x.device)

    x_contig = x.contiguous()
    out_f = torch.empty(out_shape + [2], dtype=fdt, device=x.device)
    rows = x_contig.numel() // N

    # Fast register-resident stockham paths (fp32, onesided, pow2 / Bluestein).
    # The non-Stockham variants keep the existing tiled kernel for f64, full
    # (nonsided) spectra, or transforms longer than the register budget.
    if _FAST_FFT_ENABLED and not is_f64 and onesided and 4 <= N <= _STOCKHAM_MAX_N:
        if _is_power_of_two(N):
            cos_t, sin_t = _fft_stockham_tables(N, False, x.device)
            _r2c_stockham_fast_kernel[(rows,)](
                x_contig,
                out_f,
                cos_t,
                sin_t,
                scale,
                0,
                1,
                N,
                K,
                N.bit_length() - 1,
                False,
                False,
                scale != 1.0,
                num_warps=1,
            )
            return torch.view_as_complex(out_f)
        P = triton.next_power_of_2(2 * N - 1)
        if P <= _STOCKHAM_MAX_N:
            cos_p, sin_p, wcos, wsin, b_re, b_im = _bluestein_tables(N, P, x.device)
            _r2c_bluestein_kernel[(rows,)](
                x_contig,
                out_f,
                cos_p,
                sin_p,
                wcos,
                wsin,
                b_re,
                b_im,
                scale,
                N,
                K,
                0,
                1,
                P,
                P.bit_length() - 1,
                False,
                False,
                scale != 1.0,
                num_warps=1 if P <= 1024 else 2,
            )
            return torch.view_as_complex(out_f)

    if _FAST_FFT_ENABLED and _is_power_of_two(N) and N <= _STOCKHAM_MAX_N:
        cos_t, sin_t = _fft_stockham_tables(N, is_f64, x.device)
        _r2c_stockham_kernel[(rows,)](
            x_contig,
            out_f,
            cos_t,
            sin_t,
            scale,
            N,
            K,
            N.bit_length() - 1,
            is_f64,
            onesided,
            scale != 1.0,
            num_warps=1 if N <= 1024 else 4,
        )
        return torch.view_as_complex(out_f)

    block_n = min(64, max(16, triton.next_power_of_2(N)))
    block_k = min(32, max(8, triton.next_power_of_2(K)))
    nk = triton.cdiv(K, block_k)
    _r2c_lastdim_kernel[(rows * nk,)](
        x_contig,
        out_f,
        N,
        K,
        scale,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        IS_F64=is_f64,
        num_warps=4,
    )
    return torch.view_as_complex(out_f)


def _run_c2c_fft_lastdim(x: torch.Tensor) -> torch.Tensor:
    N = x.shape[-1]
    is_f64 = x.dtype == torch.complex128
    fdt = torch.float64 if is_f64 else torch.float32
    if x.numel() == 0:
        return torch.empty_like(x)

    x_f = torch.view_as_real(x.contiguous()).contiguous()
    out_f = torch.empty(list(x.shape) + [2], dtype=fdt, device=x.device)
    rows = x.numel() // N
    block_n = min(64, max(16, triton.next_power_of_2(N)))
    block_k = min(32, max(8, triton.next_power_of_2(N)))
    nk = triton.cdiv(N, block_k)
    _c2c_fft_lastdim_kernel[(rows * nk,)](
        x_f,
        out_f,
        N,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        IS_F64=is_f64,
        num_warps=4,
    )
    return torch.view_as_complex(out_f)


def _apply_along_dim(x: torch.Tensor, d: int, fn) -> torch.Tensor:
    if d == x.ndim - 1:
        return fn(x)
    perm = [i for i in range(x.ndim) if i != d] + [d]
    inv_perm = [0] * x.ndim
    for i, p in enumerate(perm):
        inv_perm[p] = i
    y = fn(x.permute(perm).contiguous())
    return y.permute(inv_perm).contiguous()


def _fft_r2c(
    self: torch.Tensor,
    dim: list[int],
    normalization: int,
    onesided: bool,
) -> torch.Tensor:
    logger.debug("GEMS _FFT_R2C")
    if self.is_complex():
        raise RuntimeError("_fft_r2c expects a real input tensor")

    dims = [int(d) % self.ndim for d in dim]
    if len(dims) == 0:
        cplx_dt = torch.complex128 if self.dtype == torch.float64 else torch.complex64
        return self.to(cplx_dt)

    n_total = 1
    for d in dims:
        n_total *= self.shape[d]

    if normalization == 0:
        scale = 1.0
    elif normalization == 1:
        scale = 1.0 / math.sqrt(n_total) if n_total > 0 else 1.0
    elif normalization == 2:
        scale = 1.0 / n_total if n_total > 0 else 1.0
    else:
        raise RuntimeError(f"Invalid normalization code: {normalization}")

    real_dim = dims[-1]
    cplx_dims = dims[:-1]

    out = _apply_along_dim(
        self, real_dim, lambda t: _run_r2c_lastdim(t, onesided, scale)
    )
    for d in cplx_dims:
        out = _apply_along_dim(out, d, _run_c2c_fft_lastdim)

    return out
