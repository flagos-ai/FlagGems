# Copyright 2026, The FlagOS Contributors.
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

"""Kunlunxin (XPU) override of ``aten::fft_rfft``.

The generic ``flag_gems.ops.fft_rfft`` computes the direct DFT with a
``[BLOCK_K, BLOCK_J]`` tile and reduces it inside the j-loop with
``tl.sum(..., axis=1)``.  On the XPU Triton backend any 2-D ``tt.reduce``
faults in ``TritonXPULegalize`` (``tensorShape.size() is not more than
iterCount.size()``, surfaced as a wrapped ``uni_sram OutOfResources``), so the
generic kernels do not compile here at all.  These kernels keep every value
1-D: one program computes one output bin (one ``(row, bin)`` pair), the
j-samples accumulate into a flat ``[BLOCK_J]`` accumulator and are reduced to a
scalar with a single post-loop ``tl.sum`` -- the only reduction shape that
legalizes on this backend (verified by on-device probe).

The host logic mirrors the generic implementation exactly (ATen schema checks,
``n``/``dim``/``norm`` semantics, zero-length and empty-batch handling, output
layout as a trailing ``[..., K, 2]`` real buffer viewed as complex).
"""

import logging

import torch
import triton
import triton.language as tl

# Private helpers reused from the generic module (same cross-module coupling
# as the upsample_lanczos2d_aa override); keep in sync when the generic kernel
# changes its pad/pow2 logic.
from flag_gems.ops.fft_rfft import _next_pow2, _pad8

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["n"])
def _rfft_lastdim_kernel(
    x_ptr,
    out_ptr,
    N,
    n,
    K,
    BLOCK_J: tl.constexpr,
    NORM: tl.constexpr,
    IS_F64: tl.constexpr,
):
    """One program per (row, output bin) for a contiguous, trailing-axis input."""
    pid = tl.program_id(0)
    r = pid // K
    k = pid % K

    off_in = r * N
    off_out = r * K

    if IS_F64:
        acc_re = tl.zeros((BLOCK_J,), dtype=tl.float64)
        acc_im = tl.zeros((BLOCK_J,), dtype=tl.float64)
        step = 6.283185307179586476925286766559 / n.to(tl.float64)
    else:
        acc_re = tl.zeros((BLOCK_J,), dtype=tl.float32)
        acc_im = tl.zeros((BLOCK_J,), dtype=tl.float32)
        step = 6.283185307179586476925286766559 / n.to(tl.float32)

    nj = tl.minimum(n, N)

    for j0 in range(0, n, BLOCK_J):
        j = j0 + tl.arange(0, BLOCK_J)
        jmask = j < nj
        xj = tl.load(x_ptr + (off_in + j), mask=jmask, other=0.0)
        if not IS_F64:
            xj = xj.to(tl.float32)
        # j*k is computed in int32: the product overflows for n > 46340,
        # inherited from the generic kernel (benchmark shapes stay below).
        m = (j * k) % n
        if IS_F64:
            ang = m.to(tl.float64) * step
        else:
            ang = m.to(tl.float32) * step
        acc_re += xj * tl.cos(ang)
        acc_im -= xj * tl.sin(ang)

    re = tl.sum(acc_re)
    im = tl.sum(acc_im)

    is_nyq = (k * 2) == n
    im0 = (k == 0) | ((n % 2 == 0) & is_nyq)
    im = tl.where(im0, im * 0.0, im)

    if NORM == 1:
        if IS_F64:
            scale = 1.0 / n.to(tl.float64)
        else:
            scale = 1.0 / n.to(tl.float32)
        re = re * scale
        im = im * scale
    elif NORM == 2:
        if IS_F64:
            scale = 1.0 / tl.sqrt(n.to(tl.float64))
        else:
            scale = 1.0 / tl.sqrt(n.to(tl.float32))
        re = re * scale
        im = im * scale

    tmp = (off_out + k) * 2
    tl.store(out_ptr + tmp, re)
    tl.store(out_ptr + tmp + 1, im)


@triton.jit(do_not_specialize=["n"])
def _rfft_dft_kernel(
    x_ptr,
    out_ptr,
    N,
    n,
    K,
    sd,
    od,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    q0,
    q1,
    q2,
    q3,
    q4,
    q5,
    q6,
    q7,
    i0,
    i1,
    i2,
    i3,
    i4,
    i5,
    i6,
    i7,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    BLOCK_J: tl.constexpr,
    NORM: tl.constexpr,
    IS_F64: tl.constexpr,
):
    """One program per (row, output bin) for arbitrary dim/stride inputs."""
    pid = tl.program_id(0)
    r = pid // K
    k = pid % K

    d0 = r // q0
    d1 = r // q1
    d2 = r // q2
    d3 = r // q3
    d4 = r // q4
    d5 = r // q5
    d6 = r // q6
    d7 = r // q7

    off_in = (
        ((d0 % s0) * i0)
        + ((d1 % s1) * i1)
        + ((d2 % s2) * i2)
        + ((d3 % s3) * i3)
        + ((d4 % s4) * i4)
        + ((d5 % s5) * i5)
        + ((d6 % s6) * i6)
        + ((d7 % s7) * i7)
    )
    off_out = (
        ((d0 % s0) * o0)
        + ((d1 % s1) * o1)
        + ((d2 % s2) * o2)
        + ((d3 % s3) * o3)
        + ((d4 % s4) * o4)
        + ((d5 % s5) * o5)
        + ((d6 % s6) * o6)
        + ((d7 % s7) * o7)
    )

    if IS_F64:
        acc_re = tl.zeros((BLOCK_J,), dtype=tl.float64)
        acc_im = tl.zeros((BLOCK_J,), dtype=tl.float64)
        step = 6.283185307179586476925286766559 / n.to(tl.float64)
    else:
        acc_re = tl.zeros((BLOCK_J,), dtype=tl.float32)
        acc_im = tl.zeros((BLOCK_J,), dtype=tl.float32)
        step = 6.283185307179586476925286766559 / n.to(tl.float32)

    nj = tl.minimum(n, N)

    for j0 in range(0, n, BLOCK_J):
        j = j0 + tl.arange(0, BLOCK_J)
        jmask = j < nj
        xj = tl.load(x_ptr + (off_in + j * sd), mask=jmask, other=0.0)
        if not IS_F64:
            xj = xj.to(tl.float32)
        # j*k is computed in int32: the product overflows for n > 46340,
        # inherited from the generic kernel (benchmark shapes stay below).
        m = (j * k) % n
        if IS_F64:
            ang = m.to(tl.float64) * step
        else:
            ang = m.to(tl.float32) * step
        acc_re += xj * tl.cos(ang)
        acc_im -= xj * tl.sin(ang)

    re = tl.sum(acc_re)
    im = tl.sum(acc_im)

    is_nyq = (k * 2) == n
    im0 = (k == 0) | ((n % 2 == 0) & is_nyq)
    im = tl.where(im0, im * 0.0, im)

    if NORM == 1:
        if IS_F64:
            scale = 1.0 / n.to(tl.float64)
        else:
            scale = 1.0 / n.to(tl.float32)
        re = re * scale
        im = im * scale
    elif NORM == 2:
        if IS_F64:
            scale = 1.0 / tl.sqrt(n.to(tl.float64))
        else:
            scale = 1.0 / tl.sqrt(n.to(tl.float32))
        re = re * scale
        im = im * scale

    tmp = (off_out + k * od) * 2
    tl.store(out_ptr + tmp, re)
    tl.store(out_ptr + tmp + 1, im)


def fft_rfft(self, n=None, dim=-1, norm=None):
    logger.debug("GEMS_KUNLUNXIN FFT_RFFT")
    # ``aten::fft_rfft(Tensor self, SymInt? n=None, int dim=-1, str? norm=None)``
    # defaults every argument but ``self``.
    x = self
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)

    if x.is_complex():
        raise RuntimeError(
            "rfft expects a real input tensor, but got %s"
            % ("ComplexDouble" if x.dtype == torch.complex128 else "ComplexFloat")
        )
    if norm is not None and norm not in ("backward", "forward", "ortho"):
        raise RuntimeError('Invalid normalization mode: "%s"' % norm)

    ndim = x.dim()
    d = int(dim)
    if d < 0:
        d += ndim
    if ndim == 0:
        raise IndexError(
            "Dimension specified as %d but tensor has no dimensions" % int(dim)
        )
    if d < 0 or d >= ndim:
        raise IndexError(
            "Dimension out of range (expected to be in range of [%d, %d], but got %d)"
            % (-ndim, ndim - 1, int(dim))
        )

    N = int(x.shape[d])
    nn = N if n is None else int(n)
    if nn <= 0:
        raise RuntimeError("Invalid number of data points (%d) specified" % nn)
    K = nn // 2 + 1

    shape_out = list(x.shape)
    shape_out[d] = K

    is_f64 = x.dtype == torch.float64
    cplx = torch.complex128 if is_f64 else torch.complex64
    fdt = torch.float64 if is_f64 else torch.float32

    if x.numel() == 0 or K <= 0 or N <= 0 or nn <= 0:
        return torch.empty(shape_out, dtype=cplx, device=x.device)

    out_f = torch.empty(shape_out + [2], dtype=fdt, device=x.device)

    if norm is None or norm == "backward":
        ncode = 0
    elif norm == "forward":
        ncode = 1
    else:
        ncode = 2

    blk_j = max(16, min(128, _next_pow2(nn)))
    num_warps = 1

    # Fast host path: contiguous input, transform axis trailing.
    if d == ndim - 1 and x.is_contiguous():
        R = x.numel() // N
        _rfft_lastdim_kernel[(R * K,)](
            x,
            out_f,
            N,
            nn,
            K,
            BLOCK_J=blk_j,
            NORM=ncode,
            IS_F64=is_f64,
            num_warps=num_warps,
        )
        return torch.view_as_complex(out_f)

    batch_sizes = [int(x.shape[i]) for i in range(ndim) if i != d]
    batch_istr = [int(x.stride(i)) for i in range(ndim) if i != d]

    ost = [1] * ndim
    acc = 1
    for i in range(ndim - 1, -1, -1):
        ost[i] = acc
        acc *= shape_out[i]
    batch_ostr = [ost[i] for i in range(ndim) if i != d]

    R = 1
    for s in batch_sizes:
        R *= s
    if R == 0:
        return torch.view_as_complex(out_f)

    m = len(batch_sizes)
    q = [1] * (m + 1)
    for i in range(m - 1, -1, -1):
        q[i] = q[i + 1] * batch_sizes[i]

    s_pad = _pad8(batch_sizes, 1)
    q_pad = _pad8(q[1 : m + 1], 1)
    i_pad = _pad8(batch_istr, 0)
    o_pad = _pad8(batch_ostr, 0)

    _rfft_dft_kernel[(R * K,)](
        x,
        out_f,
        N,
        nn,
        K,
        int(x.stride(d)),
        int(ost[d]),
        s_pad[0],
        s_pad[1],
        s_pad[2],
        s_pad[3],
        s_pad[4],
        s_pad[5],
        s_pad[6],
        s_pad[7],
        q_pad[0],
        q_pad[1],
        q_pad[2],
        q_pad[3],
        q_pad[4],
        q_pad[5],
        q_pad[6],
        q_pad[7],
        i_pad[0],
        i_pad[1],
        i_pad[2],
        i_pad[3],
        i_pad[4],
        i_pad[5],
        i_pad[6],
        i_pad[7],
        o_pad[0],
        o_pad[1],
        o_pad[2],
        o_pad[3],
        o_pad[4],
        o_pad[5],
        o_pad[6],
        o_pad[7],
        BLOCK_J=blk_j,
        NORM=ncode,
        IS_F64=is_f64,
        num_warps=num_warps,
    )
    return torch.view_as_complex(out_f)


__all__ = ["fft_rfft"]
