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
#
"""Triton implementation of ``fft_c2r_backward`` - the input gradient of
``aten::_fft_c2r`` (the onesided complex -> real inverse FFT used by
``torch.fft.irfft``).

ATen implements the backward as a manual autograd function in
``torch/csrc/autograd/FunctionsManual.cpp``:

    fft_c2r_backward(grad, dim, normalization):
        gI = at::_fft_r2c(grad, dim, normalization, /*onesided=*/true)
        double_length = grad.sym_size(dim.back()) - gI.sym_size(dim.back())
        if double_length > 0:
            gI.narrow_symint(dim.back(), 1, double_length).mul_(2)
        return gI

There is no registered ``aten::_fft_c2r_backward`` schema, so this operator
exposes the backward directly: given ``grad_output`` (a real tensor, the
gradient flowing back into the real output of the c2r transform), it returns
the complex input gradient ``gI``.

The Triton kernel is a batched direct-DFT rfft over the last dimension of a
flattened ``(R, N)`` view of ``grad_output``: one program per (batch row,
BLOCK_K output bins); the row is streamed in tiles of ``BLOCK_J`` samples;
phases are formed as ``m = (j * k) mod n`` so the trig argument stays in
``[0, 2*pi)``; DC and (even length) Nyquist imaginary parts are forced to
exactly zero. The onesided doubling that ATen applies afterwards is fused
into the store: bins ``k`` in ``[1, 1 + double_length)`` are multiplied by 2
before writing, where ``double_length = N - (n // 2 + 1)`` and ``N`` is the
signal length along the transformed axis. No reference kernels are
reused, so the ``backward`` value is produced by this module alone.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_MAX_GRID_X = 65535


@triton.jit(do_not_specialize=["n", "total"])
def _rfft_kernel(
    x_ptr,
    out_ptr,
    N,
    n,
    K,
    total,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    IS_F64: tl.constexpr,
    NORM: tl.constexpr,
):
    pid = tl.program_id(0)
    nk = tl.cdiv(K, BLOCK_K)
    nprog = tl.num_programs(0)
    for tile in tl.range(pid, total, nprog):
        r = tile // nk
        kb = tile - r * nk

        off_in = r * N
        off_out = r * K

        k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        kmask = k < K
        keff = tl.where(kmask, k, 0)

        if IS_F64:
            acc_re = tl.zeros((BLOCK_K,), dtype=tl.float64)
            acc_im = tl.zeros((BLOCK_K,), dtype=tl.float64)
            step = 6.283185307179586476925286766559 / n.to(tl.float64)
        else:
            acc_re = tl.zeros((BLOCK_K,), dtype=tl.float32)
            acc_im = tl.zeros((BLOCK_K,), dtype=tl.float32)
            step = 6.283185307179586476925286766559 / n.to(tl.float32)

        nj = tl.minimum(n, N)

        for j0 in range(0, n, BLOCK_J):
            j = j0 + tl.arange(0, BLOCK_J)
            jmask = j < nj
            xj = tl.load(x_ptr + (off_in + j), mask=jmask, other=0.0)
            m = (j.to(tl.int64)[None, :] * keff.to(tl.int64)[:, None]) % n
            if IS_F64:
                ang = m.to(tl.float64) * step
            else:
                ang = m.to(tl.float32) * step
            xm = xj[None, :]
            acc_re += tl.sum(xm * tl.cos(ang), axis=1)
            acc_im -= tl.sum(xm * tl.sin(ang), axis=1)

        is_nyq = (keff * 2) == n
        im0 = (keff == 0) | ((n % 2 == 0) & is_nyq)
        acc_im = tl.where(im0, acc_im * 0.0, acc_im)

        if NORM == 2:
            if IS_F64:
                scale = 1.0 / n.to(tl.float64)
            else:
                scale = 1.0 / n.to(tl.float32)
            acc_re = acc_re * scale
            acc_im = acc_im * scale
        elif NORM == 1:
            if IS_F64:
                scale = 1.0 / tl.sqrt(n.to(tl.float64))
            else:
                scale = 1.0 / tl.sqrt(n.to(tl.float32))
            acc_re = acc_re * scale
            acc_im = acc_im * scale

        tmp = (off_out + k) * 2
        tl.store(out_ptr + tmp, acc_re, mask=kmask)
        tl.store(out_ptr + tmp + 1, acc_im, mask=kmask)


@triton.jit(do_not_specialize=["n", "total"])
def _rfft_dbl_kernel(
    x_ptr,
    out_ptr,
    N,
    n,
    K,
    DBL,
    total,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    IS_F64: tl.constexpr,
    NORM: tl.constexpr,
):
    pid = tl.program_id(0)
    nk = tl.cdiv(K, BLOCK_K)
    nprog = tl.num_programs(0)
    for tile in tl.range(pid, total, nprog):
        r = tile // nk
        kb = tile - r * nk

        off_in = r * N
        off_out = r * K

        k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        kmask = k < K
        keff = tl.where(kmask, k, 0)

        if IS_F64:
            acc_re = tl.zeros((BLOCK_K,), dtype=tl.float64)
            acc_im = tl.zeros((BLOCK_K,), dtype=tl.float64)
            step = 6.283185307179586476925286766559 / n.to(tl.float64)
        else:
            acc_re = tl.zeros((BLOCK_K,), dtype=tl.float32)
            acc_im = tl.zeros((BLOCK_K,), dtype=tl.float32)
            step = 6.283185307179586476925286766559 / n.to(tl.float32)

        nj = tl.minimum(n, N)

        for j0 in range(0, n, BLOCK_J):
            j = j0 + tl.arange(0, BLOCK_J)
            jmask = j < nj
            xj = tl.load(x_ptr + (off_in + j), mask=jmask, other=0.0)
            m = (j.to(tl.int64)[None, :] * keff.to(tl.int64)[:, None]) % n
            if IS_F64:
                ang = m.to(tl.float64) * step
            else:
                ang = m.to(tl.float32) * step
            xm = xj[None, :]
            acc_re += tl.sum(xm * tl.cos(ang), axis=1)
            acc_im -= tl.sum(xm * tl.sin(ang), axis=1)

        is_nyq = (keff * 2) == n
        im0 = (keff == 0) | ((n % 2 == 0) & is_nyq)
        acc_im = tl.where(im0, acc_im * 0.0, acc_im)

        if NORM == 2:
            if IS_F64:
                scale = 1.0 / n.to(tl.float64)
            else:
                scale = 1.0 / n.to(tl.float32)
            acc_re = acc_re * scale
            acc_im = acc_im * scale
        elif NORM == 1:
            if IS_F64:
                scale = 1.0 / tl.sqrt(n.to(tl.float64))
            else:
                scale = 1.0 / tl.sqrt(n.to(tl.float32))
            acc_re = acc_re * scale
            acc_im = acc_im * scale

        two = 2.0
        acc_re = tl.where(kmask & (keff >= 1) & (keff < DBL), acc_re * two, acc_re)
        acc_im = tl.where(kmask & (keff >= 1) & (keff < DBL), acc_im * two, acc_im)

        tmp = (off_out + k) * 2
        tl.store(out_ptr + tmp, acc_re, mask=kmask)
        tl.store(out_ptr + tmp + 1, acc_im, mask=kmask)


def _next_pow2(v):
    v = max(1, int(v))
    return 1 << (v - 1).bit_length()


def fft_c2r_backward(grad_output, dim, normalization):
    """Compute the input gradient of ``aten::_fft_c2r`` with Triton.

    Args:
        grad_output: real tensor, gradient of the c2r forward output
            (``N`` along the transformed axis).
        dim: int or 0-d / 1-element tensor, the transformed axis
            (resolved like ATen: negative indices wrap).
        normalization: int or 0-d tensor, ATen normalization code
            (0=backward, 1=ortho, 2=forward).

    Returns:
        complex tensor of shape ``grad_output.shape`` with the transformed
        axis replaced by ``N // 2 + 1``; equals ATen
        ``fft_c2r_backward(grad_output, [dim], normalization)``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 FFT_C2R_BACKWARD")
    x = grad_output
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    if x.is_complex():
        raise RuntimeError("c2r backward expects a real grad_output tensor")

    if isinstance(dim, torch.Tensor):
        d = int(dim.item())
    else:
        d = int(dim)
    if isinstance(normalization, torch.Tensor):
        norm = int(normalization.item())
    else:
        norm = int(normalization)

    ndim = x.dim()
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
    if norm not in (0, 1, 2):
        raise ValueError("Invalid normalization mode: %d (expected 0, 1, or 2)" % norm)

    N = int(x.shape[d])
    K = N // 2 + 1
    n = N

    is_f64 = x.dtype == torch.float64
    cplx = torch.complex128 if is_f64 else torch.complex64
    fdt = torch.float64 if is_f64 else torch.float32

    if x.numel() == 0 or K <= 0 or N <= 0:
        shape_out = list(x.shape)
        shape_out[d] = K
        return torch.empty(shape_out, dtype=cplx, device=x.device)

    shape_out = list(x.shape)
    shape_out[d] = K
    out_f = torch.empty(shape_out + [2], dtype=fdt, device=x.device)

    double_length = N - K

    blk_j = max(16, min(128, _next_pow2(n)))
    blk_k = max(8, min(16, 256 // blk_j))
    nk = (K + blk_k - 1) // blk_k

    if d == ndim - 1 and x.is_contiguous():
        R = x.numel() // N
        total = R * nk
        grid = (min(total, _MAX_GRID_X),)
        if double_length > 0:
            _rfft_dbl_kernel[grid](
                x,
                out_f,
                N,
                n,
                K,
                double_length + 1,
                total,
                BLOCK_K=blk_k,
                BLOCK_J=blk_j,
                IS_F64=is_f64,
                NORM=norm,
                num_warps=4,
            )
        else:
            _rfft_kernel[grid](
                x,
                out_f,
                N,
                n,
                K,
                total,
                BLOCK_K=blk_k,
                BLOCK_J=blk_j,
                IS_F64=is_f64,
                NORM=norm,
                num_warps=4,
            )
        return torch.view_as_complex(out_f)

    # Non-trailing dim: fold the transform axis to the last position with a
    # contiguous view per batch row, run the same fused kernel, then restore
    # the original axis order with an inverse permute.
    perm = [i for i in range(ndim) if i != d] + [d]
    inv_perm = [0] * ndim
    for i, p in enumerate(perm):
        inv_perm[p] = i
    xt = x.permute(perm).contiguous()
    Rt = 1
    for s in xt.shape[:-1]:
        Rt *= s
    xtd = list(xt.shape)
    xtd[-1] = K
    out_f = torch.empty(xtd + [2], dtype=fdt, device=x.device)
    total = Rt * nk
    grid = (min(total, _MAX_GRID_X),)
    if double_length > 0:
        _rfft_dbl_kernel[grid](
            xt,
            out_f,
            N,
            n,
            K,
            double_length + 1,
            total,
            BLOCK_K=blk_k,
            BLOCK_J=blk_j,
            IS_F64=is_f64,
            NORM=norm,
            num_warps=4,
        )
    else:
        _rfft_kernel[grid](
            xt,
            out_f,
            N,
            n,
            K,
            total,
            BLOCK_K=blk_k,
            BLOCK_J=blk_j,
            IS_F64=is_f64,
            NORM=norm,
            num_warps=4,
        )
    out_c = torch.view_as_complex(out_f)
    return out_c.permute(inv_perm).contiguous()


__all__ = ["fft_c2r_backward"]
