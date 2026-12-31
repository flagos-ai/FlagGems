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
# Kunlunxin (XPU) backend override of aten::_compute_linear_combination.
# Kernel source frozen from KernelGen candidate sha256
# b87d2ab0640e17399bf7b03ae492eb41854ba5b3b17356d4afbf4a95dd71469d.
#
# Candidate summary: M/K-tiled tl.dot reduction (EVEN unmasked specialization,
# IEEE input precision for fp32) plus a scalar fp64 outer-product loop for
# float64. The public wrapper keeps the generic master contract (assertions,
# out= accumulation semantics) and routes the untested out= path to the generic
# implementation; only the out=None functional path uses this kernel.
import logging
import warnings

from flag_gems.ops.compute_linear_combination import (  # noqa: E402
    _compute_linear_combination as _generic_compute_linear_combination,
)

"""Triton implementation of aten::_compute_linear_combination.

out[m, k] = sum_n coefficients[m, n] * input[n, k]
where the trailing dimensions of ``input`` are flattened into ``k``.

Two device kernels:
  * ``_lcomb_dot_kernel`` - N-tiled reduction using tl.dot over BLOCK_N chunks of
    the reduction axis (tensor cores for fp16/bf16, IEEE fused multiply-add for
    fp32).  When the problem shape divides the tiles exactly, the EVEN
    specialization emits fully unmasked tile loads/stores.
  * ``_lcomb_loop_kernel`` - scalar per-N loop with a float64 accumulator, used
    only for float64 inputs because tl.dot downcasts fp64 operands.
"""

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _lcomb_dot_kernel(
    x_ptr,
    c_ptr,
    o_ptr,
    M,
    N,
    K,
    stride_xn,
    stride_cm,
    stride_cn,
    stride_om,
    D0,
    D1,
    D2,
    D3,
    S0,
    S1,
    S2,
    S3,
    NDIM: tl.constexpr,
    IEEE: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k_off = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    if NDIM == 0:
        xoff = k_off * S0
    elif NDIM == 1:
        xoff = k_off * S0
    elif NDIM == 2:
        xoff = (k_off % D0) * S0 + (k_off // D0) * S1
    elif NDIM == 3:
        xoff = (k_off % D0) * S0 + ((k_off // D0) % D1) * S1 + (k_off // (D0 * D1)) * S2
    else:
        xoff = (
            (k_off % D0) * S0
            + ((k_off // D0) % D1) * S1
            + ((k_off // (D0 * D1)) % D2) * S2
            + (k_off // (D0 * D1 * D2)) * S3
        )

    c_base = c_ptr + m_off[:, None] * stride_cm
    x_base = x_ptr + xoff[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    if EVEN:
        for n0 in range(0, N, BLOCK_N):
            n_off = n0 + tl.arange(0, BLOCK_N)
            c = tl.load(c_base + n_off[None, :] * stride_cn)
            x = tl.load(x_base + n_off[:, None] * stride_xn)
            if IEEE:
                acc = tl.dot(c, x, acc, input_precision="ieee")
            else:
                acc = tl.dot(c, x, acc)
        o_ptrs = o_ptr + m_off[:, None] * stride_om + k_off[None, :]
        tl.store(o_ptrs, acc)
    else:
        m_mask = m_off < M
        k_mask = k_off < K
        for n0 in range(0, N, BLOCK_N):
            n_off = n0 + tl.arange(0, BLOCK_N)
            n_mask = n_off < N
            c = tl.load(
                c_base + n_off[None, :] * stride_cn,
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            x = tl.load(
                x_base + n_off[:, None] * stride_xn,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            if IEEE:
                acc = tl.dot(c, x, acc, input_precision="ieee")
            else:
                acc = tl.dot(c, x, acc)
        o_ptrs = o_ptr + m_off[:, None] * stride_om + k_off[None, :]
        tl.store(o_ptrs, acc, mask=m_mask[:, None] & k_mask[None, :])


@triton.jit
def _lcomb_loop_kernel(
    x_ptr,
    c_ptr,
    o_ptr,
    M,
    N,
    K,
    stride_xn,
    stride_cm,
    stride_cn,
    stride_om,
    D0,
    D1,
    D2,
    D3,
    S0,
    S1,
    S2,
    S3,
    NDIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k_off = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_mask = m_off < M
    k_mask = k_off < K

    if NDIM == 0:
        xoff = k_off * S0
    elif NDIM == 1:
        xoff = k_off * S0
    elif NDIM == 2:
        xoff = (k_off % D0) * S0 + (k_off // D0) * S1
    elif NDIM == 3:
        xoff = (k_off % D0) * S0 + ((k_off // D0) % D1) * S1 + (k_off // (D0 * D1)) * S2
    else:
        xoff = (
            (k_off % D0) * S0
            + ((k_off // D0) % D1) * S1
            + ((k_off // (D0 * D1)) % D2) * S2
            + (k_off // (D0 * D1 * D2)) * S3
        )

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float64)
    c_ptrs = c_ptr + m_off * stride_cm
    x_ptrs = x_ptr + xoff
    for n in range(0, N):
        c = tl.load(c_ptrs + n * stride_cn, mask=m_mask, other=0.0)
        x = tl.load(x_ptrs + n * stride_xn, mask=k_mask, other=0.0)
        acc += c.to(tl.float64)[:, None] * x.to(tl.float64)[None, :]

    o_ptrs = o_ptr + m_off[:, None] * stride_om + k_off[None, :]
    tl.store(o_ptrs, acc, mask=m_mask[:, None] & k_mask[None, :])


def _trailing_layout(sizes, strides):
    """Describe the flattened trailing block as (ndim, D0..D3, S0..S3)."""
    nd_full = len(sizes) - 1
    contig = True
    expected = 1
    for i in range(len(sizes) - 1, 0, -1):
        if sizes[i] == 1:
            continue
        if strides[i] != expected:
            contig = False
            break
        expected *= sizes[i]
    if nd_full <= 0:
        return 0, (1, 1, 1, 1), (0, 0, 0, 0)
    if contig:
        return 1, (1, 1, 1, 1), (1, 0, 0, 0)
    if nd_full > 4:
        # Master contract: only up to four non-contiguous tail slots are
        # described. Refuse instead of silently folding dimensions >= 4.
        raise RuntimeError("unsupported non-contiguous input layout")
    d = [1, 1, 1, 1]
    s = [0, 0, 0, 0]
    for i in range(1, min(len(sizes), 5)):
        d[i - 1] = sizes[i]
        s[i - 1] = strides[i]
    return min(nd_full, 4), tuple(d), tuple(s)


def run(*args, **kwargs):
    out = kwargs.pop("out", None)
    inp = kwargs.pop("input", None)
    coef = kwargs.pop("coefficients", None)

    if inp is None and coef is None and out is None and len(args) >= 3:
        # ATen out= overload order: (out, input, coefficients)
        out, inp, coef = args[0], args[1], args[2]
    else:
        if inp is None and len(args) >= 1:
            inp = args[0]
        if coef is None and len(args) >= 2:
            coef = args[1]

    M = int(coef.shape[0])
    N = int(coef.shape[1]) if coef.dim() > 1 else 1
    trailing = tuple(int(s) for s in inp.shape[1:])
    K = 1
    for s in trailing:
        K *= s

    if out is None:
        out = torch.empty((M,) + trailing, dtype=inp.dtype, device=inp.device)

    if M == 0 or K == 0:
        return out

    sizes = [int(s) for s in inp.shape]
    strides = [int(s) for s in inp.stride()]
    ndim, dvals, svals = _trailing_layout(sizes, strides)

    stride_xn = strides[0] if len(sizes) > 0 else 0
    stride_cm = int(coef.stride(0))
    stride_cn = int(coef.stride(1)) if coef.dim() > 1 else 0
    stride_om = int(out.stride(0))

    if inp.dtype == torch.float64:
        # tl.dot downcasts fp64 operands, so keep the exact fp64 FMA loop.
        BLOCK_M = min(16, triton.next_power_of_2(max(M, 1)))
        BLOCK_K = min(64, triton.next_power_of_2(max(K, 1)))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _lcomb_loop_kernel[grid](
            inp,
            coef,
            out,
            M,
            N,
            K,
            stride_xn,
            stride_cm,
            stride_cn,
            stride_om,
            dvals[0],
            dvals[1],
            dvals[2],
            dvals[3],
            svals[0],
            svals[1],
            svals[2],
            svals[3],
            NDIM=ndim,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out

    BLOCK_M = max(16, min(64, triton.next_power_of_2(max(M, 1))))
    BLOCK_K = max(16, min(64, triton.next_power_of_2(max(K, 1))))
    BLOCK_N = max(16, min(256, triton.next_power_of_2(max(N, 1))))

    even = (M % BLOCK_M == 0) and (K % BLOCK_K == 0) and (N % BLOCK_N == 0)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
    _lcomb_dot_kernel[grid](
        inp,
        coef,
        out,
        M,
        N,
        K,
        stride_xn,
        stride_cm,
        stride_cn,
        stride_om,
        dvals[0],
        dvals[1],
        dvals[2],
        dvals[3],
        svals[0],
        svals[1],
        svals[2],
        svals[3],
        NDIM=ndim,
        IEEE=(inp.dtype == torch.float32),
        EVEN=even,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=8,
    )
    return out


def compute_linear_combination(input, coefficients, *, out=None):
    """Public backend entry point (functional path uses the candidate kernel)."""
    logger.debug("GEMS_KUNLUNXIN COMPUTE_LINEAR_COMBINATION")
    assert input.ndimension() > 0 and input.numel() > 0, "Empty tensor not supported"
    assert coefficients.dim() == 2, "coefficients must be 2-dimensional"
    m, n = coefficients.shape
    assert input.shape[0] == n, "incompatible dimensions: input and coefficients"
    if out is not None:
        # Preserve the generic out= accumulate contract; the candidate kernel
        # does not implement ACCUM. The out= interface is outside this
        # screening's measured coverage (kept on the generic implementation).
        assert tuple(out.shape) == (m,) + tuple(
            input.shape[1:]
        ), "Incompatible output shape"
        return _generic_compute_linear_combination(input, coefficients, out=out)
    return run(input=input, coefficients=coefficients)


def _compute_linear_combination(input, coefficients, *, out=None):
    warnings.warn(
        "_compute_linear_combination is deprecated and will be removed in a future release; "
        "use compute_linear_combination instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return compute_linear_combination(input, coefficients, out=out)
