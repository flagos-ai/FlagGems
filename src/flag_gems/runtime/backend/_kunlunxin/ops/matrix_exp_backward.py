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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

_BLOCK = 1024
_TAYLOR_TERMS = 13

# This backend has two launch-path costs the generic implementation trips over:
#
#   * A kernel launched with a callable grid costs ~150 ms instead of ~0.04 ms,
#     and the generic module uses `lambda meta: ...` for every helper launch
#     (~35 of them per call). All grids below are plain tuples.
#   * Under `use_gems()` the aten reductions used to compute the scaling norm
#     (`abs/sum(dim=-1)/amax`) dispatch to the `_sum_row_pointer_kernel`, which
#     faults the device on this backend (launch error 714). The norm is computed
#     by `_inf_norm_kernel` instead so the op never re-enters aten.
#
# The matrix products still go through the registered `bmm`: its tuned config
# is written for the vendor signature and the generic jitted kernel cannot
# consume it.


@triton.jit
def _assemble_kernel(
    OUT,  # (B, 2n, 2n) block matrix, compute dtype
    A,  # (B, n, n) contiguous, original dtype
    G,  # (B, n, n) contiguous, original dtype
    n,
    n2,
    total,
    BLOCK: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    # M = [[A^T, G], [0, A^T]] built straight from A/G: A is read with swapped
    # indices instead of materializing a transposed copy, and half inputs are
    # widened to the compute dtype by the store.
    pid = ext.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    col = offs % n2
    tmp = offs // n2
    row = tmp % n2
    b = tmp // n2

    top = row < n
    left = col < n
    r_in = tl.where(top, row, row - n)
    c_in = tl.where(left, col, col - n)
    a_src = b * n * n + c_in * n + r_in
    g_src = b * n * n + r_in * n + c_in

    a_val = tl.load(A + a_src, mask=mask, other=0.0)
    g_val = tl.load(G + g_src, mask=mask, other=0.0)
    if IS_FP64:
        a_val = a_val.to(tl.float64)
        g_val = g_val.to(tl.float64)
    else:
        a_val = a_val.to(tl.float32)
        g_val = g_val.to(tl.float32)

    # top-left: A^T ; top-right: G ; bottom-left: 0 ; bottom-right: A^T
    val = tl.where(
        top & left,
        a_val,
        tl.where(top & (~left), g_val, tl.where((~top) & (~left), a_val, 0.0)),
    )
    tl.store(OUT + offs, val, mask=mask)


@triton.jit
def _extract_kernel(
    OUT,  # (B, n, n) destination grad
    INP,  # (B, 2n, 2n) matrix exponential of the block matrix
    n,
    n2,
    total,
    BLOCK: tl.constexpr,
):
    # Extract the top-right (0:n, n:2n) block of each batch.
    pid = ext.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    col = offs % n
    tmp = offs // n
    row = tmp % n
    b = tmp // n

    src = b * n2 * n2 + row * n2 + (col + n)
    val = tl.load(INP + src, mask=mask, other=0.0)
    tl.store(OUT + offs, val, mask=mask)


@triton.jit
def _scale_kernel(
    OUT,
    INP,
    scale,
    total,
    BLOCK: tl.constexpr,
):
    pid = ext.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(INP + offs, mask=mask)
    tl.store(OUT + offs, x * scale, mask=mask)


@triton.jit
def _eye_axpy_kernel(
    OUT,  # accumulator, overwritten: OUT = I + coeff * TERM
    TERM,
    coeff,
    m,
    total,
    BLOCK: tl.constexpr,
):
    pid = ext.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    term = tl.load(TERM + offs, mask=mask, other=0.0)
    row = (offs // m) % m
    col = offs % m
    val = term * coeff
    val = tl.where(row == col, val + 1.0, val)
    tl.store(OUT + offs, val, mask=mask)


@triton.jit
def _inf_norm_kernel(
    PART,  # (B * m,) row sums
    X,  # (B, m, m) contiguous
    M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    # One program per row: multi-row tiles overflow this backend's uni_sram.
    # The maxima of these row sums are reduced on the host.
    pid = ext.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    acc_dtype: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
    x = tl.load(X + pid * M + cols, mask=cols < M, other=0.0)
    tl.store(PART + pid, tl.sum(tl.abs(x).to(acc_dtype), axis=0))


def _launch_scale(inp, scale):
    out = torch.empty_like(inp)
    total = inp.numel()
    grid = (triton.cdiv(total, _BLOCK),)
    with torch_device_fn.device(inp.device):
        _scale_kernel[grid](out, inp, scale, total, BLOCK=_BLOCK)
    return out


def _launch_eye_axpy(out, term, coeff, m):
    total = out.numel()
    grid = (triton.cdiv(total, _BLOCK),)
    with torch_device_fn.device(out.device):
        _eye_axpy_kernel[grid](out, term, coeff, m, total, BLOCK=_BLOCK)


def _matrix_exp(X, num_terms=None):
    """exp(X) for a batch of square matrices, scaling and squaring with a
    truncated Taylor series. The series is evaluated by Horner's rule so each
    term costs one matrix product plus one fused ``I + coeff * T`` pass.
    """
    from flag_gems import bmm

    B, m, _ = X.shape
    if num_terms is None:
        num_terms = 18 if X.dtype == torch.float64 else _TAYLOR_TERMS

    is_fp64 = X.dtype == torch.float64
    block_c = triton.next_power_of_2(m)
    partial = torch.empty(
        (B * m,), dtype=torch.float64 if is_fp64 else torch.float32, device=X.device
    )
    with torch_device_fn.device(X.device):
        _inf_norm_kernel[(B * m,)](partial, X, M=m, BLOCK_C=block_c, IS_FP64=is_fp64)
    norm_val = max(partial.tolist()) if partial.numel() else 0.0

    s = 0
    if norm_val > 0.0 and norm_val == norm_val and norm_val != float("inf"):
        while 2.0**s < norm_val:
            s += 1

    # exp(X) = (T_K(X / 2^s))^(2^s)
    if s > 0:
        xs = _launch_scale(X, 1.0 / float(2**s))
    else:
        xs = X

    # Horner: E = I + X/K (I + X/(K-1) ( ... (I + X/1) ... ))
    result = torch.empty_like(X)
    _launch_eye_axpy(result, xs, 1.0 / num_terms, m)
    for k in range(num_terms - 1, 0, -1):
        term = bmm(xs, result)
        _launch_eye_axpy(result, term, 1.0 / k, m)

    for _ in range(s):
        result = bmm(result, result)

    return result


def matrix_exp_backward(self, grad):
    logger.debug("GEMS_KUNLUNXIN MATRIX_EXP_BACKWARD")
    assert self.shape == grad.shape, "self and grad must have the same shape"
    assert (
        self.ndim >= 2 and self.shape[-1] == self.shape[-2]
    ), "matrix_exp_backward expects square matrices"

    orig_shape = self.shape
    orig_dtype = self.dtype
    n = orig_shape[-1]
    n2 = 2 * n

    # Compute in float32 for half-precision inputs (float32/float64 kept as-is).
    if orig_dtype in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float32
    else:
        compute_dtype = orig_dtype

    a = self.reshape(-1, n, n)
    g = grad.reshape(-1, n, n)
    if not a.is_contiguous():
        a = a.contiguous()
    if not g.is_contiguous():
        g = g.contiguous()
    B = a.shape[0]
    if B == 0 or n == 0:
        return torch.empty(orig_shape, dtype=orig_dtype, device=self.device)

    # Assemble M = [[A^T, G], [0, A^T]].
    block = torch.empty((B, n2, n2), dtype=compute_dtype, device=self.device)
    total = block.numel()
    grid = (triton.cdiv(total, _BLOCK),)
    with torch_device_fn.device(self.device):
        _assemble_kernel[grid](
            block,
            a,
            g,
            n,
            n2,
            total,
            BLOCK=_BLOCK,
            IS_FP64=compute_dtype == torch.float64,
        )

    expm = _matrix_exp(block)

    out = torch.empty((B, n, n), dtype=compute_dtype, device=self.device)
    total_out = out.numel()
    grid_out = (triton.cdiv(total_out, _BLOCK),)
    with torch_device_fn.device(self.device):
        _extract_kernel[grid_out](out, expm, n, n2, total_out, BLOCK=_BLOCK)

    return out.reshape(orig_shape).to(orig_dtype)
