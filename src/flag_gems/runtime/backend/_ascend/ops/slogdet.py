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

import numpy as np
import torch
import triton
import triton.language as tl

from flag_gems.ops.slogdet import _SLOGDET_TILE, _slogdet_blocked_kernel
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)

_SLOGDET_BLOCK_MAX = 64


@triton.jit
def _slogdet_1x1_kernel(A_ptr, sign_out, log_out, B, BLOCK_B: tl.constexpr):
    pid = tle.program_id(0)
    b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = b < B

    a00 = tl.load(A_ptr + b, mask=mask, other=1.0).to(tl.float32)
    is_zero = a00 == 0.0
    is_nan = a00 != a00  # noqa: PLR0124
    sign = tl.where(a00 > 0.0, 1.0, tl.where(a00 < 0.0, -1.0, 0.0))
    sign = tl.where(is_zero | is_nan, 0.0, sign)
    logabs = tl.log(tl.abs(tl.where(is_zero, 1.0, a00)))
    logabs = tl.where(is_zero & (~is_nan), -float("inf"), logabs)
    logabs = tl.where(is_nan, float("nan"), logabs)

    tl.store(sign_out + b, sign.to(sign_out.dtype.element_ty), mask=mask)
    tl.store(log_out + b, logabs.to(log_out.dtype.element_ty), mask=mask)


@triton.jit
def _slogdet_2x2_kernel(A_ptr, sign_out, log_out, B, BLOCK_B: tl.constexpr):
    pid = tle.program_id(0)
    b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = b < B
    base = b * 4

    a00 = tl.load(A_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
    a01 = tl.load(A_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
    a10 = tl.load(A_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
    a11 = tl.load(A_ptr + base + 3, mask=mask, other=1.0).to(tl.float32)

    r0 = tl.maximum(tl.abs(a00), tl.abs(a01))
    r1 = tl.maximum(tl.abs(a10), tl.abs(a11))

    inf = float("inf")
    s0 = tl.where((r0 > 0.0) & (r0 < inf), r0, 1.0)
    s1 = tl.where((r1 > 0.0) & (r1 < inf), r1, 1.0)

    a00 = a00 / s0
    a01 = a01 / s0
    a10 = a10 / s1
    a11 = a11 / s1

    det = a00 * a11 - a01 * a10
    abs_det = tl.abs(det)
    is_zero = (r0 == 0.0) | (r1 == 0.0) | (det == 0.0)
    is_nan = (
        (det != det)  # noqa: PLR0124
        | (a00 != a00)  # noqa: PLR0124
        | (a01 != a01)  # noqa: PLR0124
        | (a10 != a10)  # noqa: PLR0124
        | (a11 != a11)  # noqa: PLR0124
    )
    sign = tl.where(det > 0.0, 1.0, tl.where(det < 0.0, -1.0, 0.0))
    sign = tl.where(is_zero | is_nan, 0.0, sign)
    logabs = tl.log(s0) + tl.log(s1) + tl.log(tl.where(is_zero, 1.0, abs_det))
    logabs = tl.where(is_zero & (~is_nan), -inf, logabs)
    logabs = tl.where(is_nan, float("nan"), logabs)

    tl.store(sign_out + b, sign.to(sign_out.dtype.element_ty), mask=mask)
    tl.store(log_out + b, logabs.to(log_out.dtype.element_ty), mask=mask)


@triton.jit
def _slogdet_3x3_kernel(A_ptr, sign_out, log_out, B, BLOCK_B: tl.constexpr):
    pid = tle.program_id(0)
    b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = b < B
    base = b * 9

    a00 = tl.load(A_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
    a01 = tl.load(A_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
    a02 = tl.load(A_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
    a10 = tl.load(A_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
    a11 = tl.load(A_ptr + base + 4, mask=mask, other=1.0).to(tl.float32)
    a12 = tl.load(A_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
    a20 = tl.load(A_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
    a21 = tl.load(A_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
    a22 = tl.load(A_ptr + base + 8, mask=mask, other=1.0).to(tl.float32)

    r0 = tl.maximum(tl.maximum(tl.abs(a00), tl.abs(a01)), tl.abs(a02))
    r1 = tl.maximum(tl.maximum(tl.abs(a10), tl.abs(a11)), tl.abs(a12))
    r2 = tl.maximum(tl.maximum(tl.abs(a20), tl.abs(a21)), tl.abs(a22))

    inf = float("inf")
    s0 = tl.where((r0 > 0.0) & (r0 < inf), r0, 1.0)
    s1 = tl.where((r1 > 0.0) & (r1 < inf), r1, 1.0)
    s2 = tl.where((r2 > 0.0) & (r2 < inf), r2, 1.0)

    a00 = a00 / s0
    a01 = a01 / s0
    a02 = a02 / s0
    a10 = a10 / s1
    a11 = a11 / s1
    a12 = a12 / s1
    a20 = a20 / s2
    a21 = a21 / s2
    a22 = a22 / s2

    det = (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )
    abs_det = tl.abs(det)
    is_zero = (r0 == 0.0) | (r1 == 0.0) | (r2 == 0.0) | (det == 0.0)
    is_nan = (
        (det != det)  # noqa: PLR0124
        | (r0 != r0)  # noqa: PLR0124
        | (r1 != r1)  # noqa: PLR0124
        | (r2 != r2)  # noqa: PLR0124
    )
    sign = tl.where(det > 0.0, 1.0, tl.where(det < 0.0, -1.0, 0.0))
    sign = tl.where(is_zero | is_nan, 0.0, sign)
    logabs = (
        tl.log(s0) + tl.log(s1) + tl.log(s2) + tl.log(tl.where(is_zero, 1.0, abs_det))
    )
    logabs = tl.where(is_zero & (~is_nan), -inf, logabs)
    logabs = tl.where(is_nan, float("nan"), logabs)

    tl.store(sign_out + b, sign.to(sign_out.dtype.element_ty), mask=mask)
    tl.store(log_out + b, logabs.to(log_out.dtype.element_ty), mask=mask)


@triton.jit
def _slogdet_4x4_kernel(A_ptr, sign_out, log_out, B, BLOCK_B: tl.constexpr):
    pid = tle.program_id(0)
    b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = b < B
    base = b * 16

    a00 = tl.load(A_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
    a01 = tl.load(A_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
    a02 = tl.load(A_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
    a03 = tl.load(A_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
    a10 = tl.load(A_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
    a11 = tl.load(A_ptr + base + 5, mask=mask, other=1.0).to(tl.float32)
    a12 = tl.load(A_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
    a13 = tl.load(A_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
    a20 = tl.load(A_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)
    a21 = tl.load(A_ptr + base + 9, mask=mask, other=0.0).to(tl.float32)
    a22 = tl.load(A_ptr + base + 10, mask=mask, other=1.0).to(tl.float32)
    a23 = tl.load(A_ptr + base + 11, mask=mask, other=0.0).to(tl.float32)
    a30 = tl.load(A_ptr + base + 12, mask=mask, other=0.0).to(tl.float32)
    a31 = tl.load(A_ptr + base + 13, mask=mask, other=0.0).to(tl.float32)
    a32 = tl.load(A_ptr + base + 14, mask=mask, other=0.0).to(tl.float32)
    a33 = tl.load(A_ptr + base + 15, mask=mask, other=1.0).to(tl.float32)

    r0 = tl.maximum(
        tl.maximum(tl.abs(a00), tl.abs(a01)), tl.maximum(tl.abs(a02), tl.abs(a03))
    )
    r1 = tl.maximum(
        tl.maximum(tl.abs(a10), tl.abs(a11)), tl.maximum(tl.abs(a12), tl.abs(a13))
    )
    r2 = tl.maximum(
        tl.maximum(tl.abs(a20), tl.abs(a21)), tl.maximum(tl.abs(a22), tl.abs(a23))
    )
    r3 = tl.maximum(
        tl.maximum(tl.abs(a30), tl.abs(a31)), tl.maximum(tl.abs(a32), tl.abs(a33))
    )

    inf = float("inf")
    s0 = tl.where((r0 > 0.0) & (r0 < inf), r0, 1.0)
    s1 = tl.where((r1 > 0.0) & (r1 < inf), r1, 1.0)
    s2 = tl.where((r2 > 0.0) & (r2 < inf), r2, 1.0)
    s3 = tl.where((r3 > 0.0) & (r3 < inf), r3, 1.0)

    a00 = a00 / s0
    a01 = a01 / s0
    a02 = a02 / s0
    a03 = a03 / s0
    a10 = a10 / s1
    a11 = a11 / s1
    a12 = a12 / s1
    a13 = a13 / s1
    a20 = a20 / s2
    a21 = a21 / s2
    a22 = a22 / s2
    a23 = a23 / s2
    a30 = a30 / s3
    a31 = a31 / s3
    a32 = a32 / s3
    a33 = a33 / s3

    m0 = a00 * a11 - a01 * a10
    m1 = a00 * a12 - a02 * a10
    m2 = a00 * a13 - a03 * a10
    m3 = a01 * a12 - a02 * a11
    m4 = a01 * a13 - a03 * a11
    m5 = a02 * a13 - a03 * a12

    c5 = a22 * a33 - a23 * a32
    c4 = a21 * a33 - a23 * a31
    c3 = a21 * a32 - a22 * a31
    c2 = a20 * a33 - a23 * a30
    c1 = a20 * a32 - a22 * a30
    c0 = a20 * a31 - a21 * a30

    det = m0 * c5 - m1 * c4 + m2 * c3 + m3 * c2 - m4 * c1 + m5 * c0
    abs_det = tl.abs(det)
    is_zero = (r0 == 0.0) | (r1 == 0.0) | (r2 == 0.0) | (r3 == 0.0) | (det == 0.0)
    is_nan = (
        (det != det)  # noqa: PLR0124
        | (r0 != r0)  # noqa: PLR0124
        | (r1 != r1)  # noqa: PLR0124
        | (r2 != r2)  # noqa: PLR0124
        | (r3 != r3)  # noqa: PLR0124
    )
    sign = tl.where(det > 0.0, 1.0, tl.where(det < 0.0, -1.0, 0.0))
    sign = tl.where(is_zero | is_nan, 0.0, sign)
    logabs = (
        tl.log(s0)
        + tl.log(s1)
        + tl.log(s2)
        + tl.log(s3)
        + tl.log(tl.where(is_zero, 1.0, abs_det))
    )
    logabs = tl.where(is_zero & (~is_nan), -inf, logabs)
    logabs = tl.where(is_nan, float("nan"), logabs)

    tl.store(sign_out + b, sign.to(sign_out.dtype.element_ty), mask=mask)
    tl.store(log_out + b, logabs.to(log_out.dtype.element_ty), mask=mask)


@triton.jit
def _slogdet_ascend_lu_kernel(
    A_ptr,
    sign_out,
    log_out,
    n,
    BLOCK_N: tl.constexpr,
):
    """Non-swapping FP32 LU in Ascend UB using 1D float masks and single vcmax."""
    pid = tle.program_id(0)
    base = pid * n * n
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)

    offs = rows[:, None] * n + cols[None, :]
    load_mask = (rows[:, None] < n) & (cols[None, :] < n)
    work = tl.load(A_ptr + base + offs, mask=load_mask, other=0.0).to(tl.float32)

    active = tl.where(rows < n, 1.0, 0.0)
    col_active = tl.where(cols < n, 1.0, 0.0)
    swap_count = tl.zeros((), dtype=tl.float32)
    neg_count = tl.zeros((), dtype=tl.int32)
    zero_count = tl.zeros((), dtype=tl.int32)
    nan_count = tl.zeros((), dtype=tl.int32)
    log_sum = tl.zeros((), dtype=tl.float32)

    for k in range(n):
        c_mask = tl.where(cols == k, 1.0, 0.0)
        col_k = tl.sum(work * c_mask[None, :], axis=1)
        abs_col = tl.where(active > 0.0, tl.abs(col_k), -1.0)
        _, pivot_row = tl.max(abs_col, axis=0, return_indices=True)
        swap_count += tl.sum(tl.where(rows < pivot_row, active, 0.0), axis=0)

        r_mask = tl.where(rows == pivot_row, 1.0, 0.0)
        pivot = tl.sum(col_k * r_mask, axis=0)
        is_zero = pivot == 0.0
        inv_pivot = tl.where(is_zero, 0.0, 1.0 / tl.where(is_zero, 1.0, pivot))
        neg_count += tl.where(pivot < 0.0, 1, 0)
        zero_count += tl.where(is_zero, 1, 0)
        nan_count += tl.where(pivot != pivot, 1, 0)  # noqa: PLR0124
        log_sum += tl.log(tl.abs(tl.where(is_zero, 1.0, pivot)))

        active = active - r_mask
        col_active = col_active - c_mask
        m = (col_k * inv_pivot) * active

        u_row = tl.sum(work * r_mask[:, None], axis=0) * col_active
        work = work - m[:, None] * u_row[None, :]

    parity = (neg_count + swap_count.to(tl.int32)) % 2
    sign_val = tl.where(parity == 0, 1.0, -1.0)
    sign_val = tl.where((zero_count > 0) | (nan_count > 0), 0.0, sign_val)
    log_sum = tl.where((zero_count > 0) & (nan_count == 0), -float("inf"), log_sum)
    log_sum = tl.where(nan_count > 0, float("nan"), log_sum)

    tl.store(sign_out + pid, sign_val.to(sign_out.dtype.element_ty))
    tl.store(log_out + pid, log_sum.to(log_out.dtype.element_ty))


@triton.jit
def _slogdet_ascend_complex_kernel(
    re_ptr,
    im_ptr,
    sign_ri_out,
    log_out,
    n,
    BLOCK_N: tl.constexpr,
):
    """Non-swapping complex64 LU in Ascend UB using contiguous re/im loads."""
    pid = tle.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)

    flat = pid * n * n + rows[:, None] * n + cols[None, :]
    load_mask = (rows[:, None] < n) & (cols[None, :] < n)
    re = tl.load(re_ptr + flat, mask=load_mask, other=0.0).to(tl.float32)
    im = tl.load(im_ptr + flat, mask=load_mask, other=0.0).to(tl.float32)

    active = tl.where(rows < n, 1.0, 0.0)
    col_active = tl.where(cols < n, 1.0, 0.0)
    swap_count = tl.zeros((), dtype=tl.float32)
    zero_count = tl.zeros((), dtype=tl.int32)
    nan_count = tl.zeros((), dtype=tl.int32)
    log_sum = tl.zeros((), dtype=tl.float32)
    acc_re = tl.full((), 1.0, dtype=tl.float32)
    acc_im = tl.full((), 0.0, dtype=tl.float32)

    for k in range(n):
        c_mask = tl.where(cols == k, 1.0, 0.0)
        col_re = tl.sum(re * c_mask[None, :], axis=1)
        col_im = tl.sum(im * c_mask[None, :], axis=1)

        mod2 = col_re * col_re + col_im * col_im
        score = tl.where(active > 0.0, mod2, -1.0)
        _, pivot_row = tl.max(score, axis=0, return_indices=True)
        swap_count += tl.sum(tl.where(rows < pivot_row, active, 0.0), axis=0)

        r_mask = tl.where(rows == pivot_row, 1.0, 0.0)
        piv_re = tl.sum(col_re * r_mask, axis=0)
        piv_im = tl.sum(col_im * r_mask, axis=0)

        piv_scale = tl.maximum(tl.abs(piv_re), tl.abs(piv_im))
        is_zero = piv_scale == 0.0
        is_nan = (piv_re != piv_re) | (piv_im != piv_im)  # noqa: PLR0124
        safe_scale = tl.where(
            (piv_scale > 0.0) & (piv_scale < float("inf")), piv_scale, 1.0
        )
        sr = piv_re / safe_scale
        si = piv_im / safe_scale
        s_denom = sr * sr + si * si
        safe_s_denom = tl.where(s_denom == 0.0, 1.0, s_denom)
        s_mod = tl.sqrt(safe_s_denom)

        zero_count += tl.where(is_zero, 1, 0)
        nan_count += tl.where(is_nan, 1, 0)
        log_sum += tl.log(safe_scale) + tl.log(s_mod)

        z_re = tl.where(is_zero, 1.0, sr / s_mod)
        z_im = tl.where(is_zero, 0.0, si / s_mod)
        new_re = acc_re * z_re - acc_im * z_im
        new_im = acc_re * z_im + acc_im * z_re
        acc_re = new_re
        acc_im = new_im

        inv_re = tl.where(is_zero, 0.0, (sr / safe_s_denom) / safe_scale)
        inv_im = tl.where(is_zero, 0.0, (-si / safe_s_denom) / safe_scale)

        active = active - r_mask
        col_active = col_active - c_mask
        mult_re = (col_re * inv_re - col_im * inv_im) * active
        mult_im = (col_re * inv_im + col_im * inv_re) * active

        u_re = tl.sum(re * r_mask[:, None], axis=0) * col_active
        u_im = tl.sum(im * r_mask[:, None], axis=0) * col_active
        re = re - (mult_re[:, None] * u_re[None, :] - mult_im[:, None] * u_im[None, :])
        im = im - (mult_re[:, None] * u_im[None, :] + mult_im[:, None] * u_re[None, :])

    parity = tl.where((swap_count.to(tl.int32) % 2) == 0, 1.0, -1.0)
    acc_re = acc_re * parity
    acc_im = acc_im * parity

    is_bad = (zero_count > 0) | (nan_count > 0)
    acc_re = tl.where(is_bad, 0.0, acc_re)
    acc_im = tl.where(is_bad, 0.0, acc_im)
    log_sum = tl.where((zero_count > 0) & (nan_count == 0), -float("inf"), log_sum)
    log_sum = tl.where(nan_count > 0, float("nan"), log_sum)

    tl.store(sign_ri_out + 2 * pid, acc_re.to(sign_ri_out.dtype.element_ty))
    tl.store(sign_ri_out + 2 * pid + 1, acc_im.to(sign_ri_out.dtype.element_ty))
    tl.store(log_out + pid, log_sum.to(log_out.dtype.element_ty))


def _slogdet_cpu_lapack(A, real_dtype):
    """Host LAPACK path for fp64 / complex128 / large complex inputs on Ascend."""
    arr = A.detach().resolve_conj().resolve_neg().cpu().numpy()
    sign_np, log_np = np.linalg.slogdet(arr)
    sign = torch.from_numpy(np.asarray(sign_np)).to(device=A.device, dtype=A.dtype)
    logabsdet = torch.from_numpy(np.asarray(log_np)).to(
        device=A.device, dtype=real_dtype
    )
    return sign, logabsdet


def _real_dtype_of(dtype):
    if dtype == torch.complex64:
        return torch.float32
    if dtype == torch.complex128:
        return torch.float64
    return dtype


def _check_input(A):
    if A.dim() < 2:
        raise RuntimeError(
            "linalg.slogdet: The input tensor A must have at least 2 dimensions."
        )
    if A.shape[-1] != A.shape[-2]:
        raise RuntimeError(
            "linalg.slogdet: A must be batches of square matrices, "
            f"but they are {A.shape[-2]} by {A.shape[-1]} matrices"
        )
    if A.dtype in (torch.float16, torch.bfloat16):
        name = "Half" if A.dtype == torch.float16 else "BFloat16"
        raise RuntimeError(
            f"linalg.slogdet: Low precision dtypes not supported. Got {name}"
        )
    if A.dtype not in (
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        raise RuntimeError(
            "linalg.slogdet: Expected a floating point or complex tensor as input. "
            f"Got {A.dtype}"
        )


def _slogdet_forward(A):
    _check_input(A)

    batch_shape = A.shape[:-2]
    n = A.shape[-1]
    real_dtype = _real_dtype_of(A.dtype)

    batch_size = 1
    for dim in batch_shape:
        batch_size *= dim

    if batch_size == 0:
        return (
            torch.empty(batch_shape, dtype=A.dtype, device=A.device),
            torch.empty(batch_shape, dtype=real_dtype, device=A.device),
        )
    if n == 0:
        return (
            torch.ones(batch_shape, dtype=A.dtype, device=A.device),
            torch.zeros(batch_shape, dtype=real_dtype, device=A.device),
        )

    # Ascend 910B BiShengIR vector unit does not support fp64 vector ops;
    # handle float64 and complex128 via host LAPACK with exact ATen dtypes.
    if A.dtype in (torch.float64, torch.complex128):
        return _slogdet_cpu_lapack(A, real_dtype)

    # Complex64 path
    if A.dtype == torch.complex64:
        if n > _SLOGDET_BLOCK_MAX:
            return _slogdet_cpu_lapack(A, real_dtype)
        A_re = A.real.contiguous()
        A_im = A.imag.contiguous()
        sign_ri = torch.empty((*batch_shape, 2), dtype=real_dtype, device=A.device)
        logabsdet = torch.empty(batch_shape, dtype=real_dtype, device=A.device)
        block_n = max(8, triton.next_power_of_2(n))
        with torch_device_fn.device(A.device):
            _slogdet_ascend_complex_kernel[(batch_size,)](
                A_re,
                A_im,
                sign_ri,
                logabsdet,
                n,
                BLOCK_N=block_n,
            )
        sign = torch.view_as_complex(sign_ri)
        return sign, logabsdet

    # Float32 path (no redundant .clone() for n <= 64)
    sign = torch.empty(batch_shape, dtype=A.dtype, device=A.device)
    logabsdet = torch.empty(batch_shape, dtype=real_dtype, device=A.device)
    if n <= _SLOGDET_BLOCK_MAX:
        A_c = A if A.is_contiguous() else A.contiguous()
        with torch_device_fn.device(A.device):
            if n <= 4:
                block_b = (
                    1
                    if batch_size == 1
                    else min(64, triton.next_power_of_2(batch_size))
                )
                grid = (triton.cdiv(batch_size, block_b),)
                if n == 1:
                    _slogdet_1x1_kernel[grid](
                        A_c, sign, logabsdet, batch_size, BLOCK_B=block_b
                    )
                elif n == 2:
                    _slogdet_2x2_kernel[grid](
                        A_c, sign, logabsdet, batch_size, BLOCK_B=block_b
                    )
                elif n == 3:
                    _slogdet_3x3_kernel[grid](
                        A_c, sign, logabsdet, batch_size, BLOCK_B=block_b
                    )
                else:
                    _slogdet_4x4_kernel[grid](
                        A_c, sign, logabsdet, batch_size, BLOCK_B=block_b
                    )
            else:
                block_n = max(8, triton.next_power_of_2(n))
                _slogdet_ascend_lu_kernel[(batch_size,)](
                    A_c, sign, logabsdet, n, BLOCK_N=block_n
                )
        return sign, logabsdet

    # Large FP32 (n > 64): reuse the in-place tiled Triton LU kernel
    A_work = A.contiguous().clone()
    with torch_device_fn.device(A.device):
        _slogdet_blocked_kernel[(batch_size,)](
            A_work, sign, logabsdet, n, BLOCK=_SLOGDET_TILE, num_warps=4
        )
    return sign, logabsdet


class _Slogdet(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        sign, logabsdet = _slogdet_forward(A)
        ctx.save_for_backward(A)
        return sign, logabsdet

    @staticmethod
    def backward(ctx, grad_sign, grad_logabsdet):
        (A,) = ctx.saved_tensors
        if grad_logabsdet is None:
            return None
        inv_h = torch.ops.aten.linalg_inv_ex.default(A)[0].mH  # allow-torch-compute
        return grad_logabsdet[..., None, None] * inv_h


def slogdet(A):
    """Ascend-optimized FlagGems implementation of ``aten::slogdet``."""
    logger.debug("GEMS_ASCEND SLOGDET")
    if torch.is_grad_enabled() and A.requires_grad:
        return _Slogdet.apply(A)
    return _slogdet_forward(A)
