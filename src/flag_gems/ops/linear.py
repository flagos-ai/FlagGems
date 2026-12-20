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

import logging
import os

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

logger = logging.getLogger(__name__)
_SM90_REPLAY = tl.constexpr(
    runtime.device.vendor_name == "hygon"
    and os.environ.get("FLAGGEMS_HYGON_BF16_LINEAR_SM90") == "1"
)
_SM90_REFINE = tl.constexpr(
    runtime.device.vendor_name == "hygon"
    and os.environ.get("FLAGGEMS_HYGON_BF16_LINEAR_SM90", "refine") == "refine"
)


_GEMV_MAX_M = 5

_GEMV_BLOCK_N = 64
_GEMV_BLOCK_K = 128
_GEMV_SPLIT_K = 16
_GEMV_NUM_WARPS = 4
_GEMV_NUM_STAGES = 3

# Score threshold on M*(N*K)**1.5 for materialising an fp32 weight as (K, N).
_TRANSPOSE_MIN_SCORE = 1.5e11


@triton.jit
def _aligned_group(left, right, acc):
    # SM90 aligns each group before normalizing the product significands.
    ea = tl.abs(left).to(tl.int32, bitcast=True) >> 23
    eb = tl.abs(right).to(tl.int32, bitcast=True) >> 23
    ec = tl.abs(acc).to(tl.int32, bitcast=True) >> 23
    products = left[:, None, :] * right[None, :, :]
    ep = ea[:, None, :] + eb[None, :, :] - 127
    exponent = tl.maximum(ec, tl.max(tl.where(products == 0.0, 0, ep), 2))
    # Retain two guard bits and truncate the group result toward zero.
    unit = ((tl.maximum(26, tl.minimum(exponent, 254)) - 25) << 23).to(
        tl.float32, bitcast=True
    )
    scale = 1.0 / unit
    total = tl.sum((products * scale[:, :, None]).to(tl.int32), 2)
    total += (acc * scale).to(tl.int32)
    rounded = total.to(tl.float32)
    overshoot = tl.abs(rounded.to(tl.int32)) > tl.abs(total)
    bits = rounded.to(tl.int32, bitcast=True) - overshoot.to(tl.int32)
    result = bits.to(tl.float32, bitcast=True) * unit
    ordinary = acc + tl.sum(products, 2)
    return tl.where(
        (exponent >= 26) & (exponent < 254) & (tl.abs(ordinary) < float("inf")),
        result,
        ordinary,
    )


@triton.jit
def _aligned_dot(
    left, right, acc, ROWS: tl.constexpr, COLS: tl.constexpr, K: tl.constexpr
):
    # Process small output slices to bound the temporary product tile.
    cols = tl.arange(0, COLS)
    for start in range(0, COLS, 16):
        column = start + tl.arange(0, 16)
        result = tl.gather(acc, tl.broadcast_to(column[None, :], (ROWS, 16)), 1)
        rhs = tl.gather(right, tl.broadcast_to(column[:, None], (16, K)), 0)
        for group in range(K // 16):
            kk = group * 16 + tl.arange(0, 16)
            a = tl.gather(left, tl.broadcast_to(kk[None, :], (ROWS, 16)), 1)
            b = tl.gather(rhs, tl.broadcast_to(kk[None, :], (16, 16)), 1)
            result = _aligned_group(a.to(tl.float32), b.to(tl.float32), result)
        expanded = tl.reshape(
            tl.broadcast_to(result[:, None, :], (ROWS, COLS // 16, 16)),
            (ROWS, COLS),
        )
        acc = tl.where(
            (cols[None, :] >= start) & (cols[None, :] < start + 16), expanded, acc
        )
    return acc


@triton.jit
def _aligned_pairs(left, right, acc):
    ea = tl.abs(left).to(tl.int32, bitcast=True) >> 23
    eb = tl.abs(right).to(tl.int32, bitcast=True) >> 23
    ec = tl.abs(acc).to(tl.int32, bitcast=True) >> 23
    products = left * right
    ep = ea + eb - 127
    exponent = tl.maximum(ec, tl.max(tl.where(products == 0, 0, ep), 1))
    unit = ((tl.maximum(26, tl.minimum(exponent, 254)) - 25) << 23).to(
        tl.float32, bitcast=True
    )
    scale = 1.0 / unit
    total = tl.sum((products * scale[:, None]).to(tl.int32), 1)
    total += (acc * scale).to(tl.int32)
    rounded = total.to(tl.float32)
    overshoot = tl.abs(rounded.to(tl.int32)) > tl.abs(total)
    bits = rounded.to(tl.int32, bitcast=True) - overshoot.to(tl.int32)
    result = bits.to(tl.float32, bitcast=True) * unit
    ordinary = acc + tl.sum(products, 1)
    return tl.where(
        (exponent >= 26) & (exponent < 254) & (tl.abs(ordinary) < float("inf")),
        result,
        ordinary,
    )


@triton.jit
def _refine_dot_outputs(
    A,
    B,
    Bias,
    accumulator,
    abs_sum,
    rows,
    cols,
    M,
    N,
    K,
    sam,
    sak,
    sbn,
    sbk,
    bias_stride,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # Re-evaluate potentially cancellation-sensitive sums in 16-product groups.
    # Leave room for BF16 rounding on both sides of the tolerance test.
    bound = (K * 5.960464477539063e-8) * abs_sum
    pending = (
        (bound > tl.abs(accumulator) * 0.007 + 4.0e-6)
        & (rows[:, None] < M)
        & (cols[None, :] < N)
    )
    local = tl.arange(0, BN)
    choice = tl.max(tl.where(pending, local[None, :] + 1, 0), 1)
    while tl.max(choice, 0) > 0:
        live = choice > 0
        index = tl.maximum(choice - 1, 0)
        column = tl.gather(cols, index, 0)
        result = tl.zeros((BM,), tl.float32)
        for group in range(tl.cdiv(K, 16)):
            kk = group * 16 + tl.arange(0, 16)
            x = tl.load(
                A + rows[:, None] * sam + kk[None, :] * sak,
                live[:, None] & (kk[None, :] < K),
                0,
            ).to(tl.float32)
            y = tl.load(
                B + column[:, None] * sbn + kk[None, :] * sbk,
                live[:, None] & (kk[None, :] < K),
                0,
            ).to(tl.float32)
            result = _aligned_pairs(x, y, result)
        if HAS_BIAS:
            result += tl.load(Bias + column * bias_stride, live, 0)
        selected = live[:, None] & (local[None, :] == index[:, None])
        accumulator = tl.where(selected, result[:, None], accumulator)
        pending = pending & ~selected
        choice = tl.max(tl.where(pending, local[None, :] + 1, 0), 1)
    return accumulator


@triton.jit
def _refine_linear_candidates(
    A,
    B,
    Bias,
    O,
    Indices,
    Count,
    N,
    K,
    sam,
    sak,
    sbn,
    sbk,
    bias_stride,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    total = tl.load(Count)
    for start in range(tl.program_id(0) * BLOCK, total, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        live = offsets < total
        index = tl.load(Indices + offsets, live, 0).to(tl.int64)
        row = index // N
        col = index % N
        result = tl.zeros((BLOCK,), tl.float32)
        for group in range(tl.cdiv(K, 16)):
            kk = group * 16 + tl.arange(0, 16)
            valid = live[:, None] & (kk[None, :] < K)
            x = tl.load(A + row[:, None] * sam + kk[None, :] * sak, valid, 0).to(
                tl.float32
            )
            y = tl.load(B + col[:, None] * sbn + kk[None, :] * sbk, valid, 0).to(
                tl.float32
            )
            result = _aligned_pairs(x, y, result)
        if HAS_BIAS:
            result += tl.load(Bias + col * bias_stride, live, 0)
        tl.store(O + index, result, live)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("linear"),
    key=["M", "N", "K"],
    strategy=["align32", "align32", "align32"],
    warmup=5,
    rep=10,
)
@triton.jit
def linear_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    M,
    N,
    K,
    stride_im,
    stride_ik,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    stride_bn,
    # Bias is present or not
    BIAS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    Indices=None,
    Count=None,
):
    """
    Linear kernel: y = x @ W^T + b
    - input: (M, K) where M is batch size (flattened), K is in_features
    - weight: (N, K) where N is out_features
    - bias: (N,) optional
    - output: (M, N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)).to(tl.int64)
    if (
        _SM90_REPLAY
        and input_ptr.dtype.element_ty == tl.bfloat16
        and weight_ptr.dtype.element_ty == tl.bfloat16
        and output_ptr.dtype.element_ty == tl.bfloat16
        and BLOCK_SIZE_N >= 4
    ):
        for start in range(0, BLOCK_SIZE_N, 4):
            cols = (pid_n * BLOCK_SIZE_N + start + tl.arange(0, 4)).to(tl.int64)
            acc = tl.zeros((BLOCK_SIZE_M, 4), tl.float32)
            for group in range(0, tl.cdiv(K, 16)):
                kk = group * 16 + tl.arange(0, 16)
                a = tl.load(
                    input_ptr + offs_m[:, None] * stride_im + kk[None, :] * stride_ik,
                    (offs_m[:, None] < M) & (kk[None, :] < K),
                    0.0,
                ).to(tl.float32)
                b = tl.load(
                    weight_ptr + cols[:, None] * stride_wn + kk[None, :] * stride_wk,
                    (cols[:, None] < N) & (kk[None, :] < K),
                    0.0,
                ).to(tl.float32)
                acc = _aligned_group(a, b, acc)
            if BIAS:
                bias = tl.load(bias_ptr + cols * stride_bn, cols < N, 0.0)
                acc += bias[None, :]
            tl.store(
                output_ptr + offs_m[:, None] * stride_om + cols[None, :] * stride_on,
                acc,
                (offs_m[:, None] < M) & (cols[None, :] < N),
            )
        return
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    input_ptrs = input_ptr + (offs_m[:, None] * stride_im + offs_k[None, :] * stride_ik)

    weight_ptrs = weight_ptr + (
        offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    REFINE: tl.constexpr = (
        _SM90_REFINE
        and input_ptr.dtype.element_ty == tl.bfloat16
        and weight_ptr.dtype.element_ty == tl.bfloat16
        and output_ptr.dtype.element_ty == tl.bfloat16
    )
    if REFINE:
        abs_sum = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)

    # The m and n side of both masks is loop-invariant; only the k side moves.
    input_mask_m = offs_m < M
    weight_mask_n = offs_n < N

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # The k side of both masks moves with the loop; the m and n sides do not.
        mask_k = offs_k < (K - k * BLOCK_SIZE_K)

        # Load input and weight blocks
        a = tl.load(input_ptrs, mask=input_mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(
            weight_ptrs, mask=mask_k[:, None] & weight_mask_n[None, :], other=0.0
        )

        if REFINE:
            block_abs = tl.dot(tl.abs(a), tl.abs(b), allow_tf32=False)
            if Indices is not None:
                # Bound cumulative rounding from both accumulation orders.
                groups: tl.constexpr = (BLOCK_SIZE_K + 15) // 16
                abs_sum += 1.1920928955078125e-7 * (
                    (BLOCK_SIZE_K + 8 * groups + 2) * block_abs
                    + (8 * groups + 2) * tl.abs(accumulator)
                )
            else:
                abs_sum += block_abs
        accumulator += tl.dot(a, b, allow_tf32=False)

        # Move to next block
        input_ptrs += BLOCK_SIZE_K * stride_ik
        weight_ptrs += BLOCK_SIZE_K * stride_wk

    output_ptrs = output_ptr + (
        offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    )

    output_mask = input_mask_m[:, None] & weight_mask_n[None, :]

    # Add bias if present
    if BIAS:
        bias_ptrs = bias_ptr + offs_n * stride_bn
        bias = tl.load(bias_ptrs, mask=weight_mask_n, other=0.0)
        accumulator = accumulator + bias
    if REFINE:
        if Indices is not None:
            bound = abs_sum
            pending = output_mask & (bound > tl.abs(accumulator) * 0.007 + 4.0e-6)
            flags = tl.reshape(pending.to(tl.int32), (BLOCK_SIZE_M * BLOCK_SIZE_N,))
            count = tl.sum(flags, 0)
            if count > 0:
                begin = tl.atomic_add(Count, count, sem="relaxed")
                rank = tl.cumsum(flags, 0) - 1
                indices = tl.reshape(
                    offs_m[:, None] * N + offs_n[None, :],
                    (BLOCK_SIZE_M * BLOCK_SIZE_N,),
                )
                tl.store(Indices + begin + rank, indices, flags != 0)
        else:
            accumulator = _refine_dot_outputs(
                input_ptr,
                weight_ptr,
                bias_ptr,
                accumulator,
                abs_sum,
                offs_m,
                offs_n,
                M,
                N,
                K,
                stride_im,
                stride_ik,
                stride_wn,
                stride_wk,
                stride_bn,
                BIAS,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
            )

    # Store result
    output = accumulator.to(output_ptr.dtype.element_ty)
    tl.store(output_ptrs, output, mask=output_mask)


@triton.jit
def linear_gemv_kernel(
    input_ptr,
    weight_ptr,
    partial_ptr,
    N,
    K,
    stride_im,
    stride_ik,
    stride_wn,
    stride_wk,
    stride_pm,
    stride_pn,
    stride_pk,
    K_CHUNK,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """partial[m, sk, n] = sum over this split's k range of x[m, k] * W[n, k]; the
    caller sets BLOCK_SIZE_M == M, so the work is exactly M*N*K multiply-adds."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offs_n < N

    k_start = pid_k * K_CHUNK
    k_end = tl.minimum(k_start + K_CHUNK, K)

    for m in range(0, BLOCK_SIZE_M):
        acc = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
        for k in range(0, tl.cdiv(K_CHUNK, BLOCK_SIZE_K)):
            offs_k = k_start + k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            mask_k = offs_k < k_end
            x = tl.load(
                input_ptr + m * stride_im + offs_k * stride_ik,
                mask=mask_k,
                other=0.0,
            )
            w = tl.load(
                weight_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_k[None, :] & mask_n[:, None],
                other=0.0,
            )
            acc += tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
        tl.store(
            partial_ptr + m * stride_pm + pid_k * stride_pk + offs_n * stride_pn,
            acc,
            mask=mask_n,
        )


@triton.jit
def linear_gemv_reduce_kernel(
    partial_ptr,
    bias_ptr,
    output_ptr,
    M,
    N,
    stride_pm,
    stride_pn,
    stride_pk,
    stride_om,
    stride_on,
    stride_bn,
    SPLIT_K,
    BIAS: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """Sum the split-k partials, add bias, cast to the output dtype."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offs_n < N

    for m in range(0, M):
        acc = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
        for sk in range(0, SPLIT_K):
            acc += tl.load(
                partial_ptr + m * stride_pm + sk * stride_pk + offs_n * stride_pn,
                mask=mask_n,
                other=0.0,
            )
        if BIAS:
            acc += tl.load(bias_ptr + offs_n * stride_bn, mask=mask_n, other=0.0)
        tl.store(
            output_ptr + m * stride_om + offs_n * stride_on,
            acc.to(output_ptr.dtype.element_ty),
            mask=mask_n,
        )


@triton.jit
def linear_transpose_kernel(
    src_ptr,
    dst_ptr,
    N,
    K,
    stride_sn,
    stride_sk,
    stride_dk,
    stride_dn,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """dst (K, N) = src (N, K)^T, both read through explicit strides. Stands in for
    weight.t().contiguous(), which faults in the registered copy_ path."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)

    src_ptrs = src_ptr + offs_n[:, None] * stride_sn + offs_k[None, :] * stride_sk
    src_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
    value = tl.load(src_ptrs, mask=src_mask, other=0.0)

    dst_ptrs = dst_ptr + offs_k[:, None] * stride_dk + offs_n[None, :] * stride_dn
    dst_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
    tl.store(dst_ptrs, tl.trans(value), mask=dst_mask)


def _transpose_weight(weight):
    """Materialise a (K, N) contiguous copy of an (N, K) weight."""
    N, K = weight.shape
    out = torch.empty((K, N), device=weight.device, dtype=weight.dtype)
    block_n = 64
    block_k = 64
    grid = (triton.cdiv(N, block_n), triton.cdiv(K, block_k))
    with torch_device_fn.device(weight.device):
        linear_transpose_kernel[grid](
            weight,
            out,
            N,
            K,
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_K=block_k,
            num_warps=4,
        )
    return out


def _bias_stride(bias):
    return bias.stride(-1) if bias is not None else 0


def _may_transpose(weight, M):
    """Whether this shape is worth a (K, N) copy."""
    N, K = weight.shape
    return M * (N * K) ** 1.5 >= _TRANSPOSE_MIN_SCORE


def _linear_gemv(input_flat, weight, bias, M, K, N):
    """y = x @ W^T + b for small M, without any BLOCK_SIZE_M padding."""
    split_k = max(1, min(_GEMV_SPLIT_K, triton.cdiv(K, _GEMV_BLOCK_K)))
    k_chunk = triton.cdiv(K, split_k)

    partial = torch.empty(
        (M, split_k, N), device=input_flat.device, dtype=torch.float32
    )
    output = torch.empty((M, N), device=input_flat.device, dtype=input_flat.dtype)

    grid_partial = (triton.cdiv(N, _GEMV_BLOCK_N), split_k)
    grid_reduce = (triton.cdiv(N, _GEMV_BLOCK_N),)

    with torch_device_fn.device(input_flat.device):
        linear_gemv_kernel[grid_partial](
            input_flat,
            weight,
            partial,
            N,
            K,
            input_flat.stride(0),
            input_flat.stride(1),
            weight.stride(0),
            weight.stride(1),
            # partial is (M, split_k, N); the kernel wants (pm, pn, pk)
            partial.stride(0),
            partial.stride(2),
            partial.stride(1),
            k_chunk,
            BLOCK_SIZE_M=M,
            BLOCK_SIZE_N=_GEMV_BLOCK_N,
            BLOCK_SIZE_K=_GEMV_BLOCK_K,
            num_warps=_GEMV_NUM_WARPS,
            num_stages=_GEMV_NUM_STAGES,
        )
        linear_gemv_reduce_kernel[grid_reduce](
            partial,
            bias if bias is not None else weight,
            output,
            M,
            N,
            partial.stride(0),
            partial.stride(2),
            partial.stride(1),
            output.stride(0),
            output.stride(1),
            _bias_stride(bias),
            split_k,
            BIAS=bias is not None,
            BLOCK_SIZE_N=_GEMV_BLOCK_N,
        )
    return output


def _linear_dot(input_flat, weight, bias, M, N, K, device):
    if input_flat.dtype == torch.float32 and _may_transpose(weight, M):
        weight = _transpose_weight(weight)
        stride_wk, stride_wn = weight.stride(0), weight.stride(1)
    else:
        weight = weight.contiguous()
        stride_wk, stride_wn = weight.stride(1), weight.stride(0)

    output = torch.empty((M, N), device=device, dtype=input_flat.dtype)

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_SIZE_M"]),
        triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )

    with torch_device_fn.device(device):
        launch = linear_kernel
        launch_grid = grid
        options = {}
        if (
            _SM90_REPLAY.value or _SM90_REFINE.value
        ) and input_flat.dtype == weight.dtype == torch.bfloat16:
            while not isinstance(launch, triton.runtime.jit.JITFunction):
                launch = launch.fn
            options = dict(
                BLOCK_SIZE_M=64,
                BLOCK_SIZE_N=64,
                BLOCK_SIZE_K=32,
                num_warps=4,
                num_stages=1,
            )
            launch_grid = grid(options)
        use_sparse = (
            _SM90_REFINE.value
            and input_flat.dtype == weight.dtype == torch.bfloat16
            and 0 < M * N < 2**31
        )
        if use_sparse:
            indices = torch.empty((M * N,), dtype=torch.int32, device=device)
            count = torch.zeros((), dtype=torch.int32, device=device)
            options.update(Indices=indices, Count=count)
        launch[launch_grid](
            input_flat,
            weight,
            bias if bias is not None else weight,
            output,
            M,
            N,
            K,
            input_flat.stride(0),
            input_flat.stride(1),
            stride_wn,
            stride_wk,
            output.stride(0),
            output.stride(1),
            _bias_stride(bias),
            BIAS=bias is not None,
            **options,
        )
        if use_sparse:
            _refine_linear_candidates[(min(triton.cdiv(M * N, 32), 512),)](
                input_flat,
                weight,
                bias if bias is not None else weight,
                output,
                indices,
                count,
                N,
                K,
                input_flat.stride(0),
                input_flat.stride(1),
                stride_wn,
                stride_wk,
                _bias_stride(bias),
                bias is not None,
                32,
                num_warps=4,
            )
    return output


def linear(input, weight, bias=None):
    """
    Applies a linear transformation to the incoming data: y = xA^T + b

    Args:
        input: Input tensor of shape (*, in_features) where * means any number of
               additional dimensions, including none.
        weight: Weight tensor of shape (out_features, in_features)
        bias: Bias tensor of shape (out_features), optional

    Returns:
        Output tensor of shape (*, out_features)
    """
    logger.debug("GEMS LINEAR")

    if input.dim() == 1:
        input = input.unsqueeze(0)
        single_1d = True
    else:
        single_1d = False

    batch_dims = input.shape[:-1]
    K = input.shape[-1]
    if weight.shape[1] != K:
        raise RuntimeError(f"weight {tuple(weight.shape)} is not an (N, {K}) matrix")
    N = weight.shape[0]
    input_flat = input.view(-1, K)
    M = input_flat.shape[0]

    if input.dtype == torch.float32 and M <= _GEMV_MAX_M:
        output = _linear_gemv(input_flat, weight, bias, M, K, N)
    else:
        output = _linear_dot(input_flat, weight, bias, M, N, K, input.device)

    output = output.view(*batch_dims, N)

    if single_1d:
        output = output.squeeze(0)

    return output
