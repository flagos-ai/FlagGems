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

import contextlib
import logging

import torch
import triton
import triton.language as tl

try:
    from triton.knobs import autotuning as _autotuning_knobs
except ImportError:
    _autotuning_knobs = None

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

logger = logging.getLogger(__name__)


def _align32_capped(key):
    return 0 if key <= 0 else min(((key + 31) // 32) * 32, 4096)


@contextlib.contextmanager
def _disable_aabs_for_small_dims(M, N, K):
    if min(M, N, K) >= 16 or not hasattr(_autotuning_knobs, "adjust_block_size"):
        yield
        return
    previous = _autotuning_knobs.adjust_block_size
    _autotuning_knobs.adjust_block_size = False
    try:
        yield
    finally:
        _autotuning_knobs.adjust_block_size = previous


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("linear"),
    key=["M", "N", "K"],
    strategy=[_align32_capped, "align32", "align32"],
    warmup=5,
    rep=10,
    disable_aabs=True,
)
@triton.heuristics(runtime.get_heuristic_config("linear"))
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
    BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_z = tl.program_id(1)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    rk = pid_z * BLOCK_K + tl.arange(0, BLOCK_K)

    A = input_ptr + (ram[:, None] * stride_im + rk[None, :] * stride_ik)
    W = weight_ptr + (rk[:, None] * stride_wk + rbn[None, :] * stride_wn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if EVEN_K:
        for _ in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
            a = tl.load(A)
            b = tl.load(W)
            acc += tl.dot(a, b, allow_tf32=False)
            A += BLOCK_K * SPLIT_K * stride_ik
            W += BLOCK_K * SPLIT_K * stride_wk
    else:
        loop_num = tl.cdiv(K, BLOCK_K * SPLIT_K) - 1
        for _ in range(0, loop_num):
            a = tl.load(A)
            b = tl.load(W)
            acc += tl.dot(a, b, allow_tf32=False)
            A += BLOCK_K * SPLIT_K * stride_ik
            W += BLOCK_K * SPLIT_K * stride_wk

        _0 = tl.zeros((1, 1), dtype=output_ptr.dtype.element_ty)
        k_remaining = K - loop_num * (BLOCK_K * SPLIT_K)
        a = tl.load(A, mask=rk[None, :] < k_remaining, other=_0)
        b = tl.load(W, mask=rk[:, None] < k_remaining, other=_0)
        acc += tl.dot(a, b, allow_tf32=False)

    if BIAS:
        bias = tl.load(bias_ptr + rn * stride_bn, mask=rn < N, other=0.0)
        acc = acc + bias[None, :]

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    C = output_ptr + (rm[:, None] * stride_om + rn[None, :] * stride_on)
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    if SPLIT_K == 1:
        tl.store(C, acc.to(output_ptr.dtype.element_ty), mask=mask)
    else:
        tl.atomic_add(C, acc.to(output_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["M"])
def _iluvatar_linear_nt_kernel(
    A,
    W,
    BIAS_PTR,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_wn: tl.constexpr,
    stride_cm: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    UPGRADE_OFFS: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    else:
        ram = rm % M
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    else:
        rbn = rn % N

    rk = tl.arange(0, BLOCK_K)
    if UPGRADE_OFFS:
        a_ptrs = A + (ram[:, None].to(tl.int64) * stride_am + rk[None, :])
        w_ptrs = W + (rk[:, None] + rbn[None, :].to(tl.int64) * stride_wn)
    else:
        a_ptrs = A + (ram[:, None] * stride_am + rk[None, :])
        w_ptrs = W + (rk[:, None] + rbn[None, :] * stride_wn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            w = tl.load(w_ptrs)
        else:
            k_rem = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=rk[None, :] < k_rem, other=0.0)
            w = tl.load(w_ptrs, mask=rk[:, None] < k_rem, other=0.0)
        acc = tl.dot(a, w, acc, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    if HAS_BIAS:
        bias = tl.load(BIAS_PTR + rn, mask=rn < N, other=0.0).to(tl.float32)
        acc += bias[None, :]

    if UPGRADE_OFFS:
        c_ptrs = C + (rm[:, None].to(tl.int64) * stride_cm + rn[None, :])
    else:
        c_ptrs = C + (rm[:, None] * stride_cm + rn[None, :])

    out = acc.to(C.dtype.element_ty)
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, out)
    else:
        tl.store(c_ptrs, out, mask=(rm < M)[:, None] & (rn < N)[None, :])


@triton.jit(do_not_specialize=["M"])
def _iluvatar_linear_nt_splitk_partial(
    A,
    W,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_wn: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    else:
        ram = rm % M
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    else:
        rbn = rn % N

    total_k_iters = tl.cdiv(K, BLOCK_K)
    k_per_split = tl.cdiv(total_k_iters, SPLIT_K)
    k_start = pid_k * k_per_split
    k_end = min(k_start + k_per_split, total_k_iters)

    rk = tl.arange(0, BLOCK_K)
    k_off = k_start * BLOCK_K + rk
    a_ptrs = A + (ram[:, None] * stride_am + k_off[None, :])
    w_ptrs = W + (k_off[:, None] + rbn[None, :] * stride_wn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(k_start, k_end):
        if EVEN_K:
            a = tl.load(a_ptrs)
            w = tl.load(w_ptrs)
        else:
            k_rem = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=rk[None, :] < k_rem, other=0.0)
            w = tl.load(w_ptrs, mask=rk[:, None] < k_rem, other=0.0)
        acc = tl.dot(a, w, acc, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    p_ptrs = P + (pid_k * M * N + rm[:, None] * N + rn[None, :])
    if EVEN_M and EVEN_N:
        tl.store(p_ptrs, acc)
    else:
        tl.store(p_ptrs, acc, mask=(rm < M)[:, None] & (rn < N)[None, :])


@triton.jit(do_not_specialize=["total_elems"])
def _iluvatar_splitk_reduce_kernel(
    P,
    C,
    BIAS_PTR,
    total_elems,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_elems
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, SPLIT_K):
        acc += tl.load(P + s * total_elems + offs, mask=mask, other=0.0)
    if HAS_BIAS:
        col = offs % N
        acc += tl.load(BIAS_PTR + col, mask=mask, other=0.0).to(tl.float32)
    tl.store(C + offs, acc.to(C.dtype.element_ty), mask=mask)


def _select_iluvatar_linear_config(M: int, N: int, K: int):
    """Hardware-tuned tile & Split-K selection for Iluvatar BI-V150 (16 SMs, warp_size=64)."""
    if M <= 16:
        if K >= 2048 and N <= 4096:
            return 16, 64, 64, 4, 2, 4
        return 16, 64, 64, 4, 2, 1
    if M <= 32:
        if K >= 4096 and N <= 4096:
            return 32, 64, 64, 4, 2, 4
        return 32, 64, 64, 4, 2, 1
    if M <= 64:
        if N >= 32768:
            return 64, 128, 32, 4, 2, 1
        if N >= 8192:
            return 64, 256, 32, 8, 2, 1
        if K >= 4096 and N <= 4096:
            return 64, 64, 64, 4, 2, 2
        return 64, 128, 64, 8, 2, 1
    if M <= 128:
        return 64, 128, 64, 8, 2, 1
    if M <= 512:
        return 128, 128, 64, 8, 2, 1
    if M >= 1024 and (N >= 4096 or K >= 4096 or N == 2048):
        return 256, 256, 32, 8, 2, 1
    return 128, 128, 32, 8, 2, 1


def linear_nt_dispatch(
    a_2d: torch.Tensor, weight: torch.Tensor, bias=None, out: torch.Tensor = None
):
    M, K = a_2d.shape
    N = weight.shape[0]
    if out is None:
        out = torch.empty((M, N), device=a_2d.device, dtype=a_2d.dtype)
    if M == 0 or N == 0:
        return out
    if K == 0:
        if bias is not None:
            out.copy_(bias.unsqueeze(0).expand(M, N))
        else:
            out.zero_()
        return out

    bm, bn, bk, nw, ns, sk = _select_iluvatar_linear_config(M, N, K)
    if K <= bk:
        sk = 1
    has_bias = bias is not None
    bias_ptr = bias if has_bias else weight
    even_m = M % bm == 0
    even_n = N % bn == 0
    even_k = K % bk == 0
    upgrade_offs = max(M * K, N * K, M * N) >= (1 << 30)

    with torch_device_fn.device(a_2d.device), _disable_aabs_for_small_dims(M, N, K):
        if sk == 1 or upgrade_offs:
            grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
            _iluvatar_linear_nt_kernel[grid](
                a_2d,
                weight,
                bias_ptr,
                out,
                M,
                N,
                K,
                a_2d.stride(0),
                weight.stride(0),
                out.stride(0),
                HAS_BIAS=has_bias,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                GROUP_M=8,
                EVEN_M=even_m,
                EVEN_N=even_n,
                EVEN_K=even_k,
                UPGRADE_OFFS=upgrade_offs,
                num_warps=nw,
                num_stages=ns,
            )
        else:
            partials = torch.empty((sk, M, N), device=a_2d.device, dtype=torch.float32)
            grid_p = (triton.cdiv(M, bm) * triton.cdiv(N, bn), sk)
            grid_r = (triton.cdiv(M * N, 512),)
            _iluvatar_linear_nt_splitk_partial[grid_p](
                a_2d,
                weight,
                partials,
                M,
                N,
                K,
                a_2d.stride(0),
                weight.stride(0),
                SPLIT_K=sk,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                EVEN_M=even_m,
                EVEN_N=even_n,
                EVEN_K=even_k,
                num_warps=nw,
                num_stages=ns,
            )
            _iluvatar_splitk_reduce_kernel[grid_r](
                partials,
                out,
                bias_ptr,
                M * N,
                N,
                SPLIT_K=sk,
                HAS_BIAS=has_bias,
                BLOCK=512,
                num_warps=4,
            )
    return out


def linear(input, weight, bias=None):
    logger.debug("GEMS_ILUVATAR LINEAR")

    input_dim = input.dim()
    if input_dim == 1:
        input = input.unsqueeze(0)
        single_1d = True
    else:
        single_1d = False

    batch_dims = input.shape[:-1]
    batch_size = 1
    for dim in batch_dims:
        batch_size *= dim
    M = batch_size
    K = input.shape[-1]
    if weight.shape[1] != K:
        raise RuntimeError(f"weight {tuple(weight.shape)} is not an (N, {K}) matrix")
    N = weight.shape[0]

    if isinstance(weight, torch.nn.Parameter):
        weight = weight.as_subclass(torch.Tensor)

    if M == 0 or N == 0:
        output = torch.empty((*batch_dims, N), device=input.device, dtype=input.dtype)
        return output.squeeze(0) if single_1d else output

    if (
        input.device == weight.device
        and input.dtype == weight.dtype
        and input.dtype in (torch.float16, torch.bfloat16)
        and (
            bias is None or (bias.device == input.device and bias.dtype == input.dtype)
        )
        and not (
            torch.is_grad_enabled()
            and (
                input.requires_grad
                or weight.requires_grad
                or (bias is not None and bias.requires_grad)
            )
        )
    ):
        if input.stride(-1) != 1 or (input.ndim > 2 and not input.is_contiguous()):
            input_flat = input.contiguous().view(M, K)
        else:
            input_flat = input.view(M, K)
        weight_c = weight if weight.is_contiguous() else weight.contiguous()
        bias_c = (
            (bias if bias.is_contiguous() else bias.contiguous())
            if bias is not None
            else None
        )
        output = linear_nt_dispatch(input_flat, weight_c, bias_c)
        output = output.view(*batch_dims, N)
        if single_1d:
            output = output.squeeze(0)
        return output

    input_flat = input.reshape(M, K)
    weight = weight.contiguous()
    output = torch.empty((M, N), device=input.device, dtype=input.dtype)
    if K == 0:
        if bias is not None:
            output.copy_(bias.unsqueeze(0).expand(M, N))
        else:
            output.zero_()
        output = output.view(*batch_dims, N)
        return output.squeeze(0) if single_1d else output

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
        META.get("SPLIT_K", 1),
    )

    with torch_device_fn.device(input.device), _disable_aabs_for_small_dims(M, N, K):
        linear_kernel[grid](
            input_flat,
            weight,
            bias if bias is not None else weight,
            output,
            M,
            N,
            K,
            input_flat.stride(0),
            input_flat.stride(1),
            weight.stride(0),
            weight.stride(1),
            output.stride(0),
            output.stride(1),
            bias.stride(0) if bias is not None else 0,
            BIAS=bias is not None,
            GROUP_M=8,
            SPLIT_K=1,
        )

    output = output.view(*batch_dims, N)
    if single_1d:
        output = output.squeeze(0)
    return output
