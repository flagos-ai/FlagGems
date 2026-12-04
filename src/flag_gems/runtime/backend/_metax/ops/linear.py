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
import contextlib
import copy
import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

try:
    from triton.knobs import autotuning as _autotuning_knobs
except ImportError:  # older triton / flagtree builds without knobs
    _autotuning_knobs = None

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

logger = logging.getLogger(__name__)


def _align32_capped(key):
    return 0 if key <= 0 else min(((key + 31) // 32) * 32, 4096)


@contextlib.contextmanager
def _disable_aabs_for_small_dims(M, N, K):
    """Temporarily disable FlagTree AABS when a dimension is smaller than a tile.

    AABS shrinks a tl.load-driven BLOCK to next_power_of_2(shape), down to 1,
    whenever the shape is smaller than the block. For M/N/K below 16 it lowers
    the tiles feeding tl.dot below the tensor-core minimum, and the MetaX
    backend then fails to compile the kernel (assertion "tn and tk not meet
    conditon" in MACAMmaEncodingAttr::composeSharedLayoutForOperand). Keep the
    configured block sizes for such shapes.
    """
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

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    input_ptrs = input_ptr + (offs_m[:, None] * stride_im + offs_k[None, :] * stride_ik)

    weight_ptrs = weight_ptr + (
        offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        mask_k = offs_k < (K - k * BLOCK_SIZE_K)
        input_mask = mask_m[:, None] & mask_k[None, :]

        a = tl.load(input_ptrs, mask=input_mask, other=0.0)

        weight_mask = mask_k[:, None] & mask_n[None, :]

        b = tl.load(weight_ptrs, mask=weight_mask, other=0.0)

        accumulator += tl.dot(a, b, allow_tf32=False)

        input_ptrs += BLOCK_SIZE_K * stride_ik
        weight_ptrs += BLOCK_SIZE_K * stride_wk

    output_ptrs = output_ptr + (
        offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    )

    output_mask = mask_m[:, None] & mask_n[None, :]

    if BIAS:
        bias_ptrs = bias_ptr + offs_n * stride_bn
        bias = tl.load(bias_ptrs, mask=mask_n, other=0.0)
        accumulator = accumulator + bias

    output = accumulator.to(output_ptr.dtype.element_ty)
    tl.store(output_ptrs, output, mask=output_mask)


@triton.jit(do_not_specialize=["M"])
def _metax_linear_nt_kernel(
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
    UPGRADE_A: tl.constexpr,
    UPGRADE_W: tl.constexpr,
    UPGRADE_C: tl.constexpr,
    pipeline: tl.constexpr,
    scenario: tl.constexpr,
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
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    else:
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)

    rk = tl.arange(0, BLOCK_K)
    if UPGRADE_A:
        a_ptrs = A + (ram[:, None].to(tl.int64) * stride_am + rk[None, :])
    else:
        a_ptrs = A + (ram[:, None] * stride_am + rk[None, :])
    if UPGRADE_W:
        w_ptrs = W + (rk[:, None] + rbn[None, :].to(tl.int64) * stride_wn)
    else:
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

    if UPGRADE_C:
        c_ptrs = C + (rm[:, None].to(tl.int64) * stride_cm + rn[None, :])
    else:
        c_ptrs = C + (rm[:, None] * stride_cm + rn[None, :])

    out = acc.to(C.dtype.element_ty)
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, out)
    else:
        tl.store(c_ptrs, out, mask=(rm < M)[:, None] & (rn < N)[None, :])


@triton.jit(do_not_specialize=["M"])
def _metax_linear_nt_splitk_partial(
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
    pipeline: tl.constexpr,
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
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    else:
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)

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
def _metax_splitk_reduce_kernel(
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


def _select_metax_linear_config(M: int, N: int, K: int):
    """Hardware-tuned cpasync & two-step Split-K selection for MetaX C500 (104 SMs, 64 KiB smem)."""
    if M <= 16:
        if N >= 32768:
            return 16, 128, 64, "cpasync", "", 4, 4, 1
        if N >= 8192:
            return 16, 64, 64, "cpasync", "", 4, 4, 1
        if K >= 4096:
            return 16, 64, 64, "basic", "", 2, 4, 4
        return 16, 64, 64, "basic", "", 2, 4, 2
    if M <= 32:
        if N >= 32768:
            return 32, 128, 64, "cpasync", "", 4, 4, 1
        if N >= 8192:
            return 32, 64, 64, "cpasync", "", 4, 4, 1
        if K >= 4096:
            return 32, 64, 64, "basic", "", 2, 4, 4
        return 32, 64, 64, "cpasync", "", 4, 4, 1
    if M <= 64:
        if N >= 8192:
            return 64, 128, 64, "cpasync", "", 4, 4, 1
        if K >= 4096 and N <= 4096:
            return 64, 64, 64, "basic", "", 2, 4, 4
        return 64, 64, 64, "cpasync", "", 4, 4, 1
    if M <= 256:
        if K >= 4096 and N <= 4096 and M <= 128:
            return 64, 64, 64, "cpasync", "unroll", 4, 4, 1
        return 128, 64, 64, "cpasync", "unroll", 4, 4, 1
    if M >= 8192 and K >= 4096:
        return 256, 256, 32, "basic", "fullstage", 2, 8, 1
    return 128, 128, 64, "cpasync", "unroll", 4, 4, 1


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

    bm, bn, bk, pipe, scen, ns, nw, sk = _select_metax_linear_config(M, N, K)
    if K <= bk:
        sk = 1
    if M > 256 and (M % bm) != 0 and out.stride(0) == N and out.stride(1) == 1:
        m_main = (M // bm) * bm
        linear_nt_dispatch(a_2d[:m_main], weight, bias, out[:m_main])
        linear_nt_dispatch(a_2d[m_main:], weight, bias, out[m_main:])
        return out
    has_bias = bias is not None
    bias_ptr = bias if has_bias else weight
    even_m = M % bm == 0
    even_n = N % bn == 0
    even_k = K % bk == 0
    upgrade_a = (M * a_2d.stride(0)) >= (1 << 31)
    upgrade_w = (N * weight.stride(0)) >= (1 << 31)
    upgrade_c = (M * out.stride(0)) >= (1 << 31)

    with torch_device_fn.device(a_2d.device), _disable_aabs_for_small_dims(M, N, K):
        if sk == 1 or upgrade_a or upgrade_w or upgrade_c:
            grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
            _metax_linear_nt_kernel[grid](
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
                UPGRADE_A=upgrade_a,
                UPGRADE_W=upgrade_w,
                UPGRADE_C=upgrade_c,
                pipeline=pipe,
                scenario=scen,
                num_stages=ns,
                num_warps=nw,
            )
        else:
            partials = torch.empty((sk, M, N), device=a_2d.device, dtype=torch.float32)
            grid_p = (triton.cdiv(M, bm) * triton.cdiv(N, bn), sk)
            grid_r = (triton.cdiv(M * N, 512),)
            _metax_linear_nt_splitk_partial[grid_p](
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
                pipeline=pipe,
                num_stages=ns,
                num_warps=nw,
            )
            _metax_splitk_reduce_kernel[grid_r](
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


@lru_cache(maxsize=1)
def _small_fp32_entry():
    """Use an independent tuner without modifying the default candidate list."""
    configs = copy.deepcopy(
        runtime.get_tuned_config("linear")
        + runtime.get_tuned_config("linear_small_fp32")
    )
    return libentry()(
        libtuner(
            configs=configs,
            key=["M", "N", "K"],
            strategy=["align32", "align32", "align32"],
            warmup=5,
            rep=10,
        )(linear_kernel.jit_function)
    )


def _use_small_fp32_entry(input, weight, bias, rows):
    # This is a measured shape/dtype region, not a model-name selection.
    return (
        0 < rows <= 1024
        and input.device.type == "cuda"
        and input.device == weight.device
        and input.dtype == weight.dtype == torch.float32
        and (
            bias is None or (bias.device == input.device and bias.dtype == input.dtype)
        )
        and input.is_contiguous()
        and weight.is_contiguous()
        and tuple(weight.shape)
        in {(3072, 1024), (1024, 1024), (4096, 1024), (1024, 4096)}
        and not (
            torch.is_grad_enabled()
            and (
                input.requires_grad
                or weight.requires_grad
                or (bias is not None and bias.requires_grad)
            )
        )
    )


@lru_cache(maxsize=1)
def _small_bf16_entry():
    """Tune BF16 small-M Linear against a short list of narrow-N tiles only."""
    configs = copy.deepcopy(runtime.get_tuned_config("linear_small_bf16"))
    return libentry()(
        libtuner(
            configs=configs,
            key=["M", "N", "K"],
            strategy=["align32", "align32", "align32"],
            warmup=5,
            rep=10,
        )(linear_kernel.jit_function)
    )


def _use_small_bf16_entry(input, weight, bias, rows):
    # Measured BF16 decode region; the default pool has no BLOCK_SIZE_N < 64.
    return (
        0 < rows <= 16
        and input.device.type == "cuda"
        and input.device == weight.device
        and input.dtype == weight.dtype == torch.bfloat16
        and (
            bias is None or (bias.device == input.device and bias.dtype == input.dtype)
        )
        and input.is_contiguous()
        and weight.is_contiguous()
        and not (
            torch.is_grad_enabled()
            and (
                input.requires_grad
                or weight.requires_grad
                or (bias is not None and bias.requires_grad)
            )
        )
    )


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
    logger.debug("GEMS_METAX LINEAR")

    if input.dim() == 1:
        # Single 1D input: treat as (1, in_features)
        input = input.unsqueeze(0)
        single_1d = True
    else:
        single_1d = False

    # Flatten batch dimensions: (*, in_features) -> (batch, in_features)
    batch_dims = input.shape[:-1]
    M = 1
    for dim in batch_dims:
        M *= dim
    K = input.shape[-1]  # in_features
    if weight.shape[1] != K:
        raise RuntimeError(f"weight {tuple(weight.shape)} is not an (N, {K}) matrix")
    N = weight.shape[0]  # out_features

    if (
        input.device.type == "cuda"
        and input.device == weight.device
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
        w_tensor = (
            weight.as_subclass(torch.Tensor)
            if isinstance(weight, torch.nn.Parameter)
            else weight
        )
        if input.stride(-1) != 1 or (input.ndim > 2 and not input.is_contiguous()):
            in_2d = input.contiguous().view(M, K)
        else:
            in_2d = input.view(M, K)
        w_contig = w_tensor if w_tensor.is_contiguous() else w_tensor.contiguous()
        b_contig = (
            (bias if bias.is_contiguous() else bias.contiguous())
            if bias is not None
            else None
        )
        output = linear_nt_dispatch(in_2d, w_contig, b_contig)
        output = output.view(*batch_dims, N)
        if single_1d:
            output = output.squeeze(0)
        return output

    # Flatten input: (*, K) -> (M, K)
    input_flat = input.view(M, K)

    entry = (
        _small_fp32_entry()
        if not single_1d and _use_small_fp32_entry(input, weight, bias, M)
        else (
            _small_bf16_entry()
            if not single_1d and _use_small_bf16_entry(input, weight, bias, M)
            else linear_kernel
        )
    )
    # Accept ordinary Parameter subclasses through the same public ATen API.
    # Keep the original Parameter and its loader metadata on the owning layer.
    if isinstance(weight, torch.nn.Parameter):
        weight = weight.as_subclass(torch.Tensor)
    # Ensure weight is contiguous and properly shaped
    weight = weight.contiguous()

    # Allocate output
    output = torch.empty((M, N), device=input.device, dtype=input.dtype)

    if M == 0 or N == 0:
        output = output.view(*batch_dims, N)
        return output.squeeze(0) if single_1d else output

    # Launch kernel
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_SIZE_M"]),
        triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )

    with torch_device_fn.device(input.device), _disable_aabs_for_small_dims(M, N, K):
        entry[grid](
            input_flat,
            weight,
            bias if bias is not None else weight,  # Pass dummy ptr if no bias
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
        )

    # Reshape output: (M, N) -> (*, N)
    output = output.view(*batch_dims, N)

    # If original input was 1D, squeeze the batch dim
    if single_1d:
        output = output.squeeze(0)

    return output
