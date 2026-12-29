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
from triton.ops.matmul_perf_model import early_config_prune, estimate_matmul_time

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to, libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@triton.jit
def _accumulate_dot(
    accumulator,
    a,
    b,
    IS_FP64: tl.constexpr,
):
    if IS_FP64:
        a = a.to(tl.float32)
        b = b.to(tl.float32)
    return accumulator + tl.dot(a, b, allow_tf32=False)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm"),
    key=["M", "N", "K", "stride_am", "stride_bk"],
    strategy=["align32", "align32", "align32", "align32", "align32"],
    prune_configs_by={
        "early_config_prune": early_config_prune,
        "perf_model": estimate_matmul_time,
        "top_k": 64,
    },
    warmup=5,
    rep=10,
    flagtune_op_name="addmm",
)
@triton.heuristics(
    {
        "EVEN_K": lambda args: args["K"] % (args["BLOCK_K"] * args["SPLIT_K"]) == 0,
        "UPGRADE": lambda args: math.ceil(
            (args["M"] * args["N"]) / (args["BLOCK_M"] * args["BLOCK_N"])
        ).bit_length()
        > 31,
        "UPGRADE_A_OFFS": lambda args: math.ceil(args["M"] * args["K"]).bit_length()
        > 31,
        "UPGRADE_B_OFFS": lambda args: math.ceil(args["K"] * args["N"]).bit_length()
        > 31,
        "UPGRADE_C_OFFS": lambda args: math.ceil(args["M"] * args["N"]).bit_length()
        > 31,
    }
)
@triton.jit(do_not_specialize=["alpha", "beta"])
def addmm_kernel(
    A,
    B,
    i_ptr,
    C,
    alpha,
    beta,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_im,
    stride_in,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    UPGRADE: tl.constexpr,
    UPGRADE_A_OFFS: tl.constexpr,
    UPGRADE_B_OFFS: tl.constexpr,
    UPGRADE_C_OFFS: tl.constexpr,
    BIAS_IS_VECTOR: tl.constexpr,
    BIAS_IS_SCALAR: tl.constexpr,
    HAS_K: tl.constexpr,
    IS_FP64: tl.constexpr = False,
):
    # SPLIT_K only feeds the Triton matmul perf model; the grid carries no
    # reduction-split dimension, so a split would silently drop partial sums.
    tl.static_assert(SPLIT_K == 1, "addmm_kernel requires SPLIT_K == 1")

    # int64 index math is expensive here, so widen only when the tile count or
    # an operand's element count can overflow int32.
    # Consecutive programs must advance along N: a resident wave then streams B
    # as whole contiguous rows, while advancing along M streams row-major A as
    # one BLOCK_K-wide fragment per row. Both issue the same number of SME loads,
    # but the latter measures ~7% lower DRAM read efficiency and costs ~7% once
    # the working set outgrows the 16MB LLC; below that either order is equal.
    if UPGRADE:
        pid = ext.program_id(0)
    else:
        pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Mask out-of-range rows/columns instead of wrapping with modulo and
    # telling the compiler that wrapped offsets are contiguous/multiples.
    # Those hints are false when a tile crosses M or N (for example M=1,
    # N=4) and can make a wider top_k shortlist select a miscompiled config.
    mask_m = offs_m < M
    mask_n = offs_n < N
    if UPGRADE_A_OFFS:
        ram = offs_m.to(tl.int64)
    else:
        ram = offs_m
    if UPGRADE_B_OFFS:
        rbn = offs_n.to(tl.int64)
    else:
        rbn = offs_n

    a_ptrs = A + ram[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + rbn[None, :] * stride_bn

    if IS_FP64:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if HAS_K:
        if EVEN_K:
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
                accumulator = _accumulate_dot(
                    accumulator,
                    a,
                    b,
                    IS_FP64,
                )
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
        else:
            loop_num = tl.cdiv(K, BLOCK_K) - 1
            for k in range(0, loop_num):
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
                accumulator = _accumulate_dot(
                    accumulator,
                    a,
                    b,
                    IS_FP64,
                )
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk

            k_remaining = K - loop_num * BLOCK_K
            a = tl.load(
                a_ptrs,
                mask=mask_m[:, None] & (offs_k[None, :] < k_remaining),
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=mask_n[None, :] & (offs_k[:, None] < k_remaining),
                other=0.0,
            )
            accumulator = _accumulate_dot(
                accumulator,
                a,
                b,
                IS_FP64,
            )

    if UPGRADE_C_OFFS:
        offs_cm = offs_m.to(tl.int64)
        offs_cn = offs_n.to(tl.int64)
    else:
        offs_cm = offs_m
        offs_cn = offs_n

    mask = (offs_m < M)[:, None] & (offs_n < N)[None, :]
    # PyTorch ignores bias, including NaN and Inf values, when beta is zero.
    if beta == 0:
        result = accumulator * alpha
    else:
        if BIAS_IS_VECTOR:
            bias = tl.load(
                i_ptr + offs_cn * stride_in,
                mask=offs_n < N,
                other=0.0,
            )[None, :]
        elif BIAS_IS_SCALAR:
            bias = tl.load(i_ptr)
        else:
            i_ptrs = i_ptr + offs_cm[:, None] * stride_im + offs_cn[None, :] * stride_in
            bias = tl.load(i_ptrs, mask=mask, other=0.0)
        result = accumulator * alpha + bias.to(accumulator.dtype) * beta

    c_ptrs = C + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    tl.store(c_ptrs, result.to(C.dtype.element_ty), mask=mask)


def _addmm_impl(bias, mat1, mat2, out, beta, alpha):
    assert mat1.shape[1] == mat2.shape[0], "Incompatible dimensions"
    assert broadcastable_to(
        bias.shape, (mat1.shape[0], mat2.shape[1])
    ), "Incompatible input shape"
    M, K = mat1.shape
    _, N = mat2.shape

    # Preserve row- and column-contiguous matrices; materialize general views.
    if mat1.stride(0) > 1 and mat1.stride(1) > 1:
        mat1 = mat1.contiguous()
    # The tuned row-major-B path can miscompute when B's row stride is not
    # vector-aligned or N is narrower than the smallest BLOCK_N. Materialize
    # those layouts as column-major, matching the transposed-B cases that pass.
    # Keep large aligned row-major B (including N=K=4096) on the fast path.
    if (
        mat2.stride(1) == 1
        and mat2.stride(0) > 1
        and (N < 32 or mat2.stride(0) % 16 != 0)
    ):
        mat2 = mat2.t().contiguous().t()
    if out is None:
        out = torch.empty((M, N), device=mat1.device, dtype=mat1.dtype)
    else:
        assert out.shape == (M, N), "Incompatible output shape"

    # Keep vector/scalar bias compact; broadcast strides cover other valid shapes.
    bias_is_vector = bias.ndim == 1 and bias.shape[0] == N
    bias_is_scalar = not bias_is_vector and bias.numel() == 1
    if bias_is_vector:
        bias_stride_m = 0
        bias_stride_n = bias.stride(0)
    elif bias_is_scalar:
        bias_stride_m = 0
        bias_stride_n = 0
    else:
        bias = bias.broadcast_to(out.shape)
        bias_stride_m = bias.stride(0)
        bias_stride_n = bias.stride(1)
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    with torch_device_fn.device(mat1.device):
        addmm_kernel[grid](
            mat1,
            mat2,
            bias,
            out,
            alpha,
            beta,
            M,
            N,
            K,
            mat1.stride(0),
            mat1.stride(1),
            mat2.stride(0),
            mat2.stride(1),
            bias_stride_m,
            bias_stride_n,
            out.stride(0),
            out.stride(1),
            BIAS_IS_VECTOR=bias_is_vector,
            BIAS_IS_SCALAR=bias_is_scalar,
            HAS_K=K > 0,
            IS_FP64=mat1.dtype == torch.float64,
        )
    return out


def addmm(bias, mat1, mat2, *, beta=1, alpha=1):
    logger.debug(
        "GEMS_ILUVATAR ADDMM, [shape info]: [-, %s, %s, %s](batch, M, N, K), "
        "[A column-major]: %s, [B column-major]: %s, [bias column-major]: %s",
        mat1.shape[0],
        mat2.shape[1],
        mat1.shape[1],
        mat1.stride(0) == 1,
        mat2.stride(0) == 1,
        bias.ndim > 0 and bias.stride(0) == 1,
    )
    return _addmm_impl(bias, mat1, mat2, None, beta, alpha)


def addmm_out(bias, mat1, mat2, *, beta=1, alpha=1, out=None):
    logger.debug(
        "GEMS_ILUVATAR ADDMM_OUT, [shape info]: [-, %s, %s, %s](batch, M, N, K), "
        "[A column-major]: %s, [B column-major]: %s, [bias column-major]: %s",
        mat1.shape[0],
        mat2.shape[1],
        mat1.shape[1],
        mat1.stride(0) == 1,
        mat2.stride(0) == 1,
        bias.ndim > 0 and bias.stride(0) == 1,
    )
    return _addmm_impl(bias, mat1, mat2, out, beta, alpha)


def addmm_dtype(bias, mat1, mat2, out_dtype, *, beta=1, alpha=1):
    logger.debug("GEMS_ILUVATAR ADDMM_DTYPE")
    out = torch.empty(
        (mat1.shape[0], mat2.shape[1]),
        device=mat1.device,
        dtype=out_dtype,
    )
    return addmm_dtype_out(bias, mat1, mat2, out_dtype, beta=beta, alpha=alpha, out=out)


def addmm_dtype_out(bias, mat1, mat2, out_dtype, *, beta=1, alpha=1, out):
    logger.debug("GEMS_ILUVATAR ADDMM_DTYPE_OUT")
    if mat1.dtype != mat2.dtype:
        raise RuntimeError(
            f"mat1 and mat2 must have the same dtype, but got {mat1.dtype} and {mat2.dtype}"
        )
    if out.dtype != out_dtype:
        raise RuntimeError(
            "out_dtype must be the same as the dtype of the provided out tensor"
        )
    if not (
        out_dtype == mat1.dtype
        or (
            out_dtype == torch.float32 and mat1.dtype in (torch.float16, torch.bfloat16)
        )
    ):
        raise RuntimeError(
            "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs"
        )
    if bias.dtype != out_dtype and bias.dtype != mat1.dtype:
        raise RuntimeError("self dtype must match either out_dtype or mat1 dtype")

    # beta=0 must not read bias; otherwise cast it directly to the output dtype.
    bias_c = bias if beta == 0 else bias.to(out_dtype)
    return addmm_out(bias_c, mat1, mat2, beta=beta, alpha=alpha, out=out)
