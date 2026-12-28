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
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as extension

from flag_gems import runtime
from flag_gems.ops.mul import mul
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend import heuristics_config_utils as _hcu
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as tle

from .bmm import (
    ResourcePrunedGemmTuner,
    _column_gemv_kernel,
    _launch_column_gemv,
    _launch_narrow_gemv,
    _launch_narrow_pack,
    _launch_nt_gemm,
    _launch_tiled_gemm,
    _make_gemv_tuner,
    _make_tiled_gemm_tuner,
    _narrow_gemv_kernel,
    _prune_column_gemv,
    _prune_direct_nt_configs,
    _prune_narrow_gemv,
    _prune_tiled_gemm_configs,
    _select_direct_nt_tile,
    _select_rectangular_tile,
    _use_column_gemv,
    _use_narrow_gemv,
    _use_narrow_pack,
    _use_nt_gemm,
    bmm,
    bmm_split_kernel,
)

logger = logging.getLogger(__name__)


_BADDBMM_CONFIGS = runtime.get_tuned_config("baddbmm")
_BADDBMM_EXPAND_PATH = str(
    Path(__file__).resolve().parent.parent / "baddbmm_ascend_expand.yaml"
)


def _prune_baddbmm_default_configs(configs, named_args, **kwargs):
    if len(configs) > len(_BADDBMM_CONFIGS):
        return [
            c
            for c in configs
            if max(
                c.kwargs["TILE_M"] * c.kwargs["TILE_N"],
                c.kwargs["TILE_M"] * c.kwargs["TILE_K"],
                c.kwargs["TILE_N"] * c.kwargs["TILE_K"],
            )
            <= 1048576
        ]
    args = {**named_args, **kwargs}
    A = args["A"]
    M, N, K = args["M"], args["N"], args["K"]
    if (
        A.dtype != torch.bfloat16
        or A.shape[0] != 1
        or not args["BIAS_IS_VECTOR"]
        or M < 256
        or K < 256
    ):
        return configs

    target = None
    if N >= 4096:
        target = (128, 256, 256)
    elif N >= 1024 and K >= 4096:
        target = (256, 128, 256)
    if target is None:
        return configs

    selected = [
        config
        for config in configs
        if (
            config.kwargs["TILE_M"],
            config.kwargs["TILE_N"],
            config.kwargs["TILE_K"],
        )
        == target
    ]
    return selected or configs


def prune_910c_baddbmm_short_k(k, tile_k, stages):
    """Avoid 910C L0C conflicts when a pipelined K tile exceeds the reduction."""
    return stages >= 2 and tile_k > k


class _BaddBMMFlagTuneTuner(ResourcePrunedGemmTuner):
    default_prune = staticmethod(_prune_baddbmm_default_configs)
    prune_910c_bf16 = staticmethod(prune_910c_baddbmm_short_k)


@libentry()
@libtuner(
    configs=_BADDBMM_CONFIGS,
    key=[
        "M",
        "N",
        "K",
        "BATCH",
        "DOT_PAD_ONLY_K",
        "BIAS_IS_VECTOR",
        "bias_batch_stride",
        "bias_M_stride",
        "bias_N_stride",
    ],
    warmup=5,
    rep=5,
    use_cuda_graph=True,
    flagtune_op_name="baddbmm",
    flagtune_expand_op_name="baddbmm_ascend",
    flagtune_yaml_path=_BADDBMM_EXPAND_PATH,
    flagtune_op_id="flaggems/baddbmm",
    flagtune_variant="batched_gemm",
    policy=_BaddBMMFlagTuneTuner,
)
@triton.heuristics(_hcu.HEURISTICS_CONFIGS["baddbmm"])
@triton.jit(do_not_specialize=["alpha", "beta"])
def baddbmm_kernel(
    A,
    B,
    O,
    bias,
    alpha,
    beta,
    M,
    N,
    K,
    BATCH: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DOT_PAD_ONLY_K: tl.constexpr,
    BIAS_IS_VECTOR: tl.constexpr,
    DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr,
    DIVISIBLE_K: tl.constexpr,
    bias_batch_stride: tl.constexpr,
    bias_M_stride: tl.constexpr,
    bias_N_stride: tl.constexpr,
):
    grid_m = tl.cdiv(M, TILE_M)
    grid_n = tl.cdiv(N, TILE_N)
    logical_tiles = grid_m * grid_n * BATCH
    for program in range(tle.program_id(0), logical_tiles, tle.num_programs(0)):
        pid_b = program // (grid_m * grid_n)
        pid = program % (grid_m * grid_n)
        A += pid_b * M * K
        B += pid_b * K * N
        O += pid_b * M * N
        bias += pid_b * bias_batch_stride

        if GROUP_M == 1:
            pid_m = pid % grid_m
            pid_n = pid // grid_m
        else:
            width = grid_n * GROUP_M
            group_id = pid // width
            inner_id = pid % width
            group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
            pid_m = group_id * GROUP_M + inner_id % group_size
            pid_n = inner_id // group_size

        offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
        offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
        offs_k = tl.arange(0, TILE_K)

        if not DIVISIBLE_M:
            mask_m = offs_m < M
        if not DIVISIBLE_N:
            mask_n = offs_n < N

        a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]
        o_ptrs = O + offs_m[:, None] * N + offs_n[None, :]

        num_iters = tl.cdiv(K, TILE_K)
        accumulator = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
        for _ in range(num_iters):
            if DIVISIBLE_K:
                if DIVISIBLE_M:
                    mask_a = None
                else:
                    mask_a = mask_m[:, None]
                if DIVISIBLE_N:
                    mask_b = None
                else:
                    mask_b = mask_n[None, :]
            else:
                mask_k = offs_k < K
                if DIVISIBLE_M:
                    mask_a = mask_k[None, :]
                else:
                    mask_a = mask_m[:, None] & mask_k[None, :]
                if DIVISIBLE_N:
                    mask_b = mask_k[:, None]
                else:
                    mask_b = mask_k[:, None] & mask_n[None, :]
            a = tl.load(a_ptrs, mask=mask_a)
            b = tl.load(b_ptrs, mask=mask_b)
            if DOT_PAD_ONLY_K:
                extension.compile_hint(a, "dot_pad_only_k")
                extension.compile_hint(b, "dot_pad_only_k")
            accumulator += tl.dot(a, b, allow_tf32=False)
            offs_k += TILE_K
            a_ptrs += TILE_K
            b_ptrs += TILE_K * N

        if DIVISIBLE_M and DIVISIBLE_N:
            mask_c = None
        else:
            mask_c = True
            if not DIVISIBLE_M:
                mask_c &= offs_m[:, None] < M
            if not DIVISIBLE_N:
                mask_c &= offs_n[None, :] < N

        if BIAS_IS_VECTOR:
            bias_ptrs = bias + offs_n * bias_N_stride
            if DIVISIBLE_N:
                bi = tl.load(bias_ptrs)[None, :]
            else:
                bi = tl.load(bias_ptrs, mask=offs_n < N, other=0.0)[None, :]
        else:
            bias_ptrs = (
                bias + offs_m[:, None] * bias_M_stride + offs_n[None, :] * bias_N_stride
            )
            bi = tl.load(bias_ptrs, mask=mask_c)
        # PyTorch ignores bias, including NaN and Inf values, when beta is zero.
        if beta == 0:
            out = accumulator * alpha
        else:
            out = accumulator * alpha + bi * beta
        o = out.to(bi.dtype)
        tl.store(o_ptrs, o, mask=mask_c)


def _broadcast_strides(tensor, shape):
    """Return strides for a broadcast view without materializing the output."""
    if tensor.ndim > len(shape):
        raise RuntimeError("bias cannot be broadcast to the baddbmm output shape")
    padded_shape = (1,) * (len(shape) - tensor.ndim) + tuple(tensor.shape)
    padded_strides = (0,) * (len(shape) - tensor.ndim) + tensor.stride()
    strides = []
    for source_size, source_stride, target_size in zip(
        padded_shape, padded_strides, shape
    ):
        if source_size == target_size:
            strides.append(source_stride)
        elif source_size == 1:
            strides.append(0)
        else:
            raise RuntimeError("bias cannot be broadcast to the baddbmm output shape")
    return tuple(strides)


def _launch_baddbmm_gemm(bias, A, B, out, alpha, beta):
    batch, M, K = A.shape
    N = out.shape[-1]
    bias_batch_stride, bias_M_stride, bias_N_stride = _broadcast_strides(
        bias, out.shape
    )
    bias_is_vector = bias.ndim == 1 and bias.shape[0] == N
    dot_pad_only_k = (
        A.dtype == torch.bfloat16
        and batch == 1
        and M >= 256
        and N >= 128
        and N % 16 == 0
        and K >= 128
    )

    grid = lambda meta: (
        min(
            triton.cdiv(M, meta["TILE_M"]) * triton.cdiv(N, meta["TILE_N"]) * batch,
            65535,
        ),
    )
    with torch_device_fn.device(A.device):
        baddbmm_kernel[grid](
            A,
            B,
            out,
            bias,
            alpha,
            beta,
            M,
            N,
            K,
            BATCH=batch,
            bias_batch_stride=bias_batch_stride,
            bias_M_stride=bias_M_stride,
            bias_N_stride=bias_N_stride,
            DOT_PAD_ONLY_K=dot_pad_only_k,
            BIAS_IS_VECTOR=bias_is_vector,
            enable_auto_blockify=False,
        )
    return out


baddbmm_tiled_kernel = _make_tiled_gemm_tuner(
    "baddbmm", "tiled_gemm", _prune_tiled_gemm_configs, yaml_path=_BADDBMM_EXPAND_PATH
)
baddbmm_direct_nt_kernel = _make_tiled_gemm_tuner(
    "baddbmm",
    "direct_nt_tiled",
    _prune_direct_nt_configs,
    yaml_path=_BADDBMM_EXPAND_PATH,
)
baddbmm_column_gemv_kernel = _make_gemv_tuner(
    _column_gemv_kernel,
    "baddbmm",
    "column_gemv",
    _prune_column_gemv,
    yaml_path=_BADDBMM_EXPAND_PATH,
)
baddbmm_narrow_gemv_kernel = _make_gemv_tuner(
    _narrow_gemv_kernel,
    "baddbmm",
    "narrow_gemv",
    _prune_narrow_gemv,
    yaml_path=_BADDBMM_EXPAND_PATH,
)


def _dense_forward_tile(a, b):
    tile = _select_rectangular_tile(a, b, rectangular_nn=False)
    batch, m, k = a.shape
    n = b.shape[-1]
    if (
        tile is not None
        or a.dtype != b.dtype
        or a.dtype not in (torch.float16, torch.bfloat16)
        or not b.is_contiguous()
        or b.shape != (batch, k, n)
        or batch < 8
        or not (256 <= n <= 512 and n % 256 == 0)
        or not (2048 <= k <= 4096 and k % 256 == 0)
    ):
        return tile
    # Larger batches supply enough tiles to use a wide RHS load.
    if 32 <= m <= 64 and m % 32 == 0:
        return 32, 256, 256, 1, True
    if 256 <= m <= 1024 and m % 128 == 0:
        return 128, 256, 256, 1, True
    return None


def _select_baddbmm_route(bias, a, b, *, alpha=1, beta=1):
    batch, m, _ = a.shape
    n = b.shape[-1]
    if not (
        alpha == beta == 1
        and bias.shape == (batch, m, n)
        and bias.dtype == a.dtype
        and bias.is_contiguous()
    ):
        return "batched_gemm", None
    if _use_nt_gemm(a, b):
        return "direct_nt", None
    tile = _dense_forward_tile(a, b)
    if tile is not None:
        return ("split_k" if tile[3] > 1 else "fixed_tile"), tile
    if _use_column_gemv(a, b):
        return "column_gemv", None
    if _use_narrow_gemv(a, b, materialize_rhs=True):
        return "narrow_gemv", None
    if _use_narrow_pack(a, b, materialize_rhs=True):
        return "packed_rhs", None
    tile = _select_direct_nt_tile(a, b)
    if tile is not None:
        return "direct_nt_tiled", tile
    return "batched_gemm", None


class BaddbmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bias, A, B, beta, alpha):
        logger.debug("GEMS_ASCEND BADDBMM_FORWARD")

        assert A.ndim == 3 and B.ndim == 3, "Both the tensors must be 3-D"
        assert A.shape[0] == B.shape[0], "Batch dim mismatch"
        assert A.shape[2] == B.shape[1], "K dim mismatch"
        batch, M, K = A.shape
        _, _, N = B.shape
        out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
        if batch == 0 or M == 0 or N == 0 or K == 0:
            _broadcast_strides(bias, (batch, M, N))
            ctx.save_for_backward(A, B, bias)
            ctx.alpha = alpha
            ctx.beta = beta
            if batch == 0 or M == 0 or N == 0:
                return out
            if beta == 0:
                return out.zero_()
            expanded = bias.broadcast_to((batch, M, N))
            return out.copy_(expanded if beta == 1 else mul(expanded, beta))
        A = A.contiguous()
        route, tile = _select_baddbmm_route(bias, A, B, alpha=alpha, beta=beta)
        # Direct NT and tiled routes consume the original RHS strides.
        if route != "direct_nt" and tile is None:
            B = B.contiguous()

        ctx.save_for_backward(A, B, bias)
        ctx.alpha = alpha
        ctx.beta = beta
        if route == "direct_nt":
            return _launch_nt_gemm(A, B, out, bias, tuner=baddbmm_tiled_kernel)
        if tile is not None:
            tuner = (
                baddbmm_direct_nt_kernel
                if route == "direct_nt_tiled"
                else baddbmm_tiled_kernel
            )
            return _launch_tiled_gemm(
                A, B, out, tile, bias, tuner=tuner, split_tuner=bmm_split_kernel
            )
        if route == "column_gemv":
            return _launch_column_gemv(
                A, B, out, bias, tuner=baddbmm_column_gemv_kernel
            )
        if route == "narrow_gemv":
            return _launch_narrow_gemv(
                A, B, out, bias, tuner=baddbmm_narrow_gemv_kernel
            )
        if route == "packed_rhs":
            return _launch_narrow_pack(A, B, out, bias)

        return _launch_baddbmm_gemm(bias, A, B, out, alpha, beta)

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_ASCEND BADDBMM_BACKWARD")
        A, B, bias = ctx.saved_tensors

        grad_A = None
        grad_B = None
        grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_bias = compute_bias_grad(grad_output, ctx.beta, bias)
        if ctx.needs_input_grad[1]:
            grad_A = compute_A_grad(grad_output, B, ctx.alpha)
        if ctx.needs_input_grad[2]:
            grad_B = compute_B_grad(A, grad_output, ctx.alpha)

        return grad_bias, grad_A, grad_B, None, None


def compute_bias_grad(d_output, beta, bias):
    if d_output.shape == bias.shape:
        return mul(d_output, beta)
    # Round only once after reducing all broadcast dimensions.
    if d_output.dtype in (torch.float16, torch.bfloat16):
        d_output = d_output.float()
    return mul(d_output.sum_to_size(bias.shape), beta).to(bias.dtype)


def compute_A_grad(d_output, B, alpha):
    B_T = B.transpose(1, 2).contiguous()
    if B.dtype == torch.float16:
        Bcopy = B_T.to(torch.float32)
        dcopye = d_output.to(torch.float32)
        mul1 = bmm(dcopye, Bcopy)
        grad_A = mul(mul1, alpha)
        grad_A = grad_A.to(torch.float16)
    else:
        mul1 = bmm(d_output, B_T)
        grad_A = mul(mul1, alpha)
    return grad_A


def compute_B_grad(A, d_output, alpha):
    A_T = A.transpose(1, 2).contiguous()
    if A.dtype == torch.float16:
        Acopy = A_T.to(torch.float32)
        dcopye = d_output.to(torch.float32)
        mul2 = bmm(Acopy, dcopye)
        grad_B = mul(mul2, alpha)
        grad_B = grad_B.to(torch.float16)
    else:
        mul2 = bmm(A_T, d_output)
        grad_B = mul(mul2, alpha)
    return grad_B


def baddbmm(bias, A, B, beta=1.0, alpha=1.0):
    logger.debug("GEMS_ASCEND BADDBMM")
    return BaddbmmFunction.apply(
        bias.contiguous(),
        A.contiguous(),
        B,
        beta,
        alpha,
    )
