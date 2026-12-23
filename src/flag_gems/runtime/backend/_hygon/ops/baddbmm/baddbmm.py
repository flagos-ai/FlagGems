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

"""Hygon baddbmm entry points and kernel dispatch."""

import logging
from contextlib import nullcontext

import torch
import triton
from torch.autograd.function import once_differentiable

from flag_gems.ops.sum import sum_dim
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.libentry import LibTunerRunMode

from ..bmm.bmm import check_out_autograd, copy_tensor
from ..bmm.gemm import launch_compact_gemm, make_compact_gemm_tuner
from ..bmm.splitk import (
    launch_small_splitk,
    make_small_splitk_tuner,
    small_splitk_count,
)
from .kernels import (
    _bias_kernel,
    _pack_b,
    _small_contiguous_baddbmm,
    matmul_tuner,
    packed_tuner,
)

logger = logging.getLogger(__name__)

_SMALL_SPLITK_TUNER = make_small_splitk_tuner("baddbmm")
_COMPACT_TUNER = make_compact_gemm_tuner("baddbmm")


def _algorithm(batch, m, n, k, dtype):
    packed = (
        dtype in (torch.float16, torch.bfloat16)
        and batch == 1
        and m >= 4096
        and n >= 1024
        and k >= 1024
    )
    return "packed" if packed else "matmul"


def _validate(bias, a, b):
    a_shape, b_shape = a.shape, b.shape
    if (
        len(a_shape) != 3
        or len(b_shape) != 3
        or a_shape[0] != b_shape[0]
        or a_shape[2] != b_shape[1]
    ):
        raise RuntimeError("baddbmm expects compatible batches of matrices")
    dtype = a.dtype
    if dtype != b.dtype or dtype != bias.dtype:
        raise RuntimeError("baddbmm expects all inputs to have the same dtype")
    device = a.device
    if device != b.device or device != bias.device:
        raise RuntimeError("baddbmm expects all inputs on the same device")
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(
            "Hygon baddbmm supports float16, bfloat16 and float32"
        )
    shape = (a_shape[0], a_shape[1], b_shape[2])
    bias_shape = bias.shape
    if bias_shape == shape:
        return shape, bias.stride()
    if len(bias_shape) > 3:
        raise RuntimeError("baddbmm bias is not broadcastable to the output")
    sizes = (1,) * (3 - len(bias_shape)) + tuple(bias_shape)
    strides = (0,) * (3 - len(bias_shape)) + bias.stride()
    if any(size != 1 and size != target for size, target in zip(sizes, shape)):
        raise RuntimeError("baddbmm bias is not broadcastable to the output")
    strides = tuple(0 if size == 1 else stride for size, stride in zip(sizes, strides))
    return shape, strides


def _launch(bias, a, b, beta, alpha, out, bias_strides):
    batch, m, k = a.shape
    n = b.shape[2]
    if not batch or not m or not n:
        return out
    device = a.device
    guard = (
        nullcontext()
        if torch_device_fn.current_device() == device.index
        else torch_device_fn.device(device)
    )
    with guard:
        if k == 0 or alpha == 0:
            _bias_kernel[(triton.cdiv(m * n, 256), batch)](
                bias, out, m, n, *bias_strides, *out.stride(), beta, 256
            )
            return out
        splits = small_splitk_count(batch, m, n, k, a.dtype)
        if splits:
            launch_small_splitk(
                a,
                b,
                out,
                bias,
                alpha,
                beta,
                splits=splits,
                bias_strides=bias_strides,
                tuner=_SMALL_SPLITK_TUNER,
            )
            return out
        if (
            alpha == beta == 1
            and matmul_tuner.fn._run_mode == LibTunerRunMode.NORMAL
            and launch_compact_gemm(a, b, out, bias, tuner=_COMPACT_TUNER)
        ):
            return out
        algorithm = _algorithm(batch, m, n, k, a.dtype)
        b_strides = b.stride()
        if algorithm == "packed":
            packed_strides = (n * k, 1, k)
            if b_strides != packed_strides or b.data_ptr() % 16:
                packed = torch.empty((batch, n, k), device=b.device, dtype=b.dtype)
                _pack_b[(triton.cdiv(k, 64), triton.cdiv(n, 64), batch)](
                    b, packed, n, k, *b_strides, num_warps=4
                )
                b = packed
            b_strides = packed_strides
        tuner = packed_tuner if algorithm == "packed" else matmul_tuner
        tuner[
            lambda meta: (
                triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),
                batch,
            )
        ](
            a,
            b,
            bias,
            out,
            m,
            n,
            k,
            *a.stride(),
            *b_strides,
            *bias_strides,
            *out.stride(),
            alpha,
            beta,
            BATCH=batch,
        )
    return out


def _forward_checked(bias, a, b, beta, alpha, shape, bias_strides):
    batch, m, n = shape
    k = a.shape[2]
    if (
        0 < min(batch, m, n, k)
        and max(m, n, k) <= 512
        and batch * max(m * k, k * n, m * n) < 2**31
        and alpha == beta == 1
        and bias.shape == shape
        and a.is_contiguous()
        and bias.is_contiguous()
        and (b.is_contiguous() or b.stride() == (k * n, 1, k))
        and torch_device_fn.current_device() == a.device.index
    ):
        out = torch.empty(shape, device=a.device, dtype=a.dtype)
        fp32 = a.dtype == torch.float32
        tn = 32 if fp32 else 64
        _small_contiguous_baddbmm[(triton.cdiv(m, 32) * triton.cdiv(n, tn), batch)](
            a,
            b,
            bias,
            out,
            m,
            n,
            k,
            batch,
            tn,
            not b.is_contiguous(),
            num_warps=4 if fp32 else 2,
            num_stages=2,
            matrix_instr_nonkdim=16,
        )
        return out
    out = (
        torch.empty_like(bias, memory_format=torch.contiguous_format)
        if bias.shape == shape
        else torch.empty(shape, dtype=a.dtype, device=a.device)
    )
    return _launch(bias, a, b, beta, alpha, out, bias_strides)


def _bias_gradient(grad, bias_shape, beta):
    if grad.numel() == 0:
        out = grad.new_empty(bias_shape)
        return copy_tensor(out, out, zero=True)

    shape = (1,) * (grad.ndim - len(bias_shape)) + bias_shape
    dims = [i for i, (src, dst) in enumerate(zip(grad.shape, shape)) if src != dst]
    if not dims:
        return copy_tensor(grad.view(bias_shape), grad.new_empty(bias_shape), beta)

    kept = [i for i in range(grad.ndim) if i not in dims]
    grad = grad.permute(*kept, *dims)
    # Match ATen: scale each gradient in its dtype before summing broadcast axes.
    if beta != 1 or not grad.is_contiguous():
        grad = copy_tensor(grad, grad.new_empty(grad.shape), beta)
    rows = grad.view(-1, grad.shape[len(kept) :].numel())
    return sum_dim(rows, dim=(1,)).view(bias_shape)


def _matmul_gradient(a, b, alpha):
    out = torch.empty(
        (a.shape[0], a.shape[1], b.shape[2]), device=a.device, dtype=a.dtype
    )
    # A zero beta makes the bias pointer unused. Apply alpha before casting.
    return _launch(out, a, b, 0, alpha, out, (0, 0, 0))


class _Baddbmm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bias, a, b, beta, alpha, metadata):
        ctx.save_for_backward(a, b)
        ctx.bias_shape = tuple(bias.shape)
        ctx.alpha, ctx.beta = alpha, beta
        return _forward_checked(bias, a, b, beta, alpha, *metadata)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        need_bias, need_a, need_b = ctx.needs_input_grad[:3]
        dbias = _bias_gradient(grad, ctx.bias_shape, ctx.beta) if need_bias else None
        da = _matmul_gradient(grad, b.transpose(1, 2), ctx.alpha) if need_a else None
        db = _matmul_gradient(a.transpose(1, 2), grad, ctx.alpha) if need_b else None
        return dbias, da, db, None, None, None


def baddbmm(bias, A, B, beta=1.0, alpha=1.0):
    logger.debug("GEMS_HYGON BADDBMM")
    metadata = _validate(bias, A, B)
    # ATen redispatches its AutogradCUDA forward below ADInplaceOrView.
    # The public Gems API supplies its own backward when called directly.
    if (
        torch.is_grad_enabled()
        and (bias.requires_grad or A.requires_grad or B.requires_grad)
        and not torch._C._dispatch_tls_is_dispatch_key_excluded(
            torch._C.DispatchKey.ADInplaceOrView
        )
    ):
        return _Baddbmm.apply(bias, A, B, beta, alpha, metadata)
    return _forward_checked(bias, A, B, beta, alpha, *metadata)


def baddbmm_out(bias, A, B, *, beta=1.0, alpha=1.0, out):
    logger.debug("GEMS_HYGON BADDBMM_OUT")
    shape, bias_strides = _validate(bias, A, B)
    check_out_autograd("baddbmm", bias, A, B, out)
    if out.shape != shape or out.dtype != A.dtype or out.device != A.device:
        raise RuntimeError(
            "baddbmm.out expects the output shape, dtype and device to match"
        )
    if any(torch._C._overlaps(out, x) for x in (bias, A, B)):
        result = _forward_checked(bias, A, B, beta, alpha, shape, bias_strides)
        return copy_tensor(result, out)
    return _launch(bias, A, B, beta, alpha, out, bias_strides)
