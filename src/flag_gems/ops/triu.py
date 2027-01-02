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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("triu"), key=["M", "N"])
@triton.jit(do_not_specialize=["diagonal"])
def triu_kernel(
    X,
    Y,
    M,
    N,
    diagonal,
    M_BLOCK_SIZE: tl.constexpr,
    N_BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    row = pid * M_BLOCK_SIZE + tl.arange(0, M_BLOCK_SIZE)[:, None]
    m_mask = row < M
    X += row * N
    Y += row * N

    for n_offset in range(0, N, N_BLOCK_SIZE):
        cols = n_offset + tl.arange(0, N_BLOCK_SIZE)[None, :]
        n_mask = cols < N
        mask = m_mask and n_mask

        x = tl.load(X + cols, mask, other=0.0)
        y = tl.where(row + diagonal <= cols, x, 0.0)
        tl.store(Y + cols, y, mask=mask)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("triu_batch"),
    key=["batch", "MN", "N", "diagonal"],
)
@triton.jit(do_not_specialize=["diagonal"])
def triu_batch_kernel(
    X,
    Y,
    batch,
    MN,
    N,
    diagonal,
    BATCH_BLOCK_SIZE: tl.constexpr,
    MN_BLOCK_SIZE: tl.constexpr,
):
    batch_id = ext.program_id(0)
    mn_id = ext.program_id(1)
    row = batch_id * BATCH_BLOCK_SIZE + tl.arange(0, BATCH_BLOCK_SIZE)[:, None]
    batch_mask = row < batch
    X += row * MN
    Y += row * MN

    cols = mn_id * MN_BLOCK_SIZE + tl.arange(0, MN_BLOCK_SIZE)[None, :]
    mn_mask = cols < MN
    mask = batch_mask and mn_mask
    x = tl.load(X + cols, mask, other=0.0)
    m = cols // N
    n = cols % N
    y = tl.where(m + diagonal <= n, x, 0.0)
    tl.store(Y + cols, y, mask=mask)


def _check_batch_contiguous(tensor, allow_zero_stride=True):
    if tensor.is_contiguous():
        return True, tensor

    dims = tensor.dim()

    if dims >= 2:
        n = tensor.size(-1)
        stride_row, stride_col = tensor.stride(-2), tensor.stride(-1)

        if not (stride_col == 1 and stride_row == n):
            return False, tensor.contiguous()

    if allow_zero_stride and dims <= 3:
        return True, tensor

    expected_stride = tensor.size(-1) * tensor.size(-2)
    for i in range(dims - 3, -1, -1):
        if (
            allow_zero_stride
            and i == 0
            and (tensor.stride(i) == 0 or tensor.size(i) == 1)
        ):
            continue

        if tensor.stride(i) != expected_stride:
            return False, tensor.contiguous()

        expected_stride *= tensor.size(i)

    return True, tensor


class TriuFunction(torch.autograd.Function):
    """Autograd node for ``triu``.

    ``aten::triu`` has no standalone ``triu_backward`` schema, so there is
    nothing for the dispatcher to register the gradient against. The FlagGems
    backward is reached by owning the differentiable path here: the
    ``_FULL_CONFIG`` entry for ``triu`` also installs an Autograd fallthrough,
    so this wrapper runs instead of ATen's ``TriuBackward0`` and its
    ``backward`` dispatches to the Triton ``triu_backward`` kernel.
    """

    @staticmethod
    def forward(ctx, input, diagonal):
        ctx.diagonal = diagonal
        return _triu_impl(input, diagonal)

    @staticmethod
    def backward(ctx, grad_output):
        from flag_gems.ops.triu_backward import triu_backward

        return triu_backward(grad_output, None, ctx.diagonal), None


def _triu_impl(A, diagonal=0):
    assert len(A.shape) > 1, "Input tensor must have at least 2 dimensions"

    can_use_directly, A_input = _check_batch_contiguous(A, allow_zero_stride=False)

    out = torch.empty(
        A.shape, dtype=A.dtype, device=A.device, memory_format=torch.contiguous_format
    )

    # Empty shapes have nothing to copy; launching a zero-sized grid (or
    # dividing by an empty M/N below) is both unnecessary and invalid.
    if A_input.numel() == 0:
        return out

    M, N = A_input.shape[-2:]

    with torch_device_fn.device(A_input.device):
        if len(A_input.shape) == 2:
            grid = lambda meta: (triton.cdiv(M, meta["M_BLOCK_SIZE"]),)
            triu_kernel[grid](A_input, out, M, N, diagonal)
        else:
            batch = int(torch.numel(A_input) / M / N)
            B = A_input.view(batch, -1)
            grid = lambda meta: (
                triton.cdiv(batch, meta["BATCH_BLOCK_SIZE"]),
                triton.cdiv(M * N, meta["MN_BLOCK_SIZE"]),
            )
            triu_batch_kernel[grid](B, out, batch, M * N, N, diagonal)
            out = out.view(A.shape)

    return out


def triu(A, diagonal=0):
    logger.debug("GEMS TRIU")

    if torch.is_grad_enabled() and A.requires_grad:
        return TriuFunction.apply(A, int(diagonal))
    return _triu_impl(A, diagonal)


def triu_(A, diagonal=0):
    logger.debug("GEMS TRIU_ (inplace)")

    assert len(A.shape) > 1, "Input tensor must have at least 2 dimensions"
    if A.numel() == 0:
        return A
    diagonal = int(diagonal)
    M, N = A.shape[-2:]

    can_use_directly, A_to_use = _check_batch_contiguous(A, allow_zero_stride=True)

    if not can_use_directly:
        logger.debug(
            "Input tensor does not satisfy contiguity requirements, "
            "using temporary tensor for computation"
        )

        result_temp = torch.empty_like(A_to_use, memory_format=torch.contiguous_format)

        with torch_device_fn.device(A.device):
            if len(A.shape) == 2:
                grid = lambda meta: (triton.cdiv(M, meta["M_BLOCK_SIZE"]),)
                triu_kernel[grid](A_to_use, result_temp, M, N, diagonal)
            else:
                batch = int(torch.numel(A) / M / N)
                B = A_to_use.view(batch, -1)
                result_temp_flat = result_temp.view(batch, -1)
                grid = lambda meta: (
                    triton.cdiv(batch, meta["BATCH_BLOCK_SIZE"]),
                    triton.cdiv(M * N, meta["MN_BLOCK_SIZE"]),
                )
                triu_batch_kernel[grid](B, result_temp_flat, batch, M * N, N, diagonal)

        A.copy_(result_temp)
    else:
        with torch_device_fn.device(A.device):
            if len(A.shape) == 2:
                grid = lambda meta: (triton.cdiv(M, meta["M_BLOCK_SIZE"]),)
                triu_kernel[grid](A, A, M, N, diagonal)
            else:
                batch = int(torch.numel(A) / M / N)
                B = A.view(batch, -1)
                grid = lambda meta: (
                    triton.cdiv(batch, meta["BATCH_BLOCK_SIZE"]),
                    triton.cdiv(M * N, meta["MN_BLOCK_SIZE"]),
                )
                triu_batch_kernel[grid](B, B, batch, M * N, N, diagonal)

    return A
