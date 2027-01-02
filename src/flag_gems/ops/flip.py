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
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def copy_func(x):
    return x


class FlipFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, dims):
        ctx.dims = dims
        return _flip_impl(A, dims)

    @staticmethod
    def backward(ctx, grad_output):
        return _flip_impl(grad_output, ctx.dims), None


def flip(A: torch.Tensor, dims) -> torch.Tensor:
    logger.debug("GEMS FLIP")
    if torch.is_grad_enabled() and A.requires_grad:
        return FlipFunction.apply(A, tuple(dims))
    return _flip_impl(A, dims)


@triton.jit
def _reverse_prefix(src, dst, n, INNER: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Reverse the order of complete rows, keeping lanes within a row.
    if INNER == 1:
        j = n - 1 - i
    else:
        j = n - INNER - (i // INNER) * INNER + i % INNER
    value = tl.load(src + j, i < n, 0)
    tl.store(dst + i, value, i < n)


def _flip_impl(A: torch.Tensor, dims) -> torch.Tensor:
    strides = list(A.stride())
    flip_dims_b = [False for _ in A.stride()]
    for dim in dims:
        assert (
            dim >= -A.dim() and dim < A.dim()
        ), "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
            -A.dim(), A.dim() - 1, dim
        )
        assert not flip_dims_b[
            dim
        ], "dim {} appears multiple times in the list of dims".format(dim)
        flip_dims_b[dim] = True
    n = 0
    offset = 0
    for i in range(len(flip_dims_b)):
        if flip_dims_b[i] and A.size(i) > 1 and A.stride(i) != 0:
            offset += strides[i] * (A.shape[i] - 1)
            strides[i] = -strides[i]
            n += 1
    if n == 0 or A.numel() <= 1:
        return A.clone()
    out = torch.empty_like(A)
    if (
        runtime.device.vendor_name == "iluvatar"
        and A.is_contiguous()
        and not (A.is_neg() or A.is_conj() or A.is_complex())
        and A.numel() < 2**31
        and all(flip_dims_b[:n])
        and not any(flip_dims_b[n:])
    ):
        # Leading contiguous dimensions collapse to one reversed axis.
        with runtime.torch_device_fn.device(A.device):
            _reverse_prefix[(triton.cdiv(A.numel(), 1024),)](
                A, out, A.numel(), A.stride(n - 1), 1024
            )
        return out
    # a flipped view of A
    flipped_A = StridedBuffer(A, strides=strides, offset=offset)

    # TODO: flip op can have a custom task simplification method, but we skip it now and just use A's rank.
    overload = copy_func.instantiate(A.ndim)
    overload(flipped_A, out0=out)
    return out
