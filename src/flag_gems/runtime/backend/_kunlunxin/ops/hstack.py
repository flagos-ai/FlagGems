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

import itertools
import logging
from typing import List, Tuple, Union

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def copy_func(x):
    return x


@triton.jit
def _hstack_three_kernel(a, b, c, out, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    # Flatten the trailing dimensions of each input into one row. Each
    # input offset advances by two additional row widths in the output.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = i + (i // WIDTH) * (2 * WIDTH)
    va = tl.load(a + i)
    vb = tl.load(b + i)
    vc = tl.load(c + i)
    tl.store(out + j, va)
    tl.store(out + j + WIDTH, vb)
    tl.store(out + j + 2 * WIDTH, vc)


def hstack(
    tensors: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]],
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN HSTACK")

    if len(tensors) == 0:
        raise RuntimeError("hstack expected a non-empty TensorList")

    if tensors[0].ndim == 0:
        tensors[0] = tensors[0].view(1)
    inp0_shape = tensors[0].shape
    out_shape = list(inp0_shape)
    inp_shapes = [inp0_shape]

    if len(inp0_shape) == 1:
        dim = 0
    else:
        dim = 1

    for tensor_num, tensor in enumerate(tensors[1:]):
        if tensor.ndim == 0:
            tensor = tensor.view(1)
        if tensor.ndim != tensors[0].ndim:
            raise RuntimeError(
                f"Tensors must have same number of dimensions: got {tensors[0].ndim} and {tensor.ndim}"
            )

        inp_shape = tensor.shape
        inp_shapes.append(inp_shape)

        for i in range(len(inp_shape)):
            if i != dim and inp_shape[i] != inp0_shape[i]:
                raise RuntimeError(
                    f"Sizes of tensors must match except in dimension {dim}. \
                        Expected size {inp0_shape[i]} but got size {inp_shape[i]} \
                        for tensor number {tensor_num + 1} in the list."
                )

    out_shape[dim] = sum(s[dim] for s in inp_shapes)

    out0 = torch.empty(out_shape, dtype=tensors[0].dtype, device=tensors[0].device)
    if out0.numel() == 0:
        return out0

    first = tensors[0]
    if (
        len(tensors) == 3
        and dim == 1
        and out0.numel() < 2**31
        and first.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and all(
            t.is_contiguous()
            and t.shape == inp0_shape
            and t.dtype == first.dtype
            and t.device == first.device
            for t in tensors
        )
    ):
        # Fuse three strided copies into a single launch when whole tiles
        # cover every input. Other shapes use the general copy path below.
        n = first.numel()
        width = n // first.shape[0]
        block = min(16384, triton.next_power_of_2(n))
        if n % block == 0 and width >= 32 and width & (width - 1) == 0:
            with torch_device_fn.device(first.device):
                _hstack_three_kernel[(n // block,)](
                    *tensors,
                    out0,
                    WIDTH=width,
                    BLOCK=block,
                    num_warps=4 if block <= 4096 else 8,
                )
            return out0

    out0_strides = out0.stride()
    out0_offsets = list(
        itertools.accumulate(
            [s[dim] * out0_strides[dim] for s in inp_shapes[:-1]], initial=0
        )
    )

    for a, out0_offset in zip(tensors, out0_offsets):
        in_view = StridedBuffer(a, a.shape, a.stride())
        out_view = StridedBuffer(out0, a.shape, out0.stride(), offset=out0_offset)
        copy_func.instantiate(a.ndim)(in_view, out0=out_view)

    return out0
