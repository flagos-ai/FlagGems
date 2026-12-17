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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _atol(dtype):
    # fp16/bf16 accumulate in fp32 through the composed path while the
    # reference computes in the storage dtype, so the low-precision cases need
    # a looser absolute tolerance than the fp32 default (same convention as
    # test_slow_conv_transpose3d.py).
    return 2e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4


@pytest.mark.slow_conv_transpose3d_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, output_padding, dilation",
    [
        ((1, 2, 4, 4, 4), (2, 2, 2), (2, 2, 2), (1, 1, 1), (1, 1, 1), (1, 1, 1)),
        ((1, 2, 5, 5, 5), (3, 3, 3), (1, 1, 1), (1, 1, 1), (0, 0, 0), (1, 1, 1)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_slow_conv_transpose3d_backward(
    shape, kernel_size, stride, padding, output_padding, dilation, dtype
):
    saved_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        x = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
        w = torch.randn(
            (shape[1], 3, *kernel_size),
            dtype=dtype,
            device=flag_gems.device,
            requires_grad=True,
        )

        out = torch.ops.aten.slow_conv_transpose3d(
            x,
            w,
            list(kernel_size),
            stride=list(stride),
            padding=list(padding),
            output_padding=list(output_padding),
            dilation=list(dilation),
        )
        out_grad = torch.randn_like(out)

        cpu_x = x.detach().cpu().double().requires_grad_(True)
        cpu_w = w.detach().cpu().double().requires_grad_(True)
        cpu_out = torch.ops.aten.slow_conv_transpose3d(
            cpu_x,
            cpu_w,
            list(kernel_size),
            stride=list(stride),
            padding=list(padding),
            output_padding=list(output_padding),
            dilation=list(dilation),
        )
        cpu_grad = out_grad.cpu().double()
        ref_grads = torch.autograd.grad(cpu_out, (cpu_x, cpu_w), cpu_grad)

        gi, gw = flag_gems.slow_conv_transpose3d_backward(
            out_grad,
            x,
            w,
            list(kernel_size),
            list(stride),
            list(padding),
            list(dilation),
        )
        # the input gradient sums 27 taps, so scale the tolerance by the
        # kernel's tap count (repo conv-backward convention)
        taps = kernel_size[0] * kernel_size[1] * kernel_size[2]
        utils.gems_assert_close(
            gi, ref_grads[0], dtype, atol=_atol(dtype), reduce_dim=taps
        )
        utils.gems_assert_close(gw, ref_grads[1], dtype, atol=_atol(dtype))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved_tf32
