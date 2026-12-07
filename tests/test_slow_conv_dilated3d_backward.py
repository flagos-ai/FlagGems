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


@pytest.mark.slow_conv_dilated3d_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation",
    [
        ((1, 2, 6, 8, 8), (3, 3, 3), (2, 2, 2), (1, 1, 1), (2, 2, 2)),
        ((1, 2, 8, 8, 8), (3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_slow_conv_dilated3d_backward(
    shape, kernel_size, stride, padding, dilation, dtype
):
    # the composed weight gradient is a matmul; disable TF32 so fp32 keeps
    # its full precision (same pattern as test_chain_matmul.py)
    saved_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        _run_slow_conv_dilated3d_backward(
            shape, kernel_size, stride, padding, dilation, dtype
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved_tf32


def _run_slow_conv_dilated3d_backward(
    shape, kernel_size, stride, padding, dilation, dtype
):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    w = torch.randn(
        (2, 2, *kernel_size), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    out = torch.ops.aten.slow_conv_dilated3d(
        x,
        w,
        list(kernel_size),
        stride=list(stride),
        padding=list(padding),
        dilation=list(dilation),
    )

    out_grad = torch.randn_like(out)

    # native autograd reference on CPU in fp64 (the accelerator path can hit
    # a cuDNN engine selection error for this op class)
    cpu_x = x.detach().cpu().double().requires_grad_(True)
    cpu_w = w.detach().cpu().double().requires_grad_(True)
    cpu_out = torch.ops.aten.slow_conv_dilated3d(
        cpu_x,
        cpu_w,
        list(kernel_size),
        stride=list(stride),
        padding=list(padding),
        dilation=list(dilation),
    )
    cpu_grad = out_grad.cpu().double()
    ref_grads = torch.autograd.grad(cpu_out, (cpu_x, cpu_w), cpu_grad)

    gi, gw = flag_gems.slow_conv_dilated3d_backward(
        out_grad, x, w, list(kernel_size), list(stride), list(padding), list(dilation)
    )
    utils.gems_assert_close(gi, ref_grads[0], dtype, atol=_atol(dtype))
    utils.gems_assert_close(gw, ref_grads[1], dtype, atol=_atol(dtype))
