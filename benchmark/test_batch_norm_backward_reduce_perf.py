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

from . import base, consts

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


# substituted / non-contract baseline: the native aten op has no device kernel
@base.torch_reference
def _substituted_batch_norm_backward_reduce(
    grad_out, input, mean, invstd, weight, input_g, weight_g, bias_g
):
    shape = [1] * grad_out.ndim
    shape[1] = -1
    reduce_dims = tuple(i for i in range(grad_out.ndim) if i != 1)
    dtype = grad_out.dtype
    xmu = input - mean.reshape(shape).to(dtype)
    invstd_r = invstd.reshape(shape).to(dtype)
    sum_dy = grad_out.sum(dim=reduce_dims) if input_g else None
    sum_dy_xmu = (grad_out * xmu).sum(dim=reduce_dims) if input_g else None
    grad_weight = (grad_out * xmu * invstd_r).sum(dim=reduce_dims) if weight_g else None
    grad_bias = grad_out.sum(dim=reduce_dims) if bias_g else None
    return sum_dy, sum_dy_xmu, grad_weight, grad_bias


class NormBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        return [
            # 3D shapes represented as [batch_size, channels, hidden_size]
            (16, 16, 64),
            (16, 32, 1024),
            (32, 64, 2048),
            # 4D shapes represented as [batch_size, channels, H, W]
            (32, 64, 56, 56),
            (64, 128, 28, 28),
            (16, 256, 14, 14),
            (8, 512, 7, 7),
        ]


def batch_norm_backward_reduce_input_fn(shape, dtype, device):
    C = shape[1]

    grad_output = torch.randn(shape, dtype=dtype, device=device)
    inp = torch.randn(shape, dtype=dtype, device=device)
    # mean and invstd must always be float32, even when input is float16
    mean = torch.randn(C, dtype=torch.float32, device=device)
    invstd = torch.randn(C, dtype=torch.float32, device=device).abs() + 0.1
    weight = torch.randn(C, dtype=dtype, device=device)

    yield grad_output, inp, mean, invstd, weight, True, True, True


@pytest.mark.batch_norm_backward_reduce
def test_batch_norm_backward_reduce():
    bench = NormBenchmark(
        input_fn=batch_norm_backward_reduce_input_fn,
        op_name="batch_norm_backward_reduce",
        torch_op=(
            _substituted_batch_norm_backward_reduce
            if IS_KUNLUNXIN
            else torch.batch_norm_backward_reduce
        ),
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems.batch_norm_backward_reduce)

    bench.run()
