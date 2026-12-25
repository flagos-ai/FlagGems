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

"""Shared native-autograd baseline for slow-convolution backward benchmarks."""

import torch


def make_input_fn(forward, cases):
    def input_fn(shape, dtype, device):
        input_shape, weight_shape, kernel_size, stride, padding, dilation = shape
        input = torch.randn(input_shape, dtype=dtype, device=device, requires_grad=True)
        weight = torch.randn(
            weight_shape, dtype=dtype, device=device, requires_grad=True
        )
        output = forward(
            input,
            weight,
            list(kernel_size),
            stride=list(stride),
            padding=list(padding),
            dilation=list(dilation),
        )
        grad_output = torch.randn_like(output)
        plan = {
            "inputs": (input, weight),
            "output": output,
            "args": (list(kernel_size), list(stride), list(padding), list(dilation)),
        }
        yield input, weight, grad_output, {"plan": plan}

    return input_fn


def native_callback(input, weight, grad_output, *, plan):
    return torch.autograd.grad(plan["output"], plan["inputs"], grad_output)


def make_gems_callback(backward):
    def gems_callback(input, weight, grad_output, *, plan):
        kernel_size, stride, padding, dilation = plan["args"]
        return backward(
            grad_output, input, weight, kernel_size, stride, padding, dilation
        )

    return gems_callback
