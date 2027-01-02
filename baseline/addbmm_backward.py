# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

OP_NAME = "addbmm_backward"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None


def native():
    return backward


def backward(result, inputs, gradient):
    return torch.autograd.grad(result, inputs, grad_outputs=gradient, retain_graph=True)


def grid():
    return [(2, 1, 64, 4096), (4, 32, 256, 2048), (8, 65, 127, 1025)]


def key_shape(binding):
    return list(binding[-3:-1])


@torch.enable_grad()
def build_inputs(binding, dtype, device):
    b, m, n, k = binding
    inputs = tuple(
        torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
        for shape in ((m, n), (b, m, k), (b, k, n))
    )
    result = torch.addbmm(*inputs, beta=0.75, alpha=-0.5)
    return (result, inputs, torch.randn_like(result)), {}
