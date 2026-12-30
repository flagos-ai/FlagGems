# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

OP_NAME = "sparse_addmm_backward"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None


def native():
    return backward


def backward(result, inputs, gradient):
    return torch.autograd.grad(result, inputs, grad_outputs=gradient, retain_graph=True)


def grid():
    return [
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
        (4096, 4096, 4096),
        (4096, 1024, 4096),
        (4096, 256, 4096),
    ]


def key_shape(binding):
    return list(binding[-3:-1])


@torch.enable_grad()
def build_inputs(binding, dtype, device):
    m, n, k = binding
    values = torch.randn((m, k), dtype=dtype, device=device)
    mask = torch.rand((m, k), device=device) > 0.9
    left = (values * mask).to_sparse_csr().requires_grad_()
    right = torch.randn((k, n), device=device, dtype=dtype, requires_grad=True)
    bias = torch.randn((m, n), device=device, dtype=dtype, requires_grad=True)
    inputs = (bias, left, right)
    if dtype in (torch.float16, torch.bfloat16):
        result = torch.ops.aten._sparse_addmm.default(*(x.float() for x in inputs)).to(
            dtype
        )
    else:
        result = torch.ops.aten._sparse_addmm.default(*inputs)
    return (result, inputs, torch.randn_like(result)), {}
