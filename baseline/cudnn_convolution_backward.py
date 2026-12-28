# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

OP_NAME = "cudnn_convolution_backward"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None


CUDNN_CONV_BACKWARD_CASES = [
    ((1, 16, 8, 8), (16, 16, 3, 3), (1, 1), (1, 1), (1, 1), 1),
    ((2, 16, 10, 10), (8, 16, 3, 3), (1, 1), (0, 0), (1, 1), 1),
    ((2, 16, 8, 8), (16, 8, 3, 3), (2, 1), (1, 1), (1, 1), 2),
    ((2, 16, 6, 6, 6), (16, 16, 3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), 1),
]


def cudnn_convolution_backward_torch_op(
    grad_output,
    inp,
    weight,
    padding,
    stride,
    dilation,
    groups,
    benchmark,
    deterministic,
    allow_tf32,
):
    # Only grad_input is compared; ATen's backward also returns grad_weight.
    inp = inp.detach().requires_grad_(True)
    out = torch.cudnn_convolution(
        inp,
        weight,
        padding=padding,
        stride=stride,
        dilation=dilation,
        groups=groups,
        benchmark=benchmark,
        deterministic=deterministic,
        allow_tf32=allow_tf32,
    )
    (grad_input,) = torch.autograd.grad(out, inp, grad_output)
    return grad_input


def native():
    return torch.enable_grad()(cudnn_convolution_backward_torch_op)


def grid():
    return list(CUDNN_CONV_BACKWARD_CASES)


def key_shape(binding):
    return str(binding)


def build_inputs(binding, dtype, device):
    shape, weight_shape, stride, padding, dilation, groups = binding
    spatial = [
        (n + 2 * p - d * (k - 1) - 1) // s + 1
        for n, p, d, k, s in zip(shape[2:], padding, dilation, weight_shape[2:], stride)
    ]

    def make(dims):
        return torch.randn(dims, dtype=dtype, device=device)

    return (
        make((shape[0], weight_shape[0], *spatial)),
        make(shape),
        make(weight_shape),
        list(padding),
        list(stride),
        list(dilation),
        groups,
        False,
        False,
        False,
    ), {}
