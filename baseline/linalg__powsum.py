# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

OP_NAME = "linalg__powsum"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None


def native():
    return getattr(torch.ops.aten.linalg__powsum, "default", None)


def grid():
    return [
        (shape, order)
        for shape in ((1024,), (256, 256), (1024, 1024), (64, 512, 256))
        for order in (1, 2, 3)
    ]


def key_shape(binding):
    shape, order = binding
    return [*shape, order]


def build_inputs(binding, dtype, device):
    shape, order = binding
    dim = None if len(shape) == 1 else [-1]
    return (torch.randn(shape, dtype=dtype, device=device), order, dim, False), {}
