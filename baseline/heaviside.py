# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

OP_NAME = "heaviside"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None


def evaluate(inp, values, out=None):
    if out is None:
        return torch.ops.aten.heaviside.default(inp, values)
    return torch.ops.aten.heaviside.out(inp, values, out=out)


def native():
    return evaluate


def grid():
    return [
        (shape, variant)
        for shape in (
            (64, 64),
            (4096, 4096),
            (64, 512, 512),
            (1073741824,),
            (1024, 1024, 1024),
        )
        for variant in ("default", "out")
    ]


def key_shape(binding):
    shape, variant = binding
    return f"{list(shape)}:{variant}"


def build_inputs(binding, dtype, device):
    shape, variant = binding
    x = torch.randn(shape, dtype=dtype, device=device)
    values = torch.randn_like(x)
    args = (x, values, torch.empty_like(x)) if variant == "out" else (x, values)
    return args, {}
