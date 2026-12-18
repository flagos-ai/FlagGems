# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""H800 native timing for benchmark/test_sparse_csr_sum.py."""

import torch

OP_NAME = "sparse_csr_sum"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        return torch.ops.aten._sparse_csr_sum.dim_dtype
    except AttributeError as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None


def grid():
    return [(1024, 1024), (4096, 512), (512, 4096)]


def key_shape(binding):
    return list(binding)


def build_inputs(binding, dtype, device):
    values = torch.randn(binding, dtype=dtype, device=device)
    mask = torch.rand(binding, device=device) < 0.3
    return ((values * mask).to_sparse_csr(), [0], True), {"dtype": dtype}


def config(binding, dtype):
    return {
        "shape": list(binding),
        "layout": "sparse_csr",
        "density": 0.3,
        "dim": [0],
        "keepdim": True,
        "dtype": str(dtype),
    }
