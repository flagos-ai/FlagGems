# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for sparse_sum

Extracted from: benchmark/test_sparse_sum.py
"""

import _common
import torch

OP_NAME = "sparse_sum"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
ATEN_NAME = "sparse_sum"
NATIVE_UNAVAILABLE_REASON = None
BASELINE_STATUS = "IMPLEMENTED_UNVERIFIED"
BENCHMARK_SOURCES = ["benchmark/test_sparse_sum.py"]

GRID = [
    {"shape": [128, 128], "key": [128, 128]},
    {"shape": [512, 512], "key": [512, 512]},
    {"shape": [2048, 2048], "key": [2048, 2048]},
    {"shape": [4096, 4096], "key": [4096, 4096]},
    {"shape": [1024, 4096], "key": [1024, 4096]},
    {"shape": [4096, 256], "key": [4096, 256]},
]


def native():
    """Resolve the native callable."""
    global NATIVE_UNAVAILABLE_REASON
    op, reason = _common.resolve(ATEN_NAME)
    NATIVE_UNAVAILABLE_REASON = reason
    return op


def grid():
    return list(GRID)


def build_inputs(binding, dtype, device):
    shape = binding["shape"]
    # Generate input based on benchmark's input_fn
    args = (_common.randn_like_dtype(shape, dtype, device),)
    kwargs = {}
    return args, kwargs


def key_shape(binding):
    return binding["key"]


def config(binding, dtype):
    args, kwargs = build_inputs(binding, dtype, "meta")
    return _common.config_from_call(args, kwargs)
