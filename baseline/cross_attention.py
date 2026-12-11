# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for cross_attention

Extracted from: benchmark/test_cross_attention.py
"""

import _common
import torch

OP_NAME = "cross_attention"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
ATEN_NAME = "cross_attention"
NATIVE_UNAVAILABLE_REASON = None
BASELINE_STATUS = "IMPLEMENTED_UNVERIFIED"
BENCHMARK_SOURCES = ["benchmark/test_cross_attention.py"]

GRID = [
    {"shape": [4, 8, 1024, 64, 1024], "key": [4, 8, 1024, 64, 1024]},
    {"shape": [4, 8, 1024, 128, 1024], "key": [4, 8, 1024, 128, 1024]},
    {"shape": [4, 8, 2048, 64, 256], "key": [4, 8, 2048, 64, 256]},
    {"shape": [4, 8, 2048, 128, 256], "key": [4, 8, 2048, 128, 256]},
    {"shape": [4, 8, 17, 64, 1030], "key": [4, 8, 17, 64, 1030]},
    {"shape": [4, 8, 17, 128, 1030], "key": [4, 8, 17, 128, 1030]},
    {"shape": [2, 4, 512, 128, 612], "key": [2, 4, 512, 128, 612]},
    {"shape": [2, 4, 1024, 64, 1034], "key": [2, 4, 1024, 64, 1034]},
    {"shape": [2, 4, 2048, 32, 2048], "key": [2, 4, 2048, 32, 2048]},
    {"shape": [2, 4, 4096, 16, 4096], "key": [2, 4, 4096, 16, 4096]},
    {"shape": [2, 4, 4001, 32, 4001], "key": [2, 4, 4001, 32, 4001]},
    {"shape": [2, 4, 4001, 64, 4096], "key": [2, 4, 4001, 64, 4096]},
    {"shape": [2, 4, 4096, 128, 4000], "key": [2, 4, 4096, 128, 4000]},
    {"shape": [1, 2, 8192, 16, 8202], "key": [1, 2, 8192, 16, 8202]},
    {"shape": [1, 2, 8192, 32, 8192], "key": [1, 2, 8192, 32, 8192]},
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
