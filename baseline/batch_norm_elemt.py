# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for batch_norm_elemt

Extracted from: benchmark/test_batch_norm_elemt.py
"""

import _common
import torch

OP_NAME = "batch_norm_elemt"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
ATEN_NAME = "batch_norm_elemt"
NATIVE_UNAVAILABLE_REASON = None
BASELINE_STATUS = "IMPLEMENTED_UNVERIFIED"
BENCHMARK_SOURCES = ["benchmark/test_batch_norm_elemt.py"]

GRID = [
    {"shape": [2, 64, 112, 112], "key": [2, 64, 112, 112]},
    {"shape": [8, 128, 56, 56], "key": [8, 128, 56, 56]},
    {"shape": [16, 256, 28, 28], "key": [16, 256, 28, 28]},
    {"shape": [32, 512, 14, 14], "key": [32, 512, 14, 14]},
    {"shape": [64, 1024, 7, 7], "key": [64, 1024, 7, 7]},
    {"shape": [128, 256, 32, 32], "key": [128, 256, 32, 32]},
    {"shape": [4, 32, 8, 8, 8], "key": [4, 32, 8, 8, 8]},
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
