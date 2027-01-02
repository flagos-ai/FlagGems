# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for unique2

Extracted from: benchmark/test_unique.py
"""

import _common
import torch

OP_NAME = "unique2"
DTYPES = [torch.int16, torch.int32, torch.int64]
IS_INPLACE = False
ATEN_NAME = "unique2"
NATIVE_UNAVAILABLE_REASON = None
BASELINE_STATUS = "IMPLEMENTED_UNVERIFIED"
BENCHMARK_SOURCES = ["benchmark/test_unique.py"]

GRID = [
    {"shape": [1024], "key": [1024]},
    {"shape": [4096], "key": [4096]},
    {"shape": [16384], "key": [16384]},
    {"shape": [65536], "key": [65536]},
    {"shape": [262144], "key": [262144]},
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
