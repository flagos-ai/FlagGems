# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for nll_loss_backward

Extracted from: benchmark/test_nll_loss.py
"""

import _common
import torch

OP_NAME = "nll_loss_backward"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
ATEN_NAME = "nll_loss_backward"
NATIVE_UNAVAILABLE_REASON = None
BASELINE_STATUS = "IMPLEMENTED_UNVERIFIED"
BENCHMARK_SOURCES = ["benchmark/test_nll_loss.py"]

GRID = [
    {"shape": [2, 7], "key": [2, 7]},
    {"shape": [64, 128], "key": [64, 128]},
    {"shape": [512, 1024], "key": [512, 1024]},
    {"shape": [2048, 1024], "key": [2048, 1024]},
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
