# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for fake_quantize_per_tensor_affine_cachemask_out

Extracted from: benchmark/test_fake_quantize_per_tensor_affine_cachemask.py
"""

import _common
import torch

OP_NAME = "fake_quantize_per_tensor_affine_cachemask_out"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
ATEN_NAME = "fake_quantize_per_tensor_affine_cachemask_out"
NATIVE_UNAVAILABLE_REASON = None
BASELINE_STATUS = "IMPLEMENTED_UNVERIFIED"
BENCHMARK_SOURCES = ["benchmark/test_fake_quantize_per_tensor_affine_cachemask.py"]

GRID = [
    {"shape": [64], "key": [64]},
    {"shape": [1024], "key": [1024]},
    {"shape": [2048], "key": [2048]},
    {"shape": [4096], "key": [4096]},
    {"shape": [65536], "key": [65536]},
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
