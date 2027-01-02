# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for matrix_exp

Extracted from: benchmark/test_matrix_exp.py
"""

import _common
import torch

OP_NAME = "matrix_exp"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
ATEN_NAME = "matrix_exp"
NATIVE_UNAVAILABLE_REASON = None
BASELINE_STATUS = "IMPLEMENTED_UNVERIFIED"
BENCHMARK_SOURCES = ["benchmark/test_matrix_exp.py"]

# benchmark/test_matrix_exp.py::MatrixExpBenchmark uses square inputs.
GRID = [(n, n) for n in (16, 32, 64, 128, 256, 512)]


def native():
    """Resolve the native callable."""
    global NATIVE_UNAVAILABLE_REASON
    op, reason = _common.resolve(ATEN_NAME)
    NATIVE_UNAVAILABLE_REASON = reason
    return op


def grid():
    return list(GRID)


def build_inputs(binding, dtype, device):
    shape = binding
    # Generate input based on benchmark's input_fn
    args = (torch.randn(shape, dtype=dtype, device=device) * 0.1,)
    kwargs = {}
    return args, kwargs


def key_shape(binding):
    return list(binding)


def config(binding, dtype):
    args, kwargs = build_inputs(binding, dtype, "meta")
    return _common.config_from_call(args, kwargs)
