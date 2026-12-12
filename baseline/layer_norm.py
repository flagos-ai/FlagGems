# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NVIDIA native baseline for `layer_norm`.

Mirrors benchmark/test_norm_perf.py (`NormBenchmark`):
    op_name  = "layer_norm"
    torch_op = torch.layer_norm
    dtypes   = consts.FLOAT_DTYPES
    shapes   = yaml:layer_norm (benchmark/core_shapes.yaml)
    inputs   = input_fn (`:28`): normalisation runs over every dimension but
               the first, and weight/bias are sized to that trailing block.
"""

import torch

OP_NAME = "layer_norm"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# yaml:layer_norm
_SHAPES = [
    (4, 16, 64, 4),
    (16, 16, 8, 48),
    (16, 16, 8, 88),
    (16, 16, 128),
    (20, 6, 65536),
]


def _resolve(path):
    """Walk a dotted attribute path from the torch root; None when absent."""
    obj = torch
    try:
        for part in path.split(".")[1:]:
            obj = getattr(obj, part)
    except (AttributeError, RuntimeError):
        return None
    return obj


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = _resolve("torch.layer_norm")
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "torch.layer_norm is unavailable on this torch build"
        )
        return None
    return op


def grid():
    return [{"shape": list(shape)} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    layer_shape = shape[1:]
    inp = torch.randn(shape, dtype=dtype, device=device)
    weight = torch.randn(layer_shape, dtype=dtype, device=device)
    bias = torch.randn(layer_shape, dtype=dtype, device=device)
    return (inp, list(layer_shape), weight, bias), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {"shape": list(binding["shape"])},
    }
