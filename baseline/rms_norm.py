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

"""NVIDIA native baseline for `rms_norm`.

Mirrors benchmark/test_norm_perf.py (`base.GenericBenchmark2DOnly`):
    op_name  = "rms_norm"
    torch_op = torch.nn.functional.rms_norm
    dtypes   = consts.FLOAT_DTYPES
    shapes   = yaml:rms_norm (benchmark/core_shapes.yaml), 2-D only
    inputs   = rms_norm_input_fn: normalisation runs over the last dimension
               with a weight of that length.
"""

import torch

OP_NAME = "rms_norm"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# yaml:rms_norm -- GenericBenchmark2DOnly keeps only the 2-D entries
_SHAPES = [
    (64, 64),
    (256, 256),
    (1024, 1024),
    (4096, 4096),
    (1024, 65536),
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
    op = _resolve("torch.nn.functional.rms_norm")
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "torch.nn.functional.rms_norm is unavailable on this torch build"
        )
        return None
    return op


def grid():
    return [{"shape": list(shape)} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    _, n = tuple(binding["shape"])
    inp = torch.randn(tuple(binding["shape"]), dtype=dtype, device=device)
    weight = torch.randn(n, dtype=dtype, device=device)
    return (inp, [n], weight), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {"shape": list(binding["shape"])},
    }
