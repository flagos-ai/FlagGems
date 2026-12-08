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

"""NVIDIA native baseline for `poisson`.

Mirrors benchmark/test_poisson.py:
    op_name  = "poisson"
    torch_op = torch.poisson
    dtypes   = float16, float32, bfloat16
    inputs   = (torch.rand(shape),)

The rate has to be non-negative.  The generated module this replaces fed aten a
randn tensor, and the negative rates tripped a device-side assert inside the
kernel -- which, unlike a thrown exception, takes the whole CUDA context with
it.  torch.rand is the benchmark's own expression and stays in [0, 1).
"""

import torch

OP_NAME = "poisson"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False

# Shapes harvested from the run logs for this benchmark.
_SHAPES = [
    [64, 64],
    [256, 256],
    [1024, 1024],
    [4096, 4096],
    [1024, 65536],
]


def native():
    op = torch.ops.aten.poisson
    return op if callable(op) else None


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    return (torch.rand(shape, dtype=dtype, device=device),), {}


def config(binding, dtype):
    # The call the benchmark records: one positional tensor, no keywords.
    return {
        "inputs": {
            "args": [{"shape": list(binding["shape"]), "dtype": str(dtype)}],
            "kwargs": {},
        },
    }
