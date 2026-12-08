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

"""NVIDIA native baseline for `normal_tensor_tensor`.

Mirrors benchmark/test_normal.py:
    op_name  = "normal_tensor_tensor"
    torch_op = torch.normal
    dtypes   = float16, float32, bfloat16
    inputs   = (loc, scale), both constant-filled

Every element of the standard deviation has to be non-negative.  The generated
module this replaces filled both tensors with randn, and aten rejected it with
"normal expects all elements of std >= 0.0".  The constants 3.0 and 10.0 are
the benchmark's own.
"""

import torch

OP_NAME = "normal_tensor_tensor"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False

# The benchmark's own fill values.
_LOC = 3.0
_SCALE = 10.0

# Shapes harvested from the run logs for this benchmark.
_SHAPES = [
    [1073741824],
    [64, 64],
    [4096, 4096],
    [64, 512, 512],
    [1024, 1024, 1024],
]


def native():
    op = getattr(torch.ops.aten.normal, "Tensor_Tensor", None)
    return op if callable(op) else None


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    loc = torch.full(shape, fill_value=_LOC, dtype=dtype, device=device)
    scale = torch.full(shape, fill_value=_SCALE, dtype=dtype, device=device)
    return (loc, scale), {}


def config(binding, dtype):
    # The call the benchmark records: loc and scale, same shape, no keywords.
    same = {"shape": list(binding["shape"]), "dtype": str(dtype)}
    return {"inputs": {"args": [dict(same), dict(same)], "kwargs": {}}}
