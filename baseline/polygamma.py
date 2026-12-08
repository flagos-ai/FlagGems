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

"""NVIDIA native baseline for `polygamma`.

Mirrors benchmark/test_polygamma.py:
    op_name  = "polygamma"
    torch_op = _torch_polygamma1(a, out=None)
    dtypes   = float16, float32, bfloat16
    inputs   = (a,)

The benchmark only ever measures the trigamma case, so its reference pins n=1
and exposes a unary signature; aten declares `polygamma(int n, Tensor self)`
with n first, which is why the record's single positional is the tensor and not
n.  native() therefore keeps the reference's signature -- base.py binds it to
key the lookup -- and calls the aten overload directly from inside.

On CUDA the benchmark reference is a thin shim over torch.polygamma: its
composed fallback is only taken when flag_gems.device is neither cuda nor cpu.
"""

import torch

OP_NAME = "polygamma"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False

# The order the benchmark's n parameter is pinned to.
_N = 1

# Shapes harvested from the run logs for this benchmark.
_SHAPES = [
    [1073741824],
    [64, 64],
    [4096, 4096],
    [64, 512, 512],
    [1024, 1024, 1024],
]


def _polygamma(a, out=None):
    """The reference's signature, calling aten::polygamma directly."""
    if out is None:
        return torch.ops.aten.polygamma.default(_N, a)
    return torch.ops.aten.polygamma.out(_N, a, out=out)


def native():
    if getattr(torch.ops.aten, "polygamma", None) is None:
        return None
    return _polygamma


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    return (torch.randn(shape, dtype=dtype, device=device),), {}


def config(binding, dtype):
    # The call the benchmark records: one positional tensor, no keywords.
    # _matches compares only the fields present here, so omitting stride and
    # requires_grad can loosen a match but never break one.
    return {
        "inputs": {
            "args": [{"shape": list(binding["shape"]), "dtype": str(dtype)}],
            "kwargs": {},
        },
    }
