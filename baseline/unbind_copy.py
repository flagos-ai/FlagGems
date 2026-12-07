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

"""NVIDIA native baseline for `unbind_copy`.

Mirrors benchmark/test_unbind_copy.py (UnbindCopyBenchmark, a GenericBenchmark
subclass):
    op_name  = "unbind_copy"
    torch_op = torch.unbind_copy
    dtypes   = consts.FLOAT_DTYPES

The class overrides set_shapes with its own UNBIND_COPY_SHAPES, so
core_shapes.yaml is not consulted. dim is 0, so the operator returns
shape[0] separate copies.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from _common_generator import install
import torch

OP_NAME = "unbind_copy"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "torch.unbind_copy is unavailable on this torch build"

# UnbindCopyBenchmark.set_shapes::UNBIND_COPY_SHAPES
_SHAPES = [
    (2, 3),
    (4, 8),
    (16, 32),
    (4, 8, 16),
    (32, 64, 128),
    (2, 4, 8, 16),
]

_DIM = 0


def _resolve(path):
    """Walk a dotted attribute path from the torch root; None when absent.

    torch.ops.aten.<name>.<overload> raises for an operator this build does not
    carry, so the lookup is guarded.
    """
    obj = torch
    try:
        for part in path.split(".")[1:]:
            obj = getattr(obj, part)
    except (AttributeError, RuntimeError):
        return None
    return obj


def native():
    op = _resolve("torch.unbind_copy")
    return op if callable(op) else None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    inp = torch.randn(tuple(binding["shape"]), dtype=dtype, device=device)
    return (inp, _DIM), {}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    slice_shape = shape[1:]
    return {
        "inputs": {
            "args": [
                {"shape": shape, "dtype": dt},
                {"scalar": _DIM},
            ],
            "kwargs": {},
        },
        "outputs": {
            "out": [{"shape": slice_shape, "dtype": dt} for _ in range(shape[0])]
        },
        "dims": {"shape": shape, "dim": _DIM, "n_slices": shape[0]},
    }
