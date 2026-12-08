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

"""NVIDIA native baseline for `nested_from_padded_tensor`.

Mirrors benchmark/test_nested_from_padded_tensor.py:
    op_name  = "nested_from_padded_tensor"
    torch_op = _native_op(padded, offsets, ragged_idx)
    dtypes   = float16, float32, bfloat16
    shapes   = (8, 16, 16), (32, 32, 64), (128, 64, 256), (512, 128, 64)
    inputs   = (padded, offsets, 1)

aten declares seven parameters; the benchmark varies three and pins the rest
(`_DUMMY`, then three Nones).  native() keeps the reference's three-parameter
signature -- base.py binds it to key the lookup -- and calls the aten overload
directly from inside.

`_nt_view_dummy()` is a meta nested tensor used purely as a layout hint, which
is why it is device-agnostic and can be built once.

The offsets are the benchmark's own: a fixed numpy seed, so the ragged lengths
are reproducible.  They are not cosmetic -- offsets decide how much of the
padded buffer is gathered, so different lengths would time a different amount
of work.
"""

import numpy as np
import torch

OP_NAME = "nested_from_padded_tensor"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False

# (B, T, D) padded shapes, as harvested from the run logs.
_SHAPES = [
    [8, 16, 16],
    [32, 32, 64],
    [128, 64, 256],
    [512, 128, 64],
]

_RAGGED_IDX = 1
_SEED = 42


def _dummy():
    """The layout hint; absent on a torch build without nested internals."""
    from torch.nested._internal.nested_tensor import _nt_view_dummy

    return _nt_view_dummy()


def _native_op(padded, offsets, ragged_idx):
    """The reference's signature, calling the aten overload directly."""
    return torch.ops.aten._nested_from_padded_tensor.default(
        padded, offsets, _dummy(), ragged_idx, None, None, None
    )


def native():
    if getattr(torch.ops.aten, "_nested_from_padded_tensor", None) is None:
        return None
    try:
        _dummy()
    except (ImportError, AttributeError, RuntimeError):
        return None
    return _native_op


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def _offsets(shape, device):
    """The benchmark's own offsets expression, seed included."""
    b, t, _ = shape
    np.random.seed(_SEED)
    lengths = np.random.randint(1, t + 1, size=b)
    return torch.tensor(
        [0] + np.cumsum(lengths).tolist(), dtype=torch.int32, device=device
    )


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    padded = torch.randn(shape, dtype=dtype, device=device)
    return (padded, _offsets(shape, device), _RAGGED_IDX), {}


def config(binding, dtype):
    # The call the benchmark records: padded, offsets, ragged_idx.
    shape = list(binding["shape"])
    return {
        "inputs": {
            "args": [
                {"shape": shape, "dtype": str(dtype)},
                {"shape": [shape[0] + 1], "dtype": "torch.int32"},
                _RAGGED_IDX,
            ],
            "kwargs": {},
        },
    }
