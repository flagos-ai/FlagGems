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

"""NVIDIA native baseline for `linalg__powsum`.

Mirrors benchmark/test_linalg__powsum.py (PowSumBenchmark(base.Benchmark)):
    op_name  = "linalg__powsum"
    torch_op = torch.ops.aten.linalg__powsum.default
    dtypes   = consts.FLOAT_DTYPES
    shapes   = yaml:Benchmark
    inputs   = (operand, ord, dim, False)

ord comes from the benchmark's own parametrize over (1, 2, 3), so each shape
is benchmarked three times and the grid carries ord; on shape alone the three
cases would collide. dim follows the benchmark: None for a 1-D operand,
[-1] otherwise.
"""

import torch

OP_NAME = "linalg__powsum"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "torch.ops.aten.linalg__powsum.default is unavailable on this torch build"
)

# ord values the benchmark parametrizes over.
_ORDS = (1, 2, 3)

# Shapes mirror the matching benchmark entry; see module docstring.
_SHAPES = [
    (1073741824,),
    (64, 64),
    (4096, 4096),
    (64, 512, 512),
    (1024, 1024, 1024),
]

_FLOAT_DTYPES = (torch.float16, torch.float32, torch.bfloat16)
_INT_DTYPES = (torch.int16, torch.int32)
_BOOL_DTYPES = (torch.bool,)
_COMPLEX_DTYPES = (torch.complex64,)


def _generate_tensor_input(shape, dtype, device):
    """benchmark/utils.py::generate_tensor_input, verbatim semantics."""
    if dtype in _FLOAT_DTYPES or dtype in _COMPLEX_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)
    if dtype in _INT_DTYPES:
        return torch.randint(
            torch.iinfo(dtype).min,
            torch.iinfo(dtype).max,
            shape,
            dtype=dtype,
            device="cpu",
        ).to(device)
    if dtype in _BOOL_DTYPES:
        return torch.randint(0, 2, size=shape, dtype=dtype, device="cpu").to(device)
    raise TypeError(f"unsupported dtype: {dtype}")


def _resolve(path):
    """Walk a dotted attribute path from the torch root; None when absent.

    torch.ops.aten.<name> raises instead of returning None for an operator the
    build does not carry, so the lookup is guarded.
    """
    obj = torch
    try:
        for part in path.split(".")[1:]:
            obj = getattr(obj, part)
    except (AttributeError, RuntimeError):
        return None
    return obj


def native():
    op = _resolve("torch.ops.aten.linalg__powsum.default")
    return op if callable(op) else None


def grid():
    return [{"shape": list(s), "ord": o} for s in _SHAPES for o in _ORDS]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    inp = torch.randn(shape, dtype=dtype, device=device)
    dim = None if len(shape) == 1 else [-1]
    return (inp, binding["ord"], dim, False), {}


def key_shape(binding):
    return list(binding["shape"]) + [binding["ord"]]


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    dim = None if len(shape) == 1 else [-1]
    out_shape = [] if dim is None else shape[:-1]
    return {
        "inputs": {
            "args": [{"shape": shape, "dtype": dt}, binding["ord"], dim, False],
            "kwargs": {},
        },
        "outputs": {"out": {"shape": out_shape, "dtype": dt}},
        "dims": {"shape": shape, "ord": binding["ord"]},
    }
