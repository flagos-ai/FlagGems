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

"""NVIDIA native baseline for `softmax_backward_out`.

Mirrors benchmark/test_softmax.py:
    op_name  = "softmax_backward_out"
    torch_op = torch.ops.aten._softmax_backward_data.out
    dtypes   = consts.FLOAT_DTYPES
    shapes   = yaml:softmax_backward_out
    inputs   = (grad_output, output, dim, input_dtype), {"grad_input": out}

dim follows the benchmark: 1 for a multi-dimensional operand, 0 for a 1-D one.
The fourth argument is the dtype the forward softmax consumed, which the aten
signature takes as a value, and grad_input is preallocated so the measured call
writes into existing storage.

This replaces a placeholder that returned no callable and an empty grid, which
is why the operator reported `native() resolved no callable`.
"""

import torch

OP_NAME = "softmax_backward_out"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "torch.ops.aten._softmax_backward_data.out is unavailable on this torch build"
)

# Shapes mirror the matching benchmark entry; see module docstring.
_SHAPES = [
    (1048576,),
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
    op = _resolve("torch.ops.aten._softmax_backward_data.out")
    return op if callable(op) else None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    grad_output = torch.randn(shape, dtype=dtype, device=device)
    output = torch.randn(shape, dtype=dtype, device=device)
    grad_input = torch.empty(shape, dtype=dtype, device=device)
    dim = 1 if len(shape) > 1 else 0
    return (grad_output, output, dim, dtype), {"grad_input": grad_input}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    described = {"shape": shape, "dtype": dt}
    dim = 1 if len(shape) > 1 else 0
    return {
        "inputs": {
            "args": [described, described, dim, dt],
            "kwargs": {"grad_input": described},
        },
        "outputs": {"out": {"shape": shape, "dtype": dt}},
        "dims": {"shape": shape},
    }
