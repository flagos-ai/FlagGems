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

"""NVIDIA native baseline for `row_stack_out`.

Mirrors benchmark/test_row_stack.py (RowStackBenchmark(base.Benchmark)):
    op_name  = "row_stack_out"
    torch_op = torch.row_stack
    dtypes   = consts.FLOAT_DTYPES
    shapes   = yaml:Benchmark, kept to MAX_ELEMENTS = 2**29 by the benchmark's
               own init_user_config (three inputs plus the stacked output).
    inputs   = ([t1, t2, t3],), {"out": out}

out is preallocated at the vertically stacked extent, as the benchmark does.
Every collected shape is at least 2-D, where that extent is (3*rows, ...).
"""

import torch

OP_NAME = "row_stack_out"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "torch.row_stack is unavailable on this torch build"

# Shapes mirror the matching benchmark entry; see module docstring.
_SHAPES = [
    (64, 64),
    (4096, 4096),
    (64, 512, 512),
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


def _stacked_shape(shape):
    """Shape torch.row_stack returns for three inputs of this shape.

    A 1-D input becomes one row, so three of them stack to (3, n); for 2-D and
    higher the concatenation runs along dim 0.
    """
    if len(shape) == 1:
        return [3, shape[0]]
    return [shape[0] * 3] + list(shape[1:])


def native():
    op = _resolve("torch.row_stack")
    return op if callable(op) else None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    tensors = [_generate_tensor_input(shape, dtype, device) for _ in range(3)]
    out = torch.empty(tuple(_stacked_shape(shape)), dtype=dtype, device=device)
    return (tensors,), {"out": out}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    out_shape = _stacked_shape(shape)
    return {
        "inputs": {
            "args": [[{"shape": shape, "dtype": dt} for _ in range(3)]],
            "kwargs": {"out": {"shape": out_shape, "dtype": dt}},
        },
        "outputs": {"out": {"shape": out_shape, "dtype": dt}},
        "dims": {"shape": shape},
    }
