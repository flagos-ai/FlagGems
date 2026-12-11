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

"""NVIDIA native baseline for `column_stack_out`.

Mirrors benchmark/test_column_stack.py (ColumnStackBenchmark(base.Benchmark)):
    op_name  = "column_stack_out"
    torch_op = torch.column_stack
    dtypes   = consts.FLOAT_DTYPES
    shapes   = yaml:Benchmark, kept to MAX_ELEMENTS = 2**29 by the benchmark's
               own init_user_config (three inputs plus the stacked output).
    inputs   = ([t1, t2, t3],), {"out": out}

The benchmark allocates out by running column_stack once; this does the same,
so out carries exactly the extent and layout the measured call expects.
"""

import torch

OP_NAME = "column_stack_out"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "torch.column_stack is unavailable on this torch build"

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
    """Shape torch.column_stack returns for three inputs of this shape.

    A 1-D input is promoted to a column first, so three of them stack to
    (n, 3); for 2-D and higher the concatenation runs along dim 1.
    """
    if len(shape) == 1:
        return [shape[0], 3]
    out = list(shape)
    out[1] = out[1] * 3
    return out


def native():
    op = _resolve("torch.column_stack")
    return op if callable(op) else None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    tensors = [_generate_tensor_input(shape, dtype, device) for _ in range(3)]
    out = torch.column_stack(tensors)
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
