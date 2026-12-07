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


"""NVIDIA native baseline for `transpose_`.

Mirrors benchmark/test_transpose_.py (Transpose_Benchmark(base.Benchmark)):
    op_name  = "transpose_"
    torch_op = torch.ops.aten.transpose_
    dtypes   = consts.FLOAT_DTYPES
    shapes   = TRANSPOSE_SHAPES, pinned in the benchmark rather than taken
               from core_shapes.yaml, because transpose_ is a no-op below
               rank 2 and the shared fallback carries rank-1 entries.
    inputs   = (operand, 0, operand.dim() - 1)

The generator could not take this entry: the alias table maps a benchmark
found for transpose_ back to "transpose", so this operator was left with no
entry of its own.

transpose_ swaps size/stride in place and touches no element, so there is no
device work to profile; it is collected for its latency, and NCU reporting no
kernel is the correct result rather than a miss. Both dimensions stay within
the operand's rank, so the repeated timing iterations just toggle the metadata
between two valid states.
"""

import torch

OP_NAME = "transpose_"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = (
    "torch.ops.aten.transpose_ is unavailable on this torch build"
)

# Shapes mirror the matching benchmark entry; see module docstring.
_SHAPES = [
    (64, 64),
    (256, 512),
    (1024, 1024),
    (4096, 4096),
    (64, 512, 512),
    (128, 256, 64),
    (8, 16, 32, 64),
]

_FLOAT_DTYPES = (torch.float16, torch.float32, torch.bfloat16)
_INT_DTYPES = (torch.int16, torch.int32)
_BOOL_DTYPES = (torch.bool,)
_COMPLEX_DTYPES = (torch.complex64,)


def _generate_tensor_input(shape, dtype, device):
    """benchmark/utils.py::generate_tensor_input, verbatim semantics."""
    if dtype in _FLOAT_DTYPES:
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
    if dtype in _COMPLEX_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)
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
    op = _resolve("torch.ops.aten.transpose_")
    return op if callable(op) else None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    inp = _generate_tensor_input(shape, dtype, device)
    return (inp, 0, inp.dim() - 1), {}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    swapped = list(shape)
    swapped[0], swapped[-1] = swapped[-1], swapped[0]
    return {
        "inputs": {
            "args": [{"shape": shape, "dtype": dt}, 0, len(shape) - 1],
            "kwargs": {},
        },
        "outputs": {"self": {"shape": swapped, "dtype": dt}},
        "dims": {"shape": shape, "dim0": 0, "dim1": len(shape) - 1},
    }
