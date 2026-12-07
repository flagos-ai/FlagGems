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


"""NVIDIA native baseline for `flatten_dense_tensors`.

Mirrors benchmark/test_flatten_dense_tensors.py
(FlattenDenseTensorsBenchmark(base.Benchmark)):
    op_name  = "flatten_dense_tensors"
    torch_op = torch.ops.aten.flatten_dense_tensors.default
    dtypes   = consts.FLOAT_DTYPES
    shapes   = CORE_CASES, listed in the benchmark rather than taken from
               core_shapes.yaml, because one entry is a whole tensor list
               rather than a single tensor shape.
    inputs   = ([tensor per shape in the case],)

Only CORE_CASES is taken. The benchmark appends COMPREHENSIVE_CASES when
Config.bench_level is COMPREHENSIVE, and the baseline snapshot
(_common_generator_data.json) declares level "core".

The generator could not take this entry: the benchmark does `import
flag_gems` and `from .conftest import Config`, neither of which the native
baseline needs -- the level is resolved here at authoring time instead.
"""

import torch

OP_NAME = "flatten_dense_tensors"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "torch.ops.aten.flatten_dense_tensors is unavailable on this torch build"
)

# Each entry is one tensor list, mirroring CORE_CASES; see module docstring.
_CASES = [
    [(4096, 4096), (4096, 4096)],
    [(1024, 1024), (1024, 1024), (1024, 1024)],
    [(4, 1024, 1024), (4, 1024, 1024)],
    [(65536,), (65536,), (65536,), (65536,), (65536,), (65536,), (65536,)],
    [(65536 // 32, 32), (65536 // 32, 32)],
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
    op = _resolve("torch.ops.aten.flatten_dense_tensors.default")
    return op if callable(op) else None


def grid():
    return [
        {"case": i, "shapes": [list(s) for s in case]} for i, case in enumerate(_CASES)
    ]


def build_inputs(binding, dtype, device):
    tensors = [
        _generate_tensor_input(tuple(shape), dtype, device)
        for shape in binding["shapes"]
    ]
    return (tensors,), {}


def key_shape(binding):
    # One case is a list of tensors, so the key names every member; two cases
    # share a leading shape and would otherwise collide.
    return "_".join("x".join(str(d) for d in shape) for shape in binding["shapes"])


def config(binding, dtype):
    shapes = [list(s) for s in binding["shapes"]]
    dt = str(dtype)
    total = sum(_prod(s) for s in shapes)
    return {
        "inputs": {
            "args": [[{"shape": s, "dtype": dt} for s in shapes]],
            "kwargs": {},
        },
        "outputs": {"out": {"shape": [total], "dtype": dt}},
        "dims": {"shapes": shapes, "tensor_count": len(shapes)},
    }


def _prod(shape):
    total = 1
    for dim in shape:
        total *= dim
    return total
