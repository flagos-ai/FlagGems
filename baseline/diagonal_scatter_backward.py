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

"""NVIDIA native baseline for `diagonal_scatter_backward`.

Mirrors benchmark/test_diagonal_scatter_backward.py
(DiagonalScatterBackwardBenchmark(base.Benchmark)):
    op_name  = "diagonal_scatter_backward"
    torch_op = _diagonal_scatter_backward_ref, an eager reference following
               ATen's DiagonalScatterBackward0 formula
    dtypes   = consts.FLOAT_DTYPES
    shapes   = DIAGONAL_SCATTER_BACKWARD_SHAPES; the benchmark overrides
               set_shapes outright, so core_shapes.yaml does not apply
    inputs   = (grad_output, src, 0, -2, -1)

aten has no diagonal_scatter_backward operator: the gradient is expressed with
diagonal_scatter and diagonal, which is what the benchmark's reference does and
what native() returns. src carries the diagonal's own shape, as the benchmark
builds it.
"""

import torch

OP_NAME = "diagonal_scatter_backward"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "torch.diagonal_scatter is unavailable on this torch build"

# Shapes mirror the matching benchmark entry; see module docstring.
_SHAPES = [
    (8, 512, 512),
    (64, 512, 512),
    (1024, 256, 256),
    (16, 4096, 4096),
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


def _diagonal_shape(shape, offset, dim1, dim2):
    """Shape torch.diagonal returns for these dims, matching ATen."""
    rest = [
        d
        for i, d in enumerate(shape)
        if i not in (dim1 % len(shape), dim2 % len(shape))
    ]
    extent = min(shape[dim1], shape[dim2]) - abs(offset)
    return rest + [max(extent, 0)]


def _diagonal_scatter_backward(grad_output, src, offset, dim1, dim2):
    """benchmark/test_diagonal_scatter_backward.py::_diagonal_scatter_backward_ref."""
    zeros = torch.zeros_like(src)
    grad_input = torch.diagonal_scatter(grad_output, zeros, offset, dim1, dim2)
    grad_src = torch.diagonal(grad_output, offset, dim1, dim2).contiguous()
    return grad_input, grad_src


def native():
    if _resolve("torch.diagonal_scatter") is None:
        return None
    return _diagonal_scatter_backward


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    grad_output = torch.randn(shape, dtype=dtype, device=device)
    src = torch.randn(
        tuple(_diagonal_shape(list(shape), 0, -2, -1)), dtype=dtype, device=device
    )
    return (grad_output, src, 0, -2, -1), {}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    diag = _diagonal_shape(shape, 0, -2, -1)
    return {
        "inputs": {
            "args": [
                {"shape": shape, "dtype": dt},
                {"shape": diag, "dtype": dt},
                0,
                -2,
                -1,
            ],
            "kwargs": {},
        },
        "outputs": {
            "grad_input": {"shape": shape, "dtype": dt},
            "grad_src": {"shape": diag, "dtype": dt},
        },
        "dims": {"shape": shape},
    }
