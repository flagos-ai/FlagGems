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

"""NVIDIA native baseline for `resize_output`.

Mirrors benchmark/test_resize_output.py (base.GenericBenchmark):
    op_name  = "resize_output"
    torch_op = a dummy in the benchmark, which measures the gems side only
    dtypes   = consts.FLOAT_DTYPES
    shapes   = yaml:Benchmark
    inputs   = (operand, target_size), {"device": device}

native() is aten._resize_output, the operator the name refers to; the
benchmark's torch_op is a placeholder because it compares only the gems
implementation. target_size follows the benchmark's own element-count table,
which falls through to a flat [numel] for every default shape except the
4096-element one.
"""

import torch

OP_NAME = "resize_output"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "torch.ops.aten._resize_output.default is unavailable on this torch build"
)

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


def _target_size(shape):
    """benchmark/test_resize_output.py::resize_output_input_fn, verbatim."""
    numel = 1
    for dim in shape:
        numel *= dim
    table = {
        1024: [32, 32],
        2048: [64, 32],
        4096: [64, 64],
        1024 * 1024: [1024, 1024],
        2048 * 512: [2048, 512],
    }
    return table.get(numel, [numel])


def native():
    op = _resolve("torch.ops.aten._resize_output.default")
    return op if callable(op) else None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    inp = torch.randn(shape, dtype=dtype, device=device)
    return (inp, _target_size(shape)), {"device": device}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    target = _target_size(shape)
    return {
        "inputs": {
            "args": [{"shape": shape, "dtype": dt}, target],
            "kwargs": {"device": "cuda"},
        },
        "outputs": {"out": {"shape": target, "dtype": dt}},
        "dims": {"shape": shape},
    }
