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

"""NVIDIA native baseline for `rrelu_with_noise_`.

Mirrors benchmark/test_rrelu_with_noise.py (RreluWithNoiseInplaceBenchmark):
    op_name     = "rrelu_with_noise_"
    torch_op    = torch.ops.aten.rrelu_with_noise_
    dtypes      = consts.FLOAT_DTYPES
    is_inplace  = True
    shapes      = yaml:UnaryPointwiseBenchmark
    inputs      = (operand, noise, 0.125, 1/3, training, None)

training comes from the benchmark's own parametrize over (False, True), so
each shape is benchmarked twice and the grid carries the flag; on shape alone
the two cases would collide. lower and upper are the benchmark's module
constants, which are also the aten defaults. noise is zeros_like(operand), as
the benchmark builds it, and the generator argument stays None.

IS_INPLACE is set, which puts the collector on its reset-outside timing
protocol, matching the benchmark's own is_inplace=True.
"""

import torch

OP_NAME = "rrelu_with_noise_"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = (
    "torch.ops.aten.rrelu_with_noise_ is unavailable on this torch build"
)

# Module constants of the benchmark, which are also the aten defaults.
_LOWER = 0.125
_UPPER = 1.0 / 3.0
# The benchmark parametrizes training over both values.
_TRAINING = (False, True)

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
    op = _resolve("torch.ops.aten.rrelu_with_noise_")
    return op if callable(op) else None


def grid():
    return [{"shape": list(s), "training": t} for s in _SHAPES for t in _TRAINING]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    inp = _generate_tensor_input(shape, dtype, device)
    noise = torch.zeros_like(inp)
    return (inp, noise, _LOWER, _UPPER, binding["training"], None), {}


def key_shape(binding):
    return list(binding["shape"]) + [binding["training"]]


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    described = {"shape": shape, "dtype": dt}
    return {
        "inputs": {
            "args": [
                described,
                described,
                _LOWER,
                _UPPER,
                binding["training"],
                None,
            ],
            "kwargs": {},
        },
        "outputs": {"out": {"shape": shape, "dtype": dt}},
        "dims": {"shape": shape, "training": binding["training"]},
    }
