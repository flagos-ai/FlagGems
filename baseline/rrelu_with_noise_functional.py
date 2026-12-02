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

"""NVIDIA native baseline for `rrelu_with_noise_functional`.

Mirrors benchmark/test_rrelu_with_noise_functional.py
(RreluWithNoiseFunctionalBenchmark, a base.UnaryPointwiseBenchmark subclass):
    op_name  = "rrelu_with_noise_functional"
    torch_op = torch.ops.aten.rrelu_with_noise_functional
    dtypes   = consts.FLOAT_DTYPES
    shapes   = yaml:UnaryPointwiseBenchmark (benchmark/core_shapes.yaml)

The subclass overrides get_input_iter to add the noise tensor and the RReLU
parameters: (inp, noise=rand_like(inp), lower=0.125, upper=1/3, training=True,
generator=None). This is the functional overload, so the input is not mutated.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from _common_generator import install
import torch

OP_NAME = "rrelu_with_noise_functional"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "torch.ops.aten.rrelu_with_noise_functional is unavailable on this build"
)

# yaml:UnaryPointwiseBenchmark -- shape_desc "(B), M, N"
_SHAPES = [
    (1073741824,),
    (64, 64),
    (4096, 4096),
    (64, 512, 512),
    (1024, 1024, 1024),
]

_LOWER = 0.125
_UPPER = 1.0 / 3.0
_TRAINING = True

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

    torch.ops.aten.<name>.<overload> raises for an operator this build does not
    carry, so the lookup is guarded.
    """
    obj = torch
    try:
        for part in path.split(".")[1:]:
            obj = getattr(obj, part)
    except (AttributeError, RuntimeError):
        return None
    return obj


def native():
    op = _resolve("torch.ops.aten.rrelu_with_noise_functional")
    return op if callable(op) else None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    inp = _generate_tensor_input(tuple(binding["shape"]), dtype, device)
    noise = torch.rand_like(inp)
    return (inp, noise, _LOWER, _UPPER, _TRAINING, None), {}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    return {
        "inputs": {
            "args": [
                {"shape": shape, "dtype": dt},
                {"shape": shape, "dtype": dt, "note": "noise"},
                {"scalar": _LOWER},
                {"scalar": _UPPER},
                {"scalar": _TRAINING},
                None,
            ],
            "kwargs": {},
        },
        "outputs": {
            "out": {"shape": shape, "dtype": dt},
            "noise": {"shape": shape, "dtype": dt},
        },
        "dims": {
            "shape": shape,
            "lower": _LOWER,
            "upper": _UPPER,
            "training": _TRAINING,
        },
    }
