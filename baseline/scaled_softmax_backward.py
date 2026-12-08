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

"""NVIDIA native baseline for `scaled_softmax_backward`.

Mirrors benchmark/test_scaled_softmax.py (ScaledSoftmaxBenchmark):
    op_name  = "scaled_softmax_backward"
    dtypes   = [torch.float16, torch.bfloat16]
    shapes   = the benchmark's own 4-D list, hardcoded in get_input_iter
    inputs   = (P, dP, scale_factor), P the forward softmax output

As with the forward, no single aten operator exists; this mirrors the
benchmark's torch reference
    (dP - (dP * P).sum(dim=-1, keepdim=True)) * P * scale_factor
and native() returns it. P is built exactly as the benchmark builds it, from
softmax(S / scale_factor), so the input distribution matches.
"""

import torch

OP_NAME = "scaled_softmax_backward"
DTYPES = [torch.float16, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "torch.softmax is unavailable on this torch build"

# Shapes mirror the matching benchmark entry; see module docstring.
_SHAPES = [
    (1, 4, 64, 64),
    (2, 8, 128, 128),
    (4, 8, 256, 256),
    (8, 12, 512, 512),
    (16, 16, 1024, 1024),
    (32, 16, 512, 512),
    (1, 32, 2048, 2048),
    (2, 40, 4096, 4096),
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


def _scaled_softmax_backward(probabilities, grad_probabilities, scale_factor):
    """benchmark/test_scaled_softmax.py::_torch_scaled_softmax_backward."""
    reduced = (grad_probabilities * probabilities).sum(dim=-1, keepdim=True)
    return (grad_probabilities - reduced) * probabilities * scale_factor


def native():
    if _resolve("torch.softmax") is None:
        return None
    return _scaled_softmax_backward


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    scores = _generate_tensor_input(shape, dtype, device)
    scale_factor = 1 / shape[-1] ** 0.5
    probabilities = torch.softmax(scores / scale_factor, dim=-1)
    grad_probabilities = _generate_tensor_input(shape, dtype, device)
    return (probabilities, grad_probabilities, scale_factor), {}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    described = {"shape": shape, "dtype": dt}
    return {
        "inputs": {
            "args": [described, described, 1 / shape[-1] ** 0.5],
            "kwargs": {},
        },
        "outputs": {"out": {"shape": shape, "dtype": dt}},
        "dims": {"shape": shape},
    }
