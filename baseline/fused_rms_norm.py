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

"""NVIDIA native baseline for `fused_rms_norm`.

Mirrors benchmark/test_fused_rms_norm.py (base.GenericBenchmark):
    op_name  = "fused_rms_norm"
    torch_op = a manual torch reference in the benchmark
    dtypes   = consts.FLOAT_DTYPES
    shapes   = the 2-D entries of consts.DEFAULT_SHAPES
    inputs   = (operand, (N,), weight)

The benchmark's input_fn unpacks the shape as `M, N = shape`, so only the 2-D
default shapes produce a case at all; the 1-D and 3-D defaults raise before
any measurement and are left out rather than recorded as failures.

native() is aten._fused_rms_norm, the real fused operator, rather than the
benchmark's hand-written rsqrt reference: the benchmark keeps that reference
for vendors without the fused kernel, while the backward benchmark in the same
file already calls aten._fused_rms_norm_backward directly.
"""

import torch

OP_NAME = "fused_rms_norm"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "torch.ops.aten._fused_rms_norm is unavailable on this torch build"
)

# The benchmark reference's own default. aten._fused_rms_norm declares eps as
# float? but the collection host's torch 2.11 has no default for it, so it is
# always passed.
_EPS = 1e-5

# Shapes mirror the matching benchmark entry; see module docstring.
_SHAPES = [
    (64, 64),
    (4096, 4096),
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
    op = _resolve("torch.ops.aten._fused_rms_norm")
    return op if callable(op) else None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    inp = torch.randn(shape, dtype=dtype, device=device)
    weight = torch.randn(shape[-1], dtype=dtype, device=device)
    return (inp, (shape[-1],), weight, _EPS), {}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    return {
        "inputs": {
            "args": [
                {"shape": shape, "dtype": dt},
                [shape[-1]],
                {"shape": [shape[-1]], "dtype": dt},
                _EPS,
            ],
            "kwargs": {},
        },
        "outputs": {"out": {"shape": shape, "dtype": dt}},
        "dims": {"shape": shape},
    }
