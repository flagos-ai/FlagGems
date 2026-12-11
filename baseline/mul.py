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

"""NVIDIA native baseline for `mul`.

Mirrors benchmark/test_binary_pointwise_perf.py (`MulBenchmark`):
    op_name  = "mul"
    torch_op = torch.mul
    dtypes   = consts.FLOAT_DTYPES
    shapes   = MUL_SHAPES -- a fixed list of (lhs, rhs) pairs covering equal
               shapes, broadcasts, and a scalar right-hand side (an empty rhs
               shape means the literal 0.5).
    inputs   = MulBenchmark.get_input_iter. The first shape pair is measured
               twice: once plain, and once writing into its own left operand
               via `out=`, which is the aliased-output path.

The `out=` case shares the first pair's input shapes, so `key_shape` records
which of the two it is.
"""

import json

import torch

OP_NAME = "mul"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# MUL_SHAPES -- (lhs shape, rhs shape); an empty rhs means the scalar 0.5
_SHAPES = [
    ((64, 64), (64, 64)),
    ((2048, 2048), (2048, 2048)),
    ((4096, 4096), (4096, 4096)),
    ((64, 512, 512), (64, 512, 512)),
    ((1024, 1024, 1024), (1024, 1024, 1024)),
    ((128, 1), (128, 2048)),
    ((8192, 1), (1, 18)),
    ((18,), ()),
    ((512, 2048), ()),
]


def _resolve(path):
    """Walk a dotted attribute path from the torch root; None when absent."""
    obj = torch
    try:
        for part in path.split(".")[1:]:
            obj = getattr(obj, part)
    except (AttributeError, RuntimeError):
        return None
    return obj


_FLOAT_DTYPES = (torch.float16, torch.float32, torch.bfloat16)
_INT_DTYPES = (torch.int16, torch.int32)


def _generate_tensor_input(shape, dtype, device):
    """benchmark/utils.py::generate_tensor_input, same semantics.

    Integers are drawn on the host and copied over, exactly as the benchmark
    does, so the values do not depend on the CUDA RNG stream.
    """
    if dtype in _FLOAT_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)
    if dtype in _INT_DTYPES:
        info = torch.iinfo(dtype)
        return torch.randint(info.min, info.max, shape, dtype=dtype, device="cpu").to(
            device
        )
    raise TypeError("unsupported dtype: %s" % dtype)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = _resolve("torch.mul")
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = "torch.mul is unavailable on this torch build"
        return None
    return op


def grid():
    out = []
    for index, (lhs, rhs) in enumerate(_SHAPES):
        out.append({"lhs": list(lhs), "rhs": list(rhs), "shared_out": False})
        if index == 0:
            # get_input_iter yields the aliased-output variant for the first
            # pair only.
            out.append({"lhs": list(lhs), "rhs": list(lhs), "shared_out": True})
    return out


def key_shape(binding):
    return json.dumps(
        {
            "lhs": list(binding["lhs"]),
            "rhs": list(binding["rhs"]),
            "shared_out": binding["shared_out"],
        },
        sort_keys=True,
    )


def build_inputs(binding, dtype, device):
    lhs = _generate_tensor_input(tuple(binding["lhs"]), dtype, device)
    if binding["shared_out"]:
        return (lhs, torch.ones_like(lhs)), {"out": lhs}
    rhs_shape = tuple(binding["rhs"])
    rhs = _generate_tensor_input(rhs_shape, dtype, device) if rhs_shape else 0.5
    return (lhs, rhs), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {
            "lhs": list(binding["lhs"]),
            "rhs": list(binding["rhs"]),
            "shared_out": binding["shared_out"],
        },
    }
