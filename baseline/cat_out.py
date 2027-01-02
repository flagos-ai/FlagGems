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

"""NVIDIA native baseline for `cat_out`.

Mirrors benchmark/test_cat.py (CatBenchmark):
    op_name  = "cat_out"
    torch_op = torch.cat
    dtypes   = consts.FLOAT_DTYPES + consts.INT_DTYPES
    shapes   = yaml:Benchmark, kept to MAX_ELEMENTS = 2**24 by the benchmark's
               own init_user_config.
    inputs   = ([t1, t2, t3],), {"dim": 0, "out": out}

out is preallocated at the concatenated extent along dim 0, as the benchmark
does, so the measured call writes into existing storage rather than allocating.
The benchmark's trailing-dim case is COMPREHENSIVE-only and not collected.
"""

import torch

OP_NAME = "cat_out"
DTYPES = [torch.float16, torch.float32, torch.bfloat16, torch.int16, torch.int32]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "torch.cat is unavailable on this torch build"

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


def native():
    op = _resolve("torch.cat")
    return op if callable(op) else None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    tensors = [_generate_tensor_input(shape, dtype, device) for _ in range(3)]
    out_shape = (shape[0] * 3,) + shape[1:]
    out = torch.empty(out_shape, dtype=dtype, device=device)
    return (tensors,), {"dim": 0, "out": out}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    out_shape = [shape[0] * 3] + shape[1:]
    return {
        "inputs": {
            "args": [[{"shape": shape, "dtype": dt} for _ in range(3)]],
            "kwargs": {"dim": 0, "out": {"shape": out_shape, "dtype": dt}},
        },
        "outputs": {"out": {"shape": out_shape, "dtype": dt}},
        "dims": {"shape": shape},
    }
