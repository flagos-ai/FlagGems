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

"""NVIDIA native baseline for `glu`.

Mirrors benchmark/test_unary_pointwise_perf.py (`GluBenchmark`, a
`base.UnaryPointwiseBenchmark`):
    op_name  = "glu"
    torch_op = torch.nn.functional.glu
    dtypes   = consts.FLOAT_DTYPES
    shapes   = yaml:glu (benchmark/core_shapes.yaml)
    inputs   = (generate_tensor_input(shape),) -- glu halves the last
               dimension, so every shape ends in an even 128.
"""

import torch

OP_NAME = "glu"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# yaml:glu
_SHAPES = [
    (4, 8, 512, 128),
    (4, 8, 1024, 128),
    (4, 8, 2048, 128),
    (4, 8, 3072, 128),
    (4, 8, 4096, 128),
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
    op = _resolve("torch.nn.functional.glu")
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "torch.nn.functional.glu is unavailable on this torch build"
        )
        return None
    return op


def grid():
    return [{"shape": list(shape)} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    inp = _generate_tensor_input(tuple(binding["shape"]), dtype, device)
    return (inp,), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {"shape": list(binding["shape"])},
    }
