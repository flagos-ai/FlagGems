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

"""NVIDIA native baseline for `topk`.

Mirrors benchmark/test_special_perf.py (`TopKBenchmark`, a
`base.GenericBenchmark2DOnly`):
    op_name  = "topk"
    torch_op = torch.topk
    dtypes   = consts.FLOAT_DTYPES
    shapes   = TopKBenchmark.set_shapes -- a fixed list, not core_shapes.yaml.
               Each entry is either a plain shape, whose k is the size of the
               last dimension clamped to 5, or an explicit (shape, k) pair.
    inputs   = _input_fn: (inp, k), with dim defaulting to the last one.

The vendor-gated `TopKAscendBenchmark` in the same file is deliberately
ignored; this baseline is the NVIDIA path.
"""

import json

import torch

OP_NAME = "topk"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# TopKBenchmark.set_shapes -- a plain shape, or (shape, k)
_SHAPES = [
    (64, 64),
    (4096, 4096),
    (10000, 256),
    (10000, 65536),
    (4, 128),
    (8, 256),
    (64, 128, 8),
    (64, 1024, 32),
    (64, 8192, 128),
    (128, 32768, 256),
    ((4, 128, 64), 5),
    ((4, 128, 64), 64),
    ((8, 512, 32), 32),
    ((16, 1024, 256), 256),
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
    op = _resolve("torch.topk")
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = "torch.topk is unavailable on this torch build"
        return None
    return op


def _split(entry):
    """Return (shape, k) for either entry form."""
    if isinstance(entry[0], (tuple, list)):
        shape, k = entry
        return tuple(shape), k
    return tuple(entry), min(5, entry[-1])


def grid():
    return [
        {"shape": list(shape), "k": k}
        for shape, k in (_split(entry) for entry in _SHAPES)
    ]


def key_shape(binding):
    """`(4, 128, 64)` appears twice with different k, so k belongs in the key."""
    return json.dumps(
        {"shape": list(binding["shape"]), "k": binding["k"]}, sort_keys=True
    )


def build_inputs(binding, dtype, device):
    inp = _generate_tensor_input(tuple(binding["shape"]), dtype, device)
    return (inp, binding["k"]), {}


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {"shape": list(binding["shape"]), "k": binding["k"]},
    }
