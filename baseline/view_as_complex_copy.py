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


"""NVIDIA native baseline for `view_as_complex_copy`.

Mirrors benchmark/test_view_as_complex_copy.py
(ViewAsComplexCopyBenchmark(base.Benchmark)):
    op_name  = "view_as_complex_copy"
    torch_op = torch.ops.aten.view_as_complex_copy
    dtypes   = BENCH_DTYPES
    shapes   = VIEW_AS_COMPLEX_COPY_SHAPES, (shape, row_strided) pairs listed
               in the benchmark rather than taken from core_shapes.yaml.
    inputs   = (operand,), built with torch.randn directly

dtypes follow the benchmark's own derivation: float16 -> complex32,
float32 -> complex64, float64 -> complex128. bfloat16 is rejected outright by
view_as_complex_copy and is dropped from consts.FLOAT_DTYPES; float64 is added
because this baseline targets NVIDIA, which has an fp64 datapath (the
benchmark drops it only for enflame gcu400). That vendor test is resolved here
at authoring time so no FlagGems import is needed.

row_strided feeds the even rows of a double-height pool, a non-contiguous
batch view that exercises the strided gather path. (4096, 8192, 2) appears
both strided and contiguous, so key_shape() carries the flag -- on shape
alone the two cases would collide.
"""

import torch

OP_NAME = "view_as_complex_copy"
DTYPES = [torch.float16, torch.float32, torch.float64]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "torch.ops.aten.view_as_complex_copy is unavailable on this torch build"
)

# (shape, row_strided), mirroring the benchmark; see module docstring.
_SHAPES = [
    ((2048, 1024, 2), False),
    ((4096, 4096, 2), False),
    ((8, 4096, 4096, 2), False),
    ((4096, 8192, 2), False),
    ((16, 4096, 2048, 2), False),
    ((4096, 8192, 2), True),
]

_COMPLEX_OF = {
    torch.float16: "torch.complex32",
    torch.float32: "torch.complex64",
    torch.float64: "torch.complex128",
}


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
    op = _resolve("torch.ops.aten.view_as_complex_copy")
    return op if callable(op) else None


def grid():
    return [
        {"shape": list(shape), "row_strided": strided} for shape, strided in _SHAPES
    ]


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    if binding["row_strided"]:
        pool = torch.randn((shape[0] * 2,) + shape[1:], dtype=dtype, device=device)
        return (pool[::2],), {}
    return (torch.randn(shape, dtype=dtype, device=device),), {}


def key_shape(binding):
    shape = "x".join(str(d) for d in binding["shape"])
    return f"{shape}_strided" if binding["row_strided"] else shape


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    # Both cases carry stride, because (4096, 8192, 2) is benchmarked twice and
    # the layout is the only thing that separates them. Recording it on the
    # strided case alone would leave the contiguous record matching both calls,
    # and lookup() rejects two candidates as ambiguous.
    stride, acc = [], 1
    for dim in reversed(shape):
        stride.insert(0, acc)
        acc *= dim
    if binding["row_strided"]:
        # The even rows of a double-height pool: strides below the batch
        # dimension are unchanged, the batch stride is doubled.
        stride[0] *= 2
    described = {"shape": shape, "dtype": dt, "stride": stride}
    return {
        "inputs": {"args": [described], "kwargs": {}},
        "outputs": {
            "out": {"shape": shape[:-1], "dtype": _COMPLEX_OF[dtype]},
        },
        "dims": {"shape": shape, "row_strided": binding["row_strided"]},
    }
