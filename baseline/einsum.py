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


"""NVIDIA native baseline for `einsum`.

Mirrors benchmark/test_einsum.py, which runs ten separate benchmarks under this
one operator name:
    torch_op = torch.einsum
    dtypes   = consts.FLOAT_DTYPES

The generated shell refused with "repository/external import: from
.generated_operator_utils import OperatorBenchmark".

The EQUATION is the workload, not the shape: "ij,jk->ik" is a matmul,
"ijk->" a full reduction, "ii->i" a diagonal read, "...ij,...jk->...ik" a
batched matmul over leading axes.  Each equation also comes with its own shape
list and its own rule for turning a case into operand shapes, so the grid below
pairs each equation with the shapes its own benchmark sets, and both go into
the key.

The operand shapes follow the benchmark's _case_fn:

    "ij,jk->ik"            (b, m, n, k) -> (m, k), (k, n)
    "bij,bjk->bik"         (b, m, n, k) -> (b, m, k), (b, k, n)
    "i,i->"                shape        -> shape, shape
    "i,j->ij"              (m, n)       -> (m,), (n,)
    "...ij,...jk->...ik"   (b, h, m, k, n) -> (b, h, m, k), (b, h, k, n)
    anything else          shape        -> shape        (single operand)
"""

import json

import torch

OP_NAME = "einsum"
ATEN_OVERLOAD = "einsum.default"
SCHEMA = "aten::einsum(str equation, Tensor[] tensors, *, int[]? path=None) -> Tensor"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# EinsumBenchmark.DEFAULT_SHAPES, used by the two chained-matmul equations.
_MATMUL_SHAPES = [
    [1, 512, 512, 512],
    [1, 1024, 1024, 1024],
    [16, 512, 512, 512],
]
_SQUARE_2D = [[1024, 1024], [4096, 4096]]
_CUBE_3D = [[64, 64, 64], [128, 128, 128]]

# Each equation with the shapes its own benchmark sets.
_CASES = [
    ("ij,jk->ik", _MATMUL_SHAPES),
    ("bij,bjk->bik", _MATMUL_SHAPES),
    ("i,i->", [[1024], [4096], [65536]]),
    ("i,j->ij", _SQUARE_2D),
    ("ii->", _SQUARE_2D),
    ("ii->i", _SQUARE_2D),
    ("ij->ji", _SQUARE_2D),
    ("ijk->", _CUBE_3D),
    ("ijk->j", _CUBE_3D),
    ("...ij,...jk->...ik", [[2, 4, 64, 64, 128], [2, 8, 128, 128, 256]]),
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "einsum".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def _operand_shapes(equation, shape):
    """benchmark/test_einsum.py: _case_fn."""
    if equation == "ij,jk->ik":
        _b, m, n, k = shape
        return [[m, k], [k, n]]
    if equation == "bij,bjk->bik":
        b, m, n, k = shape
        return [[b, m, k], [b, k, n]]
    if equation == "i,i->":
        return [list(shape), list(shape)]
    if equation == "i,j->ij":
        m, n = shape
        return [[m], [n]]
    if equation == "...ij,...jk->...ik":
        b, h, m, k, n = shape
        return [[b, h, m, k], [b, h, k, n]]
    return [list(shape)]


def grid():
    return [
        {"equation": equation, "shape": shape}
        for equation, shapes in _CASES
        for shape in shapes
    ]


def key_shape(binding):
    return json.dumps(
        {"equation": binding["equation"], "shape": binding["shape"]}, sort_keys=True
    )


def build_inputs(binding, dtype, device):
    equation = binding["equation"]
    operands = [
        torch.randn(tuple(dims), dtype=dtype, device=device)
        for dims in _operand_shapes(equation, binding["shape"])
    ]
    return (equation, *operands), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    baseline.py matches either by real parameter names (path B) or by the
    args/kwargs envelope (path A). C-implemented operators expose only
    (*args, **kwargs) to inspect, so binding yields the envelope itself; in
    that case emit path A rather than a dict with literal "args"/"kwargs" keys
    nested one level too deep.
    """
    import inspect

    from _common import describe as describe_call

    op = native()
    args, kwargs = build_inputs(binding, dtype, "cuda")
    try:
        bound = inspect.signature(op).bind(*args, **kwargs)
        bound.apply_defaults()
        named = describe_call((), bound.arguments)["kwargs"]
    except (TypeError, ValueError):
        named = None
    if not named or {"args", "kwargs"} & set(named):
        return {"inputs": describe_call(args, kwargs)}
    return {"inputs": named}
