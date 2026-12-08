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


"""NVIDIA native baseline for `median_dim_values`.

Mirrors test_median_dim_values in benchmark/test_median.py:
    torch_op = torch.median
    inputs   = (inp, dim), {"keepdim": ..., "out": (values, indices)}
    dtypes   = consts.FLOAT_DTYPES plus consts.INT_DTYPES

The generated module refused with "no shapes in run logs" -- nothing was ever
collected for it -- so the cases come from the `median_dim_values` entry of
benchmark/core_shapes.yaml.  Four of the seven entries are a bare shape, and
for those the benchmark derives `dim` and `keepdim` from the case's position in
the list:

    keepdim = (case_id % 3 == 0)
    dim     = 0 if len(shape) == 1 else (len(shape) - 1 if case_id % 2 == 0 else 0)

The remaining three entries carry their own [shape, dim, keepdim].  Both forms
are resolved below, so the cases are the benchmark's own rather than a guess;
`dim` and `keepdim` are in the key because they change the reduction.

`out` is a (values, indices) pair: values in the input dtype, indices int64,
both shaped by whether the reduced axis is kept.
"""

import json

import torch

from _common import randn_like_dtype

OP_NAME = "median_dim_values"
ATEN_OVERLOAD = "median.dim_values"
SCHEMA = "aten::median.dim_values(Tensor self, int dim, bool keepdim=False, *, Tensor(a!) values, Tensor(b!) indices) -> (Tensor(a!) values, Tensor(b!) indices)"  # noqa: E501
DTYPES = [
    torch.float16,
    torch.float32,
    torch.bfloat16,
    torch.int16,
    torch.int32,
]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

# benchmark/core_shapes.yaml: median_dim_values, with the position-dependent
# dim/keepdim already resolved (see the module docstring).
_CASES = [
    [[1536, 640], 1, True],
    [[144, 8192], 0, False],
    [[768, 1536], 1, False],
    [[32, 384, 128], 0, True],
    [[32, 384, 128], 1, False],
    [[640, 1536], 0, False],
    [[8, 64, 384, 64], 2, False],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "median".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [
        {"shape": shape, "dim": dim, "keepdim": keepdim}
        for shape, dim, keepdim in _CASES
    ]


def key_shape(binding):
    return json.dumps(
        {
            "shape": binding["shape"],
            "dim": binding["dim"],
            "keepdim": binding["keepdim"],
        },
        sort_keys=True,
    )


def build_inputs(binding, dtype, device):
    shape = list(binding["shape"])
    dim, keepdim = binding["dim"], binding["keepdim"]
    inp = randn_like_dtype(tuple(shape), dtype, device)
    out_shape = list(shape)
    if keepdim:
        out_shape[dim] = 1
    else:
        del out_shape[dim]
    values = torch.empty(out_shape, dtype=dtype, device=device)
    indices = torch.empty(out_shape, dtype=torch.int64, device=device)
    return (inp, dim), {"keepdim": keepdim, "out": (values, indices)}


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
