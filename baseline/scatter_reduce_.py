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


"""NVIDIA native baseline for `scatter_reduce_`.

Mirrors test_scatter_reduce_legacy_inplace in benchmark/test_scatter_reduce.py:
    torch_op = torch.ops.aten.scatter_.reduce
    inputs   = (inp, -1, index, src), {"reduce": mode}
    modes    = "add", "multiply"      (LEGACY_REDUCE_MODES)
    dtypes   = consts.FLOAT_DTYPES

The grid here is built from the benchmark, NOT from the run logs, and that is
the point of this module.  The recorded bindings under this operator name carry
`reduce` values of "sum"/"prod"/"mean"/"amax"/"amin" and an `include_self`
keyword, and `aten::scatter_.reduce` has neither: its schema takes `*, str reduce`
only and accepts just "add" and "multiply", which is why the generated module
was refused ("reduce argument must be either add or multiply").  Those recorded
values belong to `scatter_reduce.two`, a different overload that this benchmark
does not use, so collecting against them would publish another operator's
numbers under this name.

The shapes are reused from the record -- they are this benchmark's 2D shape set
-- and the parameter combinations come from the benchmark's own
`scatter_reduce_input_fn_factory(legacy=True)`.

`index` is int64 whatever the loop dtype is, and its values have to be in range
for the scattered dimension, so it is built with the benchmark's randint.

The in-place variant feeds `src` the identity of its reduction -- zeros for
"add", ones for "multiply" -- so that repeated timed calls on the same
buffer do not drift the values and change what is being measured.
"""

import json

import torch

OP_NAME = "scatter_reduce_"
ATEN_OVERLOAD = "scatter_.reduce"
SCHEMA = "aten::scatter_.reduce(Tensor(a!) self, int dim, Tensor index, Tensor src, *, str reduce) -> Tensor(a!)"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_scatter_reduce.py: LEGACY_REDUCE_MODES
_REDUCE_MODES = ("add", "multiply")

# The 2D shapes this benchmark ran, as seen in the run logs.
_SHAPES = [
    [64, 64],
    [256, 256],
    [1024, 1024],
    [4096, 4096],
    [1024, 65536],
]

_DIM = -1
_DTYPE_NAMES = ["torch.bfloat16", "torch.float16", "torch.float32"]


def grid():
    return [
        {"shape": shape, "reduce": mode, "dtypes": _DTYPE_NAMES}
        for shape in _SHAPES
        for mode in _REDUCE_MODES
    ]


def key_shape(binding):
    return json.dumps(
        {"shape": binding["shape"], "reduce": binding["reduce"]}, sort_keys=True
    )


def unsupported_reason(binding, dtype):
    if str(dtype) not in binding["dtypes"]:
        return "dtype %s not recorded for this shape" % dtype
    return None


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    reduce = binding["reduce"]
    inp = torch.randn(shape, dtype=dtype, device=device)
    index = torch.randint(0, shape[_DIM], shape, dtype=torch.long, device=device)
    if reduce == "add":
        # The reduction's identity, so repeated in-place calls do not drift.
        src = torch.zeros(shape, dtype=dtype, device=device)
    elif reduce == "multiply":
        src = torch.ones(shape, dtype=dtype, device=device)
    else:
        src = torch.randn(shape, dtype=dtype, device=device)
    return (inp, _DIM, index, src), {"reduce": reduce}


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.scatter_.reduce".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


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
    if not named or set(named) == {"args", "kwargs"}:
        return {"inputs": describe_call(args, kwargs)}
    return {"inputs": named}
