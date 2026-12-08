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


"""NVIDIA native baseline for `multilabel_margin_loss`.

Mirrors benchmark/test_multilabel_margin_loss.py:
    torch_op = torch.ops.aten.multilabel_margin_loss
    cases    = reduction in (0, 1, 2) x density in ("half", "single"),
               each over the seven core [N, C] shapes
    dtypes   = consts.FLOAT_DTYPES plus float64

This replaces a generated shell: the KernelGen snapshot records this benchmark
only as "external import: import flag_gems" and synthesizes nothing, so there
are no recorded bindings and the grid is built from the benchmark's own
parametrisation instead.

`target` is the part that cannot be materialized from a shape.  This operator
reads each row as a list of class indices terminated by -1, so the benchmark
fills the row with -1 and then writes an ascending prefix of real indices --
one index for "single" density, C // 2 for "half".  A random int64 tensor
would be a different workload (and mostly invalid), and a tensor in the loop
dtype would be rejected outright.
"""

import json

import torch

OP_NAME = "multilabel_margin_loss"
ATEN_OVERLOAD = "multilabel_margin_loss.default"
SCHEMA = "aten::multilabel_margin_loss(Tensor self, Tensor target, int reduction=1) -> Tensor"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16, torch.float64]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_multilabel_margin_loss.py: CORE_SHAPES
_SHAPES = [
    [8, 128],
    [32, 256],
    [16, 512],
    [8, 1024],
    [2, 2048],
    [1, 4096],
    [1, 8192],
]
_REDUCTIONS = (0, 1, 2)
_DENSITIES = ("half", "single")


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.multilabel_margin_loss".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [
        {"shape": shape, "reduction": reduction, "density": density}
        for shape in _SHAPES
        for reduction in _REDUCTIONS
        for density in _DENSITIES
    ]


def key_shape(binding):
    return json.dumps(
        {
            "shape": binding["shape"],
            "reduction": binding["reduction"],
            "density": binding["density"],
        },
        sort_keys=True,
    )


def build_inputs(binding, dtype, device):
    n, c = binding["shape"]
    inp = torch.randn((n, c), dtype=dtype, device=device)
    # -1 terminates each row's index list; see the module docstring.
    target = torch.full((n, c), -1, dtype=torch.int64, device=device)
    keep = 1 if binding["density"] == "single" else max(1, c // 2)
    ids = torch.arange(c, dtype=torch.int64, device=device)
    target[:, :keep] = ids[:keep]
    return (inp, target, binding["reduction"]), {}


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
