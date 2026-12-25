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


"""NVIDIA native baseline for `multi_margin_loss_backward_out`.

Mirrors test_multi_margin_loss_backward_out in benchmark/test_multi_margin_loss.py:
    torch_op = torch.ops.aten.multi_margin_loss_backward.grad_input
    cases    = p in (1, 2) x weighted in (False, True) x reduction in (0, 1, 2),
               each over the five [N, C] shapes
    dtypes   = consts.FLOAT_DTYPES plus float64

This replaces a generated shell.  The KernelGen snapshot in
tools/_common_generator_data.json records this benchmark as "custom timing/run
contract requires a dedicated adapter" and so synthesizes no contract at all,
which is why nothing was ever collected and there are no recorded bindings to
reuse.  The grid is therefore built from the benchmark's own parametrisation,
which makes it complete rather than a subset of what some earlier run happened
to log.

`target` is int64 class indices in [0, C) -- a real dtype of its own, and
values this operator indexes with, so out-of-range ones would fault.  `weight`
is per-class and absent for half the cases, which is a different workload, so
`weighted` is part of the key along with `p` and `reduction`.

`grad_output` is per-sample for reduction=0 (none) and a scalar otherwise;
`grad_input` is shaped like the input, as `torch.empty_like(input)`.
"""

import json

import torch

OP_NAME = "multi_margin_loss_backward_out"
ATEN_OVERLOAD = "multi_margin_loss_backward.grad_input"
SCHEMA = "aten::multi_margin_loss_backward.grad_input(Tensor grad_output, Tensor self, Tensor target, Scalar p, Scalar margin, Tensor? weight=None, int reduction=1, *, Tensor(a!) grad_input) -> Tensor(a!)"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16, torch.float64]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_multi_margin_loss.py: MultiMarginLossBenchmark.DEFAULT_SHAPES
_SHAPES = [
    [1, 64],
    [32, 64],
    [128, 256],
    [1024, 1000],
    [4096, 1000],
]
_P_VALUES = (1, 2)
_WEIGHTED = (False, True)
_REDUCTIONS = (0, 1, 2)
_MARGIN = 1.0


def grid():
    return [
        {"shape": shape, "p": p, "weighted": weighted, "reduction": reduction}
        for shape in _SHAPES
        for p in _P_VALUES
        for weighted in _WEIGHTED
        for reduction in _REDUCTIONS
    ]


def key_shape(binding):
    return json.dumps(
        {
            "shape": binding["shape"],
            "p": binding["p"],
            "weighted": binding["weighted"],
            "reduction": binding["reduction"],
        },
        sort_keys=True,
    )


def _forward_args(binding, dtype, device):
    """The (input, target, p, margin, weight, reduction) the benchmark yields."""
    n, c = binding["shape"]
    inp = torch.randn((n, c), dtype=dtype, device=device)
    # int64 class indices, in range for C: this operator indexes with them.
    target = torch.randint(0, c, (n,), dtype=torch.int64, device=device)
    weight = (
        torch.randn((c,), dtype=dtype, device=device) if binding["weighted"] else None
    )
    return inp, target, binding["p"], _MARGIN, weight, binding["reduction"]


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.multi_margin_loss_backward.grad_input".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def _grad_output(binding, dtype, device):
    n = binding["shape"][0]
    shape = (n,) if binding["reduction"] == 0 else ()
    return torch.randn(shape, dtype=dtype, device=device)


def build_inputs(binding, dtype, device):
    forward = _forward_args(binding, dtype, device)
    grad_output = _grad_output(binding, dtype, device)
    grad_input = torch.empty_like(forward[0])
    return (grad_output, *forward), {"grad_input": grad_input}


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
