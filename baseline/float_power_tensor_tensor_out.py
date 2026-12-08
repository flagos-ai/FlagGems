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


"""NVIDIA native baseline for `float_power_tensor_tensor_out`.

Mirrors test_float_power_tensor_tensor_out in benchmark/test_float_power.py:
    torch_op = torch.ops.aten.float_power.Tensor_Tensor_out      (on NVIDIA; only Kunlunxin
                                               substitutes a wrapper)
    dtypes   = consts.FLOAT_DTYPES

`out` is float64 and nothing else: float_power promotes to double by
definition, and the benchmark allocates `torch.empty(shape,
dtype=torch.float64)`.  The generated module this replaces gave the buffer the
loop dtype and the operator refused it ("the output given to float_power has
dtype Half but the operation's result requires dtype Double").

The operands keep the benchmark's ranges -- base in [0.25, 1.25) and exponent
in [-2, 2) -- so the measured work is a real power, not a degenerate one.
"""

import json

import torch

OP_NAME = "float_power_tensor_tensor_out"
ATEN_OVERLOAD = "float_power.Tensor_Tensor_out"
SCHEMA = "aten::float_power.Tensor_Tensor_out(Tensor self, Tensor exponent, *, Tensor(a!) out) -> Tensor(a!)"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

# The out buffer is always float64; see the module docstring.
_OUT_DTYPE = torch.float64

_BINDINGS = json.loads(
    '[{"detail": [[[4], [4]], {"out": [4]}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[1024], [1024]], {"out": [1024]}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[65536], [65536]], {"out": [65536]}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[512, 512], [512, 512]], {"out": [512, 512]}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[2048, 2048], [2048, 2048]], {"out": [2048, 2048]}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.float_power.Tensor_Tensor_out".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"detail": b["detail"], "dtypes": b["dtypes"]} for b in _BINDINGS]


def key_shape(binding):
    return json.dumps(binding["detail"], sort_keys=True)


def unsupported_reason(binding, dtype):
    # Only the (shape, dtype) pairs the benchmark actually ran are valid.
    if str(dtype) not in binding["dtypes"]:
        return "dtype %s not recorded for this shape" % dtype
    return None


def build_inputs(binding, dtype, device):
    (base_shape, exponent_shape), kwargs = binding["detail"]
    base_tensor = torch.rand(tuple(base_shape), dtype=dtype, device=device).add_(0.25)
    exponent = torch.rand(tuple(exponent_shape), dtype=dtype, device=device)
    exponent = exponent.mul_(4).sub_(2)
    out = torch.empty(tuple(kwargs["out"]), dtype=_OUT_DTYPE, device=device)
    return (base_tensor, exponent), {"out": out}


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
