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


"""NVIDIA native baseline for `assert_async`.

Mirrors benchmark/test_assert_async.py:
    torch_op = torch._assert_async
    inputs   = (ones(shape, dtype), "Benchmark assert_async")
    dtypes   = bool, int32, float32, float16, bfloat16

The message argument is what the generated module tripped over.  It resolved
`torch.ops.aten._assert_async.default`, whose schema is `(Tensor self)`, and
passed the recorded two arguments to it ("expected at most 1 argument(s) but
received 2").  `torch._assert_async` is the interface the benchmark uses and
the one that dispatches to the `.msg` overload when a message is given, so
native() returns that.

The tensor is `ones`, not random: this operator asserts that its input is
non-zero, so a random tensor would make the benchmark fail rather than measure
anything.
"""

import json

import torch

OP_NAME = "assert_async"
ATEN_OVERLOAD = "_assert_async.msg"
SCHEMA = "aten::_assert_async.msg(Tensor self, str assert_msg) -> ()"
DTYPES = [torch.float16, torch.float32, torch.bfloat16, torch.bool, torch.int32]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

_BINDINGS = json.loads(
    '[{"detail": [[], "Benchmark assert_async"], "dtypes": ["torch.bfloat16", "torch.bool", "torch.float16", "torch.float32", "torch.int32"]}, {"detail": [[1], "Benchmark assert_async"], "dtypes": ["torch.bfloat16", "torch.bool", "torch.float16", "torch.float32", "torch.int32"]}, {"detail": [[1, 1], "Benchmark assert_async"], "dtypes": ["torch.bfloat16", "torch.bool", "torch.float16", "torch.float32", "torch.int32"]}, {"detail": [[1, 1, 1], "Benchmark assert_async"], "dtypes": ["torch.bfloat16", "torch.bool", "torch.float16", "torch.float32", "torch.int32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "_assert_async".split("."):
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
    shape, msg = binding["detail"]
    tensor = torch.ones(tuple(shape), dtype=dtype, device=device)
    return (tensor, msg), {}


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
