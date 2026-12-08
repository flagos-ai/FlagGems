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


"""NVIDIA native baseline for `kl_div`.

Mirrors benchmark/test_kl_div.py:
    torch_op = torch.ops.aten.kl_div
    inputs   = (randn(shape), rand(shape))
    dtypes   = consts.FLOAT_DTYPES

The operator rejects integer input ("kl_div: Integral inputs not supported."),
which is how the generated module failed: it carried the collector's wider
dtype list.  The benchmark only ever runs the floating dtypes, so those are the
only ones declared here.

`target` is `rand`, not `randn`: it is a probability, and the divergence of a
negative target is not what the benchmark measures.
"""

import json

import torch

OP_NAME = "kl_div"
ATEN_OVERLOAD = "kl_div.default"
SCHEMA = "aten::kl_div(Tensor self, Tensor target, int reduction=1, *, bool log_target=False) -> Tensor"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

_BINDINGS = json.loads(
    '[{"detail": [[64, 64], [64, 64]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[256, 256], [256, 256]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[1024, 1024], [1024, 1024]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[4096, 4096], [4096, 4096]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[1024, 65536], [1024, 65536]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.kl_div".split("."):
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
    inp_shape, target_shape = binding["detail"]
    inp = torch.randn(tuple(inp_shape), dtype=dtype, device=device)
    target = torch.rand(tuple(target_shape), dtype=dtype, device=device)
    return (inp, target), {}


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
