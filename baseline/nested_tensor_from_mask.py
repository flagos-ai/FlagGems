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


"""NVIDIA native baseline for `nested_tensor_from_mask`.

Mirrors benchmark/test_nested_tensor_from_mask.py:
    torch_op = torch._nested_tensor_from_mask
    inputs   = (randn(N, L, D), mask)
    dtypes   = consts.FLOAT_DTYPES   (the padded tensor's dtype)

The mask is boolean and stays boolean whatever the tensor dtype is, which is
how the generated module failed: materializing it with the loop dtype handed
the operator a half-precision mask ("Expected mask to be of ScalarType Bool,
but got Half instead").

It also has to be left-aligned -- true for the first `lengths[i]` positions of
row i and false after -- so it is rebuilt with the benchmark's comparison
against an arange rather than materialized at random.
"""

import json

import torch

OP_NAME = "nested_tensor_from_mask"
ATEN_OVERLOAD = "_nested_tensor_from_mask.default"
SCHEMA = "aten::_nested_tensor_from_mask(Tensor t, Tensor mask, bool mask_check=True) -> Tensor"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

_BINDINGS = json.loads(
    '[{"detail": [[16, 64, 64], [16, 64]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[32, 128, 64], [32, 128]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[64, 256, 128], [64, 256]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[128, 512, 128], [128, 512]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "_nested_tensor_from_mask".split("."):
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
    (n, length, d), _mask_shape = binding["detail"]
    t = torch.randn(n, length, d, dtype=dtype, device=device)
    lengths = torch.randint(0, length + 1, (n,), device=device)
    idx = torch.arange(length, device=device).unsqueeze(0)
    mask = idx < lengths.unsqueeze(1)
    return (t, mask), {}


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
