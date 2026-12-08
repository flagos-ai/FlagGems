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


"""NVIDIA native baseline for `pack_padded_sequence`.

Mirrors benchmark/test_pack_padded_sequence.py:
    torch_op = torch.ops.aten._pack_padded_sequence
    inputs   = (randn(T, B, F), lengths, False)
    dtypes   = consts.FLOAT_DTYPES   (the input tensor's dtype)

`lengths` is an int64 tensor that stays on the HOST -- the benchmark builds it
with `torch.linspace(..., dtype=torch.int64)` and no device -- while the
generated module materialized it with the loop dtype on the accelerator
("'lengths' argument should be a 1D CPU int64 tensor, but got 1D cuda:0 Half
tensor").

Its values are a descending run clamped at 1, which this operator requires: it
walks the lengths to lay out the packed batch sizes.
"""

import json

import torch

OP_NAME = "pack_padded_sequence"
ATEN_OVERLOAD = "_pack_padded_sequence.default"
SCHEMA = "aten::_pack_padded_sequence(Tensor input, Tensor lengths, bool batch_first) -> (Tensor, Tensor)"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

_BINDINGS = json.loads(
    '[{"detail": [[16, 8, 64], [8], false], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[32, 16, 128], [16], false], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[64, 32, 256], [32], false], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[128, 64, 256], [64], false], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[256, 128, 512], [128], false], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten._pack_padded_sequence".split("."):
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
    (time_steps, batch_size, feat_size), _lengths_shape, batch_first = binding["detail"]
    inp = torch.randn(time_steps, batch_size, feat_size, dtype=dtype, device=device)
    # Deliberately on the host and in int64: see the module docstring.
    lengths = torch.linspace(time_steps, 1, steps=batch_size, dtype=torch.int64).clamp(
        min=1
    )
    lengths, _ = torch.sort(lengths, descending=True)
    return (inp, lengths, batch_first), {}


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
