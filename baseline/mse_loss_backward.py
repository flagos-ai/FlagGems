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


"""NVIDIA native baseline for `mse_loss_backward`.

Mirrors benchmark/test_mse_loss_backward.py:
    torch_op = torch.ops.aten.mse_loss_backward
    inputs   = (grad_output, input, target), {"reduction": 1}
    dtypes   = consts.FLOAT_DTYPES -- for all three tensors

`target` here is a real-valued tensor in the same dtype as the input, but
_recon keeps a set of parameter names it treats as indices and `target` is in
it, so the generated module handed this operator an int64 target.  That is
right for nll_loss and wrong for a regression loss: the half pass was refused
("Found dtype Long but expected Half").  It only fails on the accelerator --
the CPU kernel accepts the mixture -- which is why it surfaced on the
collection host.
"""

import json

import torch

from _common import randn_like_dtype

OP_NAME = "mse_loss_backward"
ATEN_OVERLOAD = "mse_loss_backward.default"
SCHEMA = "aten::mse_loss_backward(Tensor grad_output, Tensor self, Tensor target, int reduction) -> Tensor"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

_BINDINGS = json.loads(
    '[{"detail": [[[64, 64], [64, 64], [64, 64]], {"reduction": 1}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[256, 256], [256, 256], [256, 256]], {"reduction": 1}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[1024, 1024], [1024, 1024], [1024, 1024]], {"reduction": 1}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[4096, 4096], [4096, 4096], [4096, 4096]], {"reduction": 1}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[1024, 65536], [1024, 65536], [1024, 65536]], {"reduction": 1}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.mse_loss_backward".split("."):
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
    (grad_shape, inp_shape, target_shape), kwargs = binding["detail"]
    # The benchmark's own distribution, for all three tensors alike.
    grad_output = randn_like_dtype(tuple(grad_shape), dtype, device)
    inp = randn_like_dtype(tuple(inp_shape), dtype, device)
    target = randn_like_dtype(tuple(target_shape), dtype, device)
    return (grad_output, inp, target), {"reduction": kwargs["reduction"]}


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
