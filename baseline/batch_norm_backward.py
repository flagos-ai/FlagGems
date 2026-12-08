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


"""NVIDIA native baseline for `batch_norm_backward`.

Mirrors benchmark/test_batch_norm_backward.py:
    torch_op = torch.ops.aten.native_batch_norm_backward
    dtypes   = consts.FLOAT_DTYPES   (grad_out, input, weight, running stats)

`save_mean` and `save_invstd` are float32 whatever the input dtype is -- batch
norm keeps its statistics in single precision, the benchmark allocates them
that way, and the CUDA kernel enforces it.  The generated module this replaces
materialized them with the loop dtype and the half pass was refused ("Expected
save_mean to have type Float but got Half").  It happens to run on the CPU,
which is why the failure only showed up on the collection host.

`running_mean` is zeros and `running_var` is ones, as the benchmark builds them
when the forward had none: a negative variance is not a state this operator is
ever given.
"""

import json

import torch

OP_NAME = "batch_norm_backward"
ATEN_OVERLOAD = "native_batch_norm_backward.default"
SCHEMA = "aten::native_batch_norm_backward(Tensor grad_out, Tensor input, Tensor? weight, Tensor? running_mean, Tensor? running_var, Tensor? save_mean, Tensor? save_invstd, bool train, float eps, bool[3] output_mask) -> (Tensor, Tensor, Tensor)"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# The statistics the kernel requires in single precision.
_STAT_DTYPE = torch.float32

_BINDINGS = json.loads(
    '[{"detail": [[4, 16, 64, 4], [4, 16, 64, 4], [16], [16], [16], [16], [16], true, 1e-05, [true, true, true]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[16, 16, 8, 48], [16, 16, 8, 48], [16], [16], [16], [16], [16], true, 1e-05, [true, true, true]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[16, 16, 8, 88], [16, 16, 8, 88], [16], [16], [16], [16], [16], true, 1e-05, [true, true, true]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[16, 16, 128], [16, 16, 128], [16], [16], [16], [16], [16], true, 1e-05, [true, true, true]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[20, 6, 65536], [20, 6, 65536], [6], [6], [6], [6], [6], true, 1e-05, [true, true, true]], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.native_batch_norm_backward".split("."):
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
    detail = binding["detail"]
    grad_shape, inp_shape = detail[0], detail[1]
    channels = detail[2][0]
    train, eps, output_mask = detail[7], detail[8], detail[9]
    grad_out = torch.randn(tuple(grad_shape), dtype=dtype, device=device)
    inp = torch.randn(tuple(inp_shape), dtype=dtype, device=device)
    weight = torch.randn((channels,), dtype=dtype, device=device)
    running_mean = torch.zeros(channels, dtype=dtype, device=device)
    running_var = torch.ones(channels, dtype=dtype, device=device)
    # Single precision, whatever the input dtype is: see the module docstring.
    save_mean = torch.randn(channels, dtype=_STAT_DTYPE, device=device)
    save_invstd = torch.randn(channels, dtype=_STAT_DTYPE, device=device)
    return (
        grad_out,
        inp,
        weight,
        running_mean,
        running_var,
        save_mean,
        save_invstd,
        train,
        eps,
        list(output_mask),
    ), {}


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
