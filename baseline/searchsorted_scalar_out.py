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


"""NVIDIA native baseline for `searchsorted_scalar_out`.

Mirrors SearchsortedScalarOutBenchmark in benchmark/test_searchsorted.py:
    torch_op = torch.searchsorted
    cases    = (sequence shape, right, out_int32) triples
    dtypes   = the SEQUENCE dtype; the scalar follows it (0.0 / 0)

The out buffer's dtype is chosen by the case's own `out_int32` flag --
`torch.empty((), dtype=torch.int32 if out_int32 else torch.int64)` -- and not
by the loop dtype, which is how the generated module was refused ("output
tensor's dtype is wrong, it can only be Int(int32) or Long(int64)").

The sequence must be sorted for a binary search to be the workload, so it is
rebuilt with the benchmark's linspace construction instead of being
materialized at random.  The recorded scalar is 0.0 for the floating dtypes and
0 for the integer ones, which is what splits the three cases into six
bindings; unsupported_reason keeps each binding to the dtypes it belongs to.
"""

import json

import torch

OP_NAME = "searchsorted_scalar_out"
ATEN_OVERLOAD = "searchsorted.Scalar_out"
SCHEMA = "aten::searchsorted.Scalar_out(Tensor sorted_sequence, Scalar self, *, bool out_int32=False, bool right=False, str? side=None, Tensor? sorter=None, Tensor(a!) out) -> Tensor(a!)"  # noqa: E501
DTYPES = [
    torch.float16,
    torch.float32,
    torch.bfloat16,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

_BINDINGS = json.loads(
    '[{"detail": [[[1024], 0.0], {"out": [], "out_int32": false, "right": false}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[4096], 0.0], {"out": [], "out_int32": false, "right": true}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[8192], 0.0], {"out": [], "out_int32": true, "right": false}], "dtypes": ["torch.bfloat16", "torch.float16", "torch.float32"]}, {"detail": [[[1024], 0], {"out": [], "out_int32": false, "right": false}], "dtypes": ["torch.int16", "torch.int32", "torch.int8", "torch.uint8"]}, {"detail": [[[4096], 0], {"out": [], "out_int32": false, "right": true}], "dtypes": ["torch.int16", "torch.int32", "torch.int8", "torch.uint8"]}, {"detail": [[[8192], 0], {"out": [], "out_int32": true, "right": false}], "dtypes": ["torch.int16", "torch.int32", "torch.int8", "torch.uint8"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "searchsorted".split("."):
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
    if str(dtype) not in binding["dtypes"]:
        return "dtype %s not recorded for this shape" % dtype
    # The recorded scalar tells which half of the dtype list a binding is for:
    # the benchmark yields 0.0 for a floating sequence and 0 for an integer one.
    recorded_is_float = isinstance(binding["detail"][0][1], float)
    if recorded_is_float != dtype.is_floating_point:
        return "scalar %r does not belong to dtype %s" % (
            binding["detail"][0][1],
            dtype,
        )
    return None


def _bounds(dtype):
    if dtype == torch.uint8:
        return 0, 255
    if dtype == torch.int8:
        return -120, 120
    if dtype == torch.int16:
        return -2048, 2048
    return -4096, 4096


def _make_monotonic(shape, dtype, device):
    low, high = _bounds(dtype)
    base = torch.linspace(low, high, steps=shape[-1], dtype=torch.float32, device="cpu")
    base = base if dtype.is_floating_point else base.round()
    base = base.to(dtype).to(device)
    view_shape = (1,) * (len(shape) - 1) + (shape[-1],)
    return base.reshape(view_shape).expand(shape).contiguous()


def build_inputs(binding, dtype, device):
    (sequence_shape, value), kwargs = binding["detail"]
    sorted_sequence = _make_monotonic(tuple(sequence_shape), dtype, device)
    out_dtype = torch.int32 if kwargs["out_int32"] else torch.int64
    out = torch.empty((), dtype=out_dtype, device=device)
    return (sorted_sequence, value), {
        "out_int32": kwargs["out_int32"],
        "right": kwargs["right"],
        "out": out,
    }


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
