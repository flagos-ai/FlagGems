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


"""NVIDIA native baseline for `fused_moving_avg_obs_fq_helper`.

Mirrors benchmark/test_fused_moving_avg_obs_fq_helper.py, whose reference is a
wrapper that forwards all thirteen arguments to
`torch.ops.aten._fused_moving_avg_obs_fq_helper`.  native() keeps the wrapper's
parameter names, which the matcher binds against, and calls that one operator.

Almost nothing here follows the loop dtype, and the generated module gave
everything the loop dtype:

    inp                         float32 (the only declared dtype anyway)
    observer_on, fake_quant_on  int64 scalars, both 1
    running_min, running_max    float32, filled with -0.5 and +0.5
    scale                       float32 ones
    zero_point                  int32 zeros

The int32 zero_point is what the host reported ("expected scalar type Int but
found Float").  The observer values matter as much as the dtypes: this operator
folds the observed range into the running min/max, so a random pair where min
exceeds max is rejected outright ("In ChooseQuantizationParams, min should be
less than or equal to max").
"""

import json

import torch

OP_NAME = "fused_moving_avg_obs_fq_helper"
ATEN_OVERLOAD = "_fused_moving_avg_obs_fq_helper.default"
SCHEMA = "aten::_fused_moving_avg_obs_fq_helper(Tensor self, Tensor observer_on, Tensor fake_quant_on, Tensor(a!) running_min, Tensor(b!) running_max, Tensor(c!) scale, Tensor(d!) zero_point, float averaging_const, int quant_min, int quant_max, int ch_axis, bool per_row_fake_quant=False, bool symmetric_quant=False) -> (Tensor output, Tensor mask)"  # noqa: E501
DTYPES = [torch.float32]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

_RUNNING_MIN = -0.5
_RUNNING_MAX = 0.5

_BINDINGS = json.loads(
    '[{"detail": [[1073741824], [], [], [1], [1], [1], [1], 0.01, 0, 255, 0, false, false], "dtypes": ["torch.float32"]}, {"detail": [[64, 64], [], [], [64], [64], [64], [64], 0.01, 0, 255, 0, true, false], "dtypes": ["torch.float32"]}, {"detail": [[4096, 4096], [], [], [4096], [4096], [4096], [4096], 0.01, 0, 255, 0, true, false], "dtypes": ["torch.float32"]}, {"detail": [[64, 512, 512], [], [], [64], [64], [64], [64], 0.01, 0, 255, 0, true, false], "dtypes": ["torch.float32"]}, {"detail": [[1024, 1024, 1024], [], [], [1024], [1024], [1024], [1024], 0.01, 0, 255, 0, true, false], "dtypes": ["torch.float32"]}]'  # noqa: E501
)


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._fused_moving_avg_obs_fq_helper
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        return None

    def torch_fused_moving_avg_obs_fq_helper(
        inp,
        observer_on,
        fake_quant_on,
        running_min,
        running_max,
        scale,
        zero_point,
        averaging_const,
        quant_min,
        quant_max,
        ch_axis,
        per_row_fake_quant,
        symmetric_quant,
    ):
        return op(
            inp,
            observer_on,
            fake_quant_on,
            running_min,
            running_max,
            scale,
            zero_point,
            averaging_const,
            quant_min,
            quant_max,
            ch_axis,
            per_row_fake_quant,
            symmetric_quant,
        )

    return torch_fused_moving_avg_obs_fq_helper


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
    inp_shape = detail[0]
    n = detail[3][0]
    averaging_const, quant_min, quant_max, ch_axis = detail[7:11]
    per_row_fake_quant, symmetric_quant = detail[11], detail[12]
    inp = torch.randn(tuple(inp_shape), dtype=torch.float32, device=device)
    observer_on = torch.tensor(1, dtype=torch.long, device=device)
    fake_quant_on = torch.tensor(1, dtype=torch.long, device=device)
    running_min = torch.full((n,), _RUNNING_MIN, dtype=torch.float32, device=device)
    running_max = torch.full((n,), _RUNNING_MAX, dtype=torch.float32, device=device)
    scale = torch.ones((n,), dtype=torch.float32, device=device)
    zero_point = torch.zeros((n,), dtype=torch.int32, device=device)
    return (
        inp,
        observer_on,
        fake_quant_on,
        running_min,
        running_max,
        scale,
        zero_point,
        averaging_const,
        quant_min,
        quant_max,
        ch_axis,
        per_row_fake_quant,
        symmetric_quant,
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
