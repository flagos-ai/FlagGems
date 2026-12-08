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


"""NVIDIA native baseline for `convolution_mode`.

Mirrors benchmark/test_convolution_mode.py:
    torch_op = torch.ops.aten._convolution_mode
    cases    = (batch, in_c, in_h, in_w, out_c, kernel_h, kernel_w, stride,
                padding, dilation, groups)
    dtypes   = consts.FLOAT_DTYPES

`padding` here is a STRING mode, "valid" or "same", not a size -- that is what
distinguishes this overload -- and "same" requires unit strides.  The generated
shell refused with "Legacy generator ignores selected self.shapes; dedicated
planner required", so the case list is inlined from the benchmark.

The benchmark yields a single dict, and base.py routes a dict into kwargs, so
every argument is passed by keyword and none positionally.  build_inputs
reproduces that exactly -- the envelope the matcher compares has an empty args
list -- because a positional call would describe differently and match nothing.

The weight shape follows from the case: (out_c, in_c // groups, kernel_h,
kernel_w).  `bias` is None throughout.
"""

import json

import torch

OP_NAME = "convolution_mode"
ATEN_OVERLOAD = "_convolution_mode"
SCHEMA = "aten::_convolution_mode(Tensor input, Tensor weight, Tensor? bias, SymInt[] stride, str padding, SymInt[] dilation, SymInt groups) -> Tensor"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_convolution_mode.py: DEFAULT_SHAPES
_CASES = [
    [16, 32, 24, 24, 24, 3, 3, 1, "valid", 1, 1],
    [32, 64, 128, 128, 32, 3, 3, 1, "valid", 1, 1],
    [32, 64, 210, 210, 16, 5, 5, 1, "valid", 1, 1],
    [16, 32, 24, 24, 24, 3, 3, 1, "same", 1, 1],
    [32, 64, 128, 128, 32, 3, 3, 1, "same", 1, 1],
    [32, 64, 210, 210, 16, 5, 5, 1, "same", 1, 1],
    [16, 32, 24, 24, 24, 3, 3, 1, "same", 2, 1],
]


def grid():
    return [{"case": case} for case in _CASES]


def key_shape(binding):
    return json.dumps({"case": binding["case"]}, sort_keys=True)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten._convolution_mode".split("."):
            op = getattr(op, part)
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def build_inputs(binding, dtype, device):
    (
        batch,
        input_c,
        input_h,
        input_w,
        out_c,
        kernel_h,
        kernel_w,
        stride,
        padding,
        dilation,
        groups,
    ) = binding["case"]
    inp = torch.randn((batch, input_c, input_h, input_w), dtype=dtype, device=device)
    weight = torch.randn(
        (out_c, input_c // groups, kernel_h, kernel_w), dtype=dtype, device=device
    )
    # All keyword; stride and dilation are tuples here, as the benchmark writes
    # them, and padding stays the string mode.
    return (), {
        "input": inp,
        "weight": weight,
        "bias": None,
        "stride": (stride, stride),
        "padding": padding,
        "dilation": (dilation, dilation),
        "groups": groups,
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
    if not named or {"args", "kwargs"} & set(named):
        return {"inputs": describe_call(args, kwargs)}
    return {"inputs": named}
