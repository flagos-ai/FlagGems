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


"""NVIDIA native baseline for `convolution_overrideable`.

Mirrors benchmark/test_convolution_overrideable.py:
    torch_op = torch.ops.aten.convolution
    cases    = (batch, in_c, in_h, in_w, out_c, kernel_h, kernel_w, stride,
                padding, dilation, groups)
    dtypes   = consts.FLOAT_DTYPES

The baseline is `aten::convolution`, not `aten::convolution_overrideable`, and
that is the benchmark's own documented choice: convolution_overrideable is a
dispatch-only stub with no native CUDA kernel, so the torch side runs the
fully-general convolution while the gems side runs the Triton implementation.
It is still one standard operator.

The generated shell failed with "NameError: name 'DEFAULT_SHAPES' is not
defined": the KernelGen snapshot captured the class body, which reads
`DEFAULT_SHAPES = DEFAULT_SHAPES` from module scope, without the module-level
list it refers to.  The list is inlined here.

The benchmark yields a single dict, and base.py routes a dict into kwargs, so
every argument is passed by keyword and none positionally.  build_inputs
reproduces that exactly -- the envelope the matcher compares has an empty args
list -- because a positional call would describe differently and match nothing.

The weight shape follows from the case: (out_c, in_c // groups, kernel_h,
kernel_w).  `bias` is None throughout.
"""

import json

import torch

OP_NAME = "convolution_overrideable"
ATEN_OVERLOAD = "convolution"
SCHEMA = "aten::convolution(Tensor input, Tensor weight, Tensor? bias, SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed, SymInt[] output_padding, SymInt groups) -> Tensor"  # noqa: E501
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

# benchmark/test_convolution_overrideable.py: DEFAULT_SHAPES
_CASES = [
    [16, 32, 24, 24, 24, 3, 3, 1, 1, 1, 1],
    [32, 64, 64, 64, 32, 3, 3, 1, 1, 1, 1],
    [32, 64, 128, 128, 32, 3, 3, 1, 1, 1, 1],
    [16, 32, 24, 24, 24, 3, 3, 2, 1, 1, 1],
    [32, 64, 64, 64, 32, 5, 5, 1, 2, 1, 1],
]


def grid():
    return [{"case": case} for case in _CASES]


def key_shape(binding):
    return json.dumps({"case": binding["case"]}, sort_keys=True)


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = torch
    try:
        for part in "ops.aten.convolution".split("."):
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
    # All keyword, as the benchmark's dict is routed by base.py.
    return (), {
        "input": inp,
        "weight": weight,
        "bias": None,
        "stride": [stride, stride],
        "padding": [padding, padding],
        "dilation": [dilation, dilation],
        "transposed": False,
        "output_padding": [0, 0],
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
