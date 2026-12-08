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


"""NVIDIA native baseline for `convolution_backward_overrideable_out`.

Mirrors benchmark/test_convolution_backward_overrideable.py:
    op_name  = "convolution_backward_overrideable_out"
    torch_op = _torch_ref(grad_output, input, weight, stride, padding,
                          dilation, groups)
    dtypes   = consts.FLOAT_DTYPES
    cases    = (batch, in_c, in_h, in_w, out_c, kh, kw, stride, padding, groups)

The baseline is `aten::convolution_backward`, which is what the benchmark's own
_torch_ref calls -- `convolution_backward_overrideable` is a dispatch-only stub
with no native CUDA kernel.  _torch_ref supplies the arguments the stub's
signature does not carry: bias_sizes [out_c], transposed False, output_padding
[0, 0] and an all-True output_mask, so all three gradients are produced.

This is the `_out` benchmark, which differs from the plain one only on the
gems side: it preallocates the three output tensors and calls the _out
variant.  Its torch_op is the same _torch_ref, so the baseline is the same
call under a second operator name.

native() has to keep _torch_ref's seven parameter names, in order, since the
benchmark passes every one of them by keyword (base.py routes the yielded dict
into kwargs) and baseline.py matches by name.  The extra arguments belong in
the wrapper body, not in its signature.

The benchmark disables TF32 for cuDNN before running, which changes what the
fp32 kernels do; the wrapper turns it off around the call and restores it after,
so collecting this operator does not change the precision of every other one in
the same process.

grad_output has to match the forward output's shape, so the forward conv2d runs
in build_inputs, outside the timed call.
"""

import json

import torch

OP_NAME = "convolution_backward_overrideable_out"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
SCHEMA = "aten::convolution_backward(Tensor grad_output, Tensor input, Tensor weight, SymInt[]? bias_sizes, SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed, SymInt[] output_padding, SymInt groups, bool[3] output_mask) -> (Tensor, Tensor, Tensor)"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

# ConvBackwardOverrideableBenchmark.DEFAULT_SHAPES
_CASES = [
    [32, 64, 128, 128, 32, 3, 3, 1, 1, 1],
    [32, 64, 64, 64, 16, 5, 5, 2, 1, 1],
    [16, 32, 24, 24, 24, 3, 3, 2, 1, 1],
    [16, 32, 12, 12, 24, 3, 3, 1, 0, 1],
]

_TRANSPOSED = False
_OUTPUT_PADDING = [0, 0]
_OUTPUT_MASK = [True, True, True]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten.convolution_backward
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        return None

    def _torch_ref(grad_output, input, weight, stride, padding, dilation, groups):
        prev_cudnn = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            return op(
                grad_output,
                input,
                weight,
                [weight.shape[0]],
                stride,
                padding,
                dilation,
                _TRANSPOSED,
                _OUTPUT_PADDING,
                groups,
                _OUTPUT_MASK,
            )
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn

    return _torch_ref


def grid():
    return [{"case": case} for case in _CASES]


def key_shape(binding):
    return json.dumps({"case": binding["case"]}, sort_keys=True)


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
        groups,
    ) = binding["case"]
    inp = torch.randn((batch, input_c, input_h, input_w), dtype=dtype, device=device)
    weight = torch.randn(
        (out_c, input_c // groups, kernel_h, kernel_w), dtype=dtype, device=device
    )
    # Input preparation only: grad_output takes the forward output's shape.
    out = torch.nn.functional.conv2d(
        inp, weight, bias=None, stride=stride, padding=padding, groups=groups
    )
    grad_output = torch.randn_like(out)
    # All keyword, as the benchmark's dict is routed by base.py.
    return (), {
        "grad_output": grad_output,
        "input": inp,
        "weight": weight,
        "stride": [stride, stride],
        "padding": [padding, padding],
        "dilation": [1, 1],
        "groups": groups,
    }


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The benchmark's torch_op is a plain Python function, so baseline.py can
    match by real parameter names; this wrapper carries the same seven, in the
    same order, and the benchmark passes all of them by keyword.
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
