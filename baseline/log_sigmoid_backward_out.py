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


"""NVIDIA native baseline for `log_sigmoid_backward_out`.

Mirrors benchmark/test_log_sigmoid_backward.py
(LogSigmoidBackwardOutBenchmark):
    op_name  = "log_sigmoid_backward_out"
    torch_op = torch_log_sigmoid_backward_out
    dtypes   = consts.FLOAT_DTYPES
    inputs   = the base class's (grad_output, inp, buffer), plus a
               {"grad_input": empty_like(inp)} kwarg dict

The generated shell refused on "Unproven case-planner call:
super().get_input_iter": this class's get_input_iter walks its parent's and
appends the out tensor, which the AST scan will not follow.

The shapes are the parent class's, after
LogSigmoidBackwardBenchmark.set_shapes rewrites them: the billion-element
pointwise defaults are replaced because four live tensors of that size are
unstable on a shared device ((1024**3,) -> (32*1024*1024,) and
(1024, 1024, 1024) -> (128, 512, 512)), and anything under 1M elements is
dropped.  The four that survive are the ones log_sigmoid_backward published
from this host, so they are taken from there rather than re-derived from
core_shapes.yaml.

The benchmark's torch_op branches on a vendor probe, but only to work around
Ascend builds that lack the ATen kernel.  _has_native_ascend_kernel returns
True for every other vendor, so on NVIDIA it is a single call to
aten::log_sigmoid_backward.grad_input and nothing is composed.

buffer is exp(-abs(inp)), the saved tensor the forward hands to the backward;
it is built in build_inputs, outside the timed call.  native() keeps the
wrapper's parameter names and its keyword-only grad_input, so baseline.py
matches this call by name.
"""

import torch

OP_NAME = "log_sigmoid_backward_out"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
SCHEMA = "aten::log_sigmoid_backward.grad_input(Tensor grad_output, Tensor self, Tensor buffer, *, Tensor(a!) grad_input) -> Tensor(a!)"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

# LogSigmoidBackwardBenchmark.set_shapes, as published for
# log_sigmoid_backward.
_SHAPES = [
    (33554432,),
    (4096, 4096),
    (64, 512, 512),
    (128, 512, 512),
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten.log_sigmoid_backward.grad_input
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        return None

    def torch_log_sigmoid_backward_out(grad_output, inp, buffer, *, grad_input):
        return op(grad_output, inp, buffer, grad_input=grad_input)

    return torch_log_sigmoid_backward_out


def grid():
    return [{"shape": list(shape)} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    # base.generate_tensor_input for a float dtype.
    inp = torch.randn(shape, dtype=dtype, device=device)
    grad_output = torch.randn(shape, dtype=dtype, device=device)
    buffer = torch.exp(-torch.abs(inp))
    grad_input = torch.empty_like(inp)
    return (grad_output, inp, buffer), {"grad_input": grad_input}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The benchmark's torch_op is a plain Python function, so baseline.py can
    match by real parameter names; this wrapper carries the same ones.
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
