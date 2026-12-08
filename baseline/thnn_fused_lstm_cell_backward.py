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


"""NVIDIA native baseline for `thnn_fused_lstm_cell_backward`.

Mirrors benchmark/test_thnn_fused_lstm_cell_backward.py:
    op_name  = "thnn_fused_lstm_cell_backward"
    torch_op = a no_grad wrapper around torch.ops.aten._thnn_fused_lstm_cell_backward
    dtypes   = consts.FLOAT_DTYPES, plus float64 where the device supports it
    cases    = (batch_size, hidden_size, has_bias)

Despite the name this is not an is_backward benchmark: the benchmark calls the
backward operator directly, under no_grad, with gradients and a saved workspace
it builds itself.  So the module measures that one operator, and the wrapper
here matches the benchmark's -- no_grad, (*args) -- because autograd recording
around a backward kernel would be measured too.

`cy` and `workspace` can only come from the forward cell, which is run in
build_inputs and so stays outside the timed call.  `has_bias` is passed as the
last argument, not as a tensor: the operator needs to know whether to produce a
bias gradient.

The grid holds the six core cases and the three --level comprehensive ones, so
a record exists at either level.
"""

import json

import torch

OP_NAME = "thnn_fused_lstm_cell_backward"
DTYPES = [torch.float16, torch.float32, torch.bfloat16, torch.float64]
IS_INPLACE = False
SCHEMA = "aten::_thnn_fused_lstm_cell_backward(Tensor? grad_hy, Tensor? grad_cy, Tensor cx, Tensor cy, Tensor workspace, bool has_bias) -> (Tensor, Tensor, Tensor, Tensor, Tensor)"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

# CORE_SHAPES + COMPREHENSIVE_SHAPES
_CASES = [
    [1, 32, False],
    [8, 64, True],
    [32, 128, False],
    [64, 256, True],
    [128, 512, False],
    [256, 1024, True],
    [512, 1024, False],
    [512, 2048, True],
    [1024, 2048, True],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._thnn_fused_lstm_cell_backward
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        return None

    def torch_thnn_fused_lstm_cell_backward(*args):
        # The benchmark's own wrapper: no_grad, so the timing excludes autograd
        # bookkeeping the gems side does not do either.
        with torch.no_grad():
            return op(*args)

    return torch_thnn_fused_lstm_cell_backward


def grid():
    return [{"case": case} for case in _CASES]


def key_shape(binding):
    return json.dumps({"case": binding["case"]}, sort_keys=True)


def build_inputs(binding, dtype, device):
    batch_size, hidden_size, has_bias = binding["case"]
    input_gates = torch.randn(batch_size, 4 * hidden_size, dtype=dtype, device=device)
    hidden_gates = torch.randn_like(input_gates)
    cx = torch.randn(batch_size, hidden_size, dtype=dtype, device=device)
    bias = (
        torch.randn(4 * hidden_size, dtype=dtype, device=device) if has_bias else None
    )
    # Input preparation: cy and the workspace are the forward cell's outputs.
    with torch.no_grad():
        hy, cy, workspace = torch.ops.aten._thnn_fused_lstm_cell(
            input_gates, hidden_gates, cx, bias, bias
        )
    return (
        torch.randn_like(hy),
        torch.randn_like(cy),
        cx,
        cy,
        workspace,
        has_bias,
    ), {}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The benchmark's own callable takes (*args), so its side has no parameter
    names to match by and records the args/kwargs envelope.  This has to be the
    envelope too.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
