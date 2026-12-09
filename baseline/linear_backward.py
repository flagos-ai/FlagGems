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


"""NVIDIA native baseline for `linear_backward`.

Mirrors benchmark/test_linear_backward.py (LinearBackwardBenchmark):
    op_name  = "linear_backward"
    torch_op = _AtenLinearBackwardAdapter()
    dtypes   = float32, float16
    shapes   = LINEAR_BACKWARD_SHAPES, (batch, in_features), with
               out_features = 2 * in_features
    inputs   = (input, grad_output, weight, (True, True, True))

There is no aten::linear_backward CUDA kernel: the registration is Meta-only,
and PyTorch's own linear autograd composes the backward from basic operators.
The benchmark says exactly that in the adapter's docstring and then composes it
itself:

    grad_input  = torch.mm(grad_output, weight)
    grad_weight = torch.mm(grad_output.transpose(-2, -1), input)
    grad_bias   = grad_output.sum(dim=0)

Three operators, so this is the composed reference the no-stitching rule
excludes -- unlike a view, each of the three launches its own kernel, and a
single published number could not be attributed to any one of them.  native()
returns None.

The shapes and inputs are kept so that only native() has to change if torch
ever registers a CUDA kernel for the fused operator.
"""

import torch

OP_NAME = "linear_backward"
DTYPES = [torch.float32, torch.float16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "aten::linear_backward is registered for Meta only and has no CUDA "
    "kernel; the benchmark's reference composes two matmuls and a sum, and a "
    "stitched baseline is not permitted."
)

# LINEAR_BACKWARD_SHAPES, (batch, in_features); out_features = 2 * in_features.
_SHAPES = [(64, 512), (128, 1024), (256, 2048), (512, 4096)]
_OUTPUT_MASK = (True, True, True)


def native():
    # No single aten operator for this reference; see
    # NATIVE_UNAVAILABLE_REASON.
    return None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    batch, in_features = binding["shape"]
    out_features = in_features * 2
    inp = torch.randn(batch, in_features, dtype=dtype, device=device)
    weight = torch.randn(out_features, in_features, dtype=dtype, device=device)
    grad_output = torch.randn(batch, out_features, dtype=dtype, device=device)
    return (inp, grad_output, weight, list(_OUTPUT_MASK)), {}


def config(binding, dtype):
    batch, in_features = binding["shape"]
    out_features = in_features * 2
    dt = str(dtype)
    return {
        "inputs": {
            "args": [
                {"shape": [batch, in_features], "dtype": dt},
                {"shape": [batch, out_features], "dtype": dt},
                {"shape": [out_features, in_features], "dtype": dt},
                [True, True, True],
            ],
            "kwargs": {},
        },
        "dims": {
            "batch": batch,
            "in_features": in_features,
            "out_features": out_features,
        },
    }
