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

"""NVIDIA native baseline for `atanh_backward_`.

Mirrors benchmark/test_atanh_backward_.py:
    op_name  = "atanh_backward_"
    bench    = BackwardBenchmark("atanh_", op_name="atanh_backward_")
    torch_op = lambda x: torch.atanh(x.clone())
    dtypes   = float16, float32, bfloat16
    inputs   = x = torch.rand(shape) * 1.4 - 0.7, requires_grad

What is timed is the BACKWARD.  With is_backward=True the harness runs the
forward once outside the timed region and times only

    torch.autograd.grad((out,), xs, grad_outputs=(dout,), retain_graph=True)

(base.py `_benchmark_callable`).  The generated module this replaces resolved
torch.ops.aten.atanh_ and therefore timed the forward: its published records
came out within 0.978-1.002 of the plain `atanh` entry at every shape and
dtype.

The reference is the out-of-place oracle, not the in-place kernel: native
in-place autograd is unimplemented, so forward_call("atanh_", False) returns
`torch.atanh(x.clone())` (_atanh_autograd.py).  The clone is part of the graph,
so the timed backward includes its copy -- replicated here rather than skipped,
because the benchmark measures it.

config() cannot be derived from build_inputs for a backward operator: the
benchmark's recorded call is the single forward input, while the timed call
takes (out, xs, dout).  The lookup key is therefore written out explicitly.
"""

import torch

OP_NAME = "atanh_backward_"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
# autograd.grad never mutates its inputs, and base.py documents is_backward and
# is_inplace as mutually exclusive -- the trailing underscore names the
# benchmarked forward, not this call.
IS_INPLACE = False

# Shapes harvested from the run logs for this benchmark.
_SHAPES = [
    [257],
    [64, 64],
    [1024, 1024],
    [4096, 4096],
]


def _forward(x):
    """The benchmark's torch_op: forward_call("atanh_", False)."""
    return torch.atanh(x.clone())


def _atanh_backward_(out, xs, dout):
    return torch.autograd.grad((out,), xs, grad_outputs=(dout,), retain_graph=True)


def native():
    if not callable(getattr(torch, "atanh", None)):
        return None
    return _atanh_backward_


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    # The benchmark's own input expression; 1.4x - 0.7 keeps x inside atanh's
    # domain, where the derivative 1/(1-x^2) stays finite.
    x = torch.rand(shape, dtype=dtype, device=device) * 1.4 - 0.7
    x.requires_grad_(True)
    out = _forward(x)
    dout = torch.randn_like(out)
    return (out, [x], dout), {}


def config(binding, dtype):
    # The call the benchmark records: the forward input, with requires_grad set
    # by base.py.  stride is omitted deliberately -- _matches compares only the
    # fields present here, so leaving it out can loosen a match but never break
    # one, and each (shape, dtype) is a single case.
    return {
        "inputs": {
            "args": [
                {
                    "shape": list(binding["shape"]),
                    "dtype": str(dtype),
                    "requires_grad": True,
                }
            ],
            "kwargs": {},
        },
    }
