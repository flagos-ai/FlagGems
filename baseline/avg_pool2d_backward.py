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

"""NVIDIA native baseline for `avg_pool2d_backward`.

Mirrors benchmark/test_avg_pool2d.py:
    op_name  = "avg_pool2d_backward"
    torch_op = torch.ops.aten.avg_pool2d   (the FORWARD, with is_backward=True)
    dtypes   = float16, float32, bfloat16
    inputs   = (inp,), {kernel_size: 3, stride: 2, padding: 1, ...}

The benchmark records the forward call and times the backward, so this module
measures aten::avg_pool2d_backward -- a single standard operator, which is what
autograd dispatches to for this forward.

The forward is run inside build_inputs purely to obtain the pooled shape that
grad_output must have.  It therefore stays outside the timed call and outside
the NCU profile.  Getting that shape wrong is exactly how the generated module
this replaces failed: with only the input recorded, _recon fabricated
grad_output at the INPUT's shape and aten rejected it ("Expected a tensor of
dimension 4 and tensor.size[2] == 112 but got ... 224").

aten wants the window parameters as 2-element lists while the benchmark records
a scalar for each; they are expanded here, and config() keeps the scalars the
benchmark passed so the lookup still matches.
"""

import torch

OP_NAME = "avg_pool2d_backward"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False

# The window the benchmark pins for every shape.
_KERNEL_SIZE = 3
_STRIDE = 2
_PADDING = 1
_CEIL_MODE = False
_COUNT_INCLUDE_PAD = True
_DIVISOR_OVERRIDE = None

_RANK = 2

# Shapes harvested from the run logs for this benchmark.
_SHAPES = [
    [4, 3, 224, 224],
    [16, 64, 56, 56],
    [32, 128, 28, 28],
    [64, 256, 14, 14],
    [128, 512, 7, 7],
]


def native():
    op = getattr(torch.ops.aten, "avg_pool2d_backward", None)
    return op if op is not None and callable(op) else None


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def _window():
    """aten takes one entry per spatial dimension; the record holds a scalar."""
    return (
        [_KERNEL_SIZE] * _RANK,
        [_STRIDE] * _RANK,
        [_PADDING] * _RANK,
    )


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    kernel_size, stride, padding = _window()
    inp = torch.randn(shape, dtype=dtype, device=device)
    # Input preparation only: grad_output has to match the pooled output shape.
    out = torch.ops.aten.avg_pool2d(
        inp,
        kernel_size,
        stride,
        padding,
        _CEIL_MODE,
        _COUNT_INCLUDE_PAD,
        _DIVISOR_OVERRIDE,
    )
    grad_output = torch.randn_like(out)
    return (
        grad_output,
        inp,
        kernel_size,
        stride,
        padding,
        _CEIL_MODE,
        _COUNT_INCLUDE_PAD,
        _DIVISOR_OVERRIDE,
    ), {}


def config(binding, dtype):
    # The call the benchmark records: the forward input with requires_grad set
    # by base.py, and the window parameters as the scalars it passed.
    return {
        "inputs": {
            "args": [
                {
                    "shape": list(binding["shape"]),
                    "dtype": str(dtype),
                    "requires_grad": True,
                }
            ],
            "kwargs": {
                "kernel_size": _KERNEL_SIZE,
                "stride": _STRIDE,
                "padding": _PADDING,
                "ceil_mode": _CEIL_MODE,
                "count_include_pad": _COUNT_INCLUDE_PAD,
                "divisor_override": _DIVISOR_OVERRIDE,
            },
        },
    }
