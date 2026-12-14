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

"""NVIDIA native baseline for `conv2d`.

Mirrors benchmark/test_conv_perf.py (`Conv2DBenchmark`):
    op_name  = "conv2d"
    torch_op = torch.nn.functional.conv2d
    dtypes   = consts.FLOAT_DTYPES
    shapes   = Conv2DBenchmark's own list, not core_shapes.yaml. Each entry
               packs the whole problem:
               (batch, in_c, in_h, in_w, out_c, kernel_h, kernel_w,
                stride, padding, groups)
    inputs   = _input_fn: one keyword dict, bias omitted.

The benchmark disables cuDNN TF32 so that float32 runs in true single
precision; this baseline does the same, otherwise the measured kernel is a
different one.
"""

import json

import torch

OP_NAME = "conv2d"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

_FIELDS = (
    "batch",
    "in_c",
    "in_h",
    "in_w",
    "out_c",
    "kernel_h",
    "kernel_w",
    "stride",
    "padding",
    "groups",
)

# Conv2DBenchmark's shape list
_SHAPES = [
    (32, 64, 128, 128, 32, 3, 3, 1, 1, 1),
    (104, 16, 32, 32, 32, 4, 4, 1, 0, 1),
    (64, 32, 18, 18, 32, 5, 5, 2, 1, 1),
    (64, 32, 210, 210, 64, 5, 5, 2, 1, 1),
    (16, 32, 24, 24, 24, 3, 3, 1, 1, 2),
]


def _resolve(path):
    """Walk a dotted attribute path from the torch root; None when absent."""
    obj = torch
    try:
        for part in path.split(".")[1:]:
            obj = getattr(obj, part)
    except (AttributeError, RuntimeError):
        return None
    return obj


def native():
    global NATIVE_UNAVAILABLE_REASON
    op = _resolve("torch.nn.functional.conv2d")
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "torch.nn.functional.conv2d is unavailable on this torch build"
        )
        return None
    # The benchmark runs conv2d without TF32, so match it here.
    torch.backends.cudnn.allow_tf32 = False
    return op


def grid():
    return [dict(zip(_FIELDS, shape)) for shape in _SHAPES]


def key_shape(binding):
    return json.dumps({name: binding[name] for name in _FIELDS}, sort_keys=True)


def build_inputs(binding, dtype, device):
    b = binding
    inp = torch.randn(
        (b["batch"], b["in_c"], b["in_h"], b["in_w"]), dtype=dtype, device=device
    )
    weight = torch.randn(
        (b["out_c"], b["in_c"] // b["groups"], b["kernel_h"], b["kernel_w"]),
        dtype=dtype,
        device=device,
    )
    return (), {
        "input": inp,
        "weight": weight,
        "bias": None,
        "groups": b["groups"],
        "stride": b["stride"],
        "padding": b["padding"],
    }


def config(binding, dtype):
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {
        "inputs": describe_call(args, kwargs),
        "dims": {name: binding[name] for name in _FIELDS},
    }
