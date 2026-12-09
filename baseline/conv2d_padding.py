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


"""NVIDIA native baseline for `conv2d_padding`.

Mirrors benchmark/test_conv2d.py (Conv2DPaddingBenchmark, a GenericBenchmark
subclass):
    op_name  = "conv2d_padding"
    torch_op = torch.nn.functional.conv2d
    dtypes   = consts.FLOAT_DTYPES
    inputs   = _input_fn, shared with the plain conv2d benchmark

The generated shell refused on "Legacy generator ignores selected self.shapes;
dedicated planner required": the class overrides get_input_iter to walk its own
DEFAULT_SHAPES and returns [] from set_more_shapes, so self.shapes and
core_shapes.yaml are both ignored.  The seven entries below are that list.

Each entry is (batch, in_c, in_h, in_w, out_c, kernel_h, kernel_w, stride,
padding, groups).  padding is the point of this benchmark: it carries the
"valid" and "same" string modes rather than an integer, and "same" with
stride 1 is the case that makes torch pad asymmetrically.

All three float dtypes are kept, following conv3d_padding, which published
float16, float32 and bfloat16 from this host.  _input_fn passes everything as a
single keyword dict with bias=None, which is what the recorded call carries.

The benchmark sets torch.backends.cudnn.allow_tf32 = False before running, so
native() pins the same flag; with TF32 left on, the float32 rows would measure
a different set of cuDNN kernels.
"""

import torch

OP_NAME = "conv2d_padding"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "torch.nn.functional.conv2d is unavailable on this torch build"
)

# Conv2DPaddingBenchmark.DEFAULT_SHAPES
# (batch, in_c, in_h, in_w, out_c, kernel_h, kernel_w, stride, padding, groups)
_SHAPES = [
    (16, 32, 12, 12, 24, 3, 3, 1, "valid", 1),
    (32, 64, 128, 128, 32, 3, 3, 1, "valid", 1),
    (32, 64, 210, 210, 16, 5, 5, 1, "valid", 1),
    (16, 32, 24, 24, 24, 3, 3, 1, "same", 1),
    (32, 64, 128, 128, 32, 3, 3, 1, "same", 1),
    (32, 64, 210, 210, 16, 5, 5, 1, "same", 1),
    (16, 32, 24, 24, 24, 3, 3, 1, "same", 2),
]

_FIELDS = (
    "batch",
    "input_c",
    "input_h",
    "input_w",
    "out_c",
    "kernel_h",
    "kernel_w",
    "stride",
    "padding",
    "groups",
)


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
    op = _resolve("torch.nn.functional.conv2d")
    if not callable(op):
        return None
    # The benchmark pins this before running; cuDNN TF32 would otherwise change
    # which kernels the float32 rows measure.
    torch.backends.cudnn.allow_tf32 = False
    return op


def grid():
    return [dict(zip(_FIELDS, shape)) for shape in _SHAPES]


def _shapes(binding):
    input_shape = [
        binding["batch"],
        binding["input_c"],
        binding["input_h"],
        binding["input_w"],
    ]
    weight_shape = [
        binding["out_c"],
        binding["input_c"] // binding["groups"],
        binding["kernel_h"],
        binding["kernel_w"],
    ]
    return input_shape, weight_shape


def build_inputs(binding, dtype, device):
    input_shape, weight_shape = _shapes(binding)
    inp = torch.randn(size=tuple(input_shape), device=device, dtype=dtype)
    weight = torch.randn(size=tuple(weight_shape), device=device, dtype=dtype)
    return (), {
        "input": inp,
        "weight": weight,
        "bias": None,
        "groups": binding["groups"],
        "stride": binding["stride"],
        "padding": binding["padding"],
    }


def key_shape(binding):
    return (
        f"b{binding['batch']}_ic{binding['input_c']}"
        f"_h{binding['input_h']}_w{binding['input_w']}"
        f"_oc{binding['out_c']}_kh{binding['kernel_h']}_kw{binding['kernel_w']}"
        f"_s{binding['stride']}_p{binding['padding']}_g{binding['groups']}"
    )


def config(binding, dtype):
    dt = str(dtype)
    input_shape, weight_shape = _shapes(binding)
    return {
        "inputs": {
            "args": [],
            "kwargs": {
                "input": {"shape": input_shape, "dtype": dt},
                "weight": {"shape": weight_shape, "dtype": dt},
                "bias": None,
                "groups": {"scalar": binding["groups"]},
                "stride": {"scalar": binding["stride"]},
                "padding": {"scalar": binding["padding"]},
            },
        },
        "outputs": {"out": {"dtype": dt}},
        "dims": {
            "N": binding["batch"],
            "C_in": binding["input_c"],
            "H_in": binding["input_h"],
            "W_in": binding["input_w"],
            "C_out": binding["out_c"],
            "kernel_h": binding["kernel_h"],
            "kernel_w": binding["kernel_w"],
            "stride": binding["stride"],
            "padding": binding["padding"],
            "groups": binding["groups"],
        },
    }
