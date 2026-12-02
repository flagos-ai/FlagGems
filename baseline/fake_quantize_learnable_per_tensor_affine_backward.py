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

"""NV baseline for ``fake_quantize_learnable_per_tensor_affine_backward``.

Native: ``aten::_fake_quantize_learnable_per_tensor_affine_backward``

Grid: 14 collection point(s) over 1 dtype(s), taken from the shapes and inputs
this operator's benchmark uses (M, N).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from _common_generator import install
import _common
import torch

OP_NAME = "fake_quantize_learnable_per_tensor_affine_backward"
DTYPES = [torch.float32]
IS_INPLACE = False
ATEN_NAME = "_fake_quantize_learnable_per_tensor_affine_backward"

NATIVE_UNAVAILABLE_REASON = None

# One entry per collection point: the arguments of a single benchmark case.
# "T" is a tensor of the case dtype, "T:<dtype>" one pinned to another dtype,
# and "T!<kind>" one whose values are constrained (see _common.make_tensor).
# Taken from this operator's own FlagGems benchmark, so a collected record
# matches the case `--base-data` compares it against.
GRID = [
    {
        "args": [
            ["T", [1073741824]],
            ["T", [1073741824]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [1073741824],
    },
    {
        "args": [["T", [64, 64]], ["T", [64, 64]], ["T", [1]], ["T", [1]], 0, 255, 1.0],
        "kwargs": {},
        "key": [64, 64],
    },
    {
        "args": [
            ["T", [4096, 4096]],
            ["T", [4096, 4096]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [4096, 4096],
    },
    {
        "args": [
            ["T", [64, 512, 512]],
            ["T", [64, 512, 512]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [64, 512, 512],
    },
    {
        "args": [
            ["T", [1024, 1024, 1024]],
            ["T", [1024, 1024, 1024]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [1024, 1024, 1024],
    },
    {
        "args": [
            ["T", [1024, 1]],
            ["T", [1024, 1]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [1024, 1],
    },
    {
        "args": [
            ["T", [1024, 16]],
            ["T", [1024, 16]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [1024, 16],
    },
    {
        "args": [
            ["T", [1024, 256]],
            ["T", [1024, 256]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [1024, 256],
    },
    {
        "args": [
            ["T", [1024, 4096]],
            ["T", [1024, 4096]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [1024, 4096],
    },
    {
        "args": [
            ["T", [1024, 65536]],
            ["T", [1024, 65536]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [1024, 65536],
    },
    {
        "args": [
            ["T", [64, 64, 1]],
            ["T", [64, 64, 1]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [64, 64, 1],
    },
    {
        "args": [
            ["T", [64, 64, 16]],
            ["T", [64, 64, 16]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [64, 64, 16],
    },
    {
        "args": [
            ["T", [64, 64, 256]],
            ["T", [64, 64, 256]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [64, 64, 256],
    },
    {
        "args": [
            ["T", [64, 64, 4096]],
            ["T", [64, 64, 4096]],
            ["T", [1]],
            ["T", [1]],
            0,
            255,
            1.0,
        ],
        "kwargs": {},
        "key": [64, 64, 4096],
    },
]


def native():
    """Resolve the NV native callable, or None when this build lacks it."""
    global NATIVE_UNAVAILABLE_REASON
    op, reason = _common.resolve(ATEN_NAME)
    NATIVE_UNAVAILABLE_REASON = reason
    return op


def grid():
    return list(GRID)


def build_inputs(binding, dtype, device):
    args = tuple(_common.build_value(v, dtype, device) for v in binding["args"])
    kwargs = {
        key: _common.build_value(value, dtype, device)
        for key, value in binding["kwargs"].items()
    }
    return args, kwargs


def key_shape(binding):
    return binding["key"]


def config(binding, dtype):
    args, kwargs = build_inputs(binding, dtype, "meta")
    return _common.config_from_call(args, kwargs)
