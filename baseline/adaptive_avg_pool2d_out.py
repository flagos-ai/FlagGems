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

"""NV baseline for ``adaptive_avg_pool2d_out``.

Native: ``aten::_adaptive_avg_pool2d.out``

Grid: 5 collection point(s) over 3 dtype(s), taken from the shapes and inputs
this operator's benchmark uses (M, N).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from _common_generator import install
import _common
import torch

OP_NAME = "adaptive_avg_pool2d_out"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
ATEN_NAME = "_adaptive_avg_pool2d.out"

NATIVE_UNAVAILABLE_REASON = None

# One entry per collection point: the arguments of a single benchmark case.
# "T" is a tensor of the case dtype, "T:<dtype>" one pinned to another dtype,
# and "T!<kind>" one whose values are constrained (see _common.make_tensor).
# Taken from this operator's own FlagGems benchmark, so a collected record
# matches the case `--base-data` compares it against.
GRID = [
    {
        "args": [["T", [4, 3, 32, 32]], [7, 7]],
        "kwargs": {"out": ["T", [4, 3, 7, 7]]},
        "key": [4, 3, 32, 32],
    },
    {
        "args": [["T", [8, 64, 56, 56]], [7, 7]],
        "kwargs": {"out": ["T", [8, 64, 7, 7]]},
        "key": [8, 64, 56, 56],
    },
    {
        "args": [["T", [16, 128, 28, 28]], [7, 7]],
        "kwargs": {"out": ["T", [16, 128, 7, 7]]},
        "key": [16, 128, 28, 28],
    },
    {
        "args": [["T", [1, 64, 224, 224]], [7, 7]],
        "kwargs": {"out": ["T", [1, 64, 7, 7]]},
        "key": [1, 64, 224, 224],
    },
    {
        "args": [["T", [4, 128, 112, 112]], [7, 7]],
        "kwargs": {"out": ["T", [4, 128, 7, 7]]},
        "key": [4, 128, 112, 112],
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
