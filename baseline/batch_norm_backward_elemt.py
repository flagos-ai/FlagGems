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

"""NV baseline for ``batch_norm_backward_elemt``.

Native: ``torch.batch_norm_backward_elemt``

Grid: 10 collection point(s) over 3 dtype(s), taken from the shapes and inputs
this operator's benchmark uses (N, C, *).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from _common_generator import install
import _common
import torch

OP_NAME = "batch_norm_backward_elemt"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
ATEN_NAME = "batch_norm_backward_elemt"

NATIVE_UNAVAILABLE_REASON = None

# One entry per collection point: the arguments of a single benchmark case.
# "T" is a tensor of the case dtype, "T:<dtype>" one pinned to another dtype,
# and "T!<kind>" one whose values are constrained (see _common.make_tensor).
# Taken from this operator's own FlagGems benchmark, so a collected record
# matches the case `--base-data` compares it against.
GRID = [
    {
        "args": [
            ["T", [4, 16, 64, 4]],
            ["T", [4, 16, 64, 4]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.int32!index", [1]],
        ],
        "kwargs": {},
        "key": [4, 16, 64, 4],
    },
    {
        "args": [
            ["T", [16, 16, 8, 48]],
            ["T", [16, 16, 8, 48]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.int32!index", [1]],
        ],
        "kwargs": {},
        "key": [16, 16, 8, 48],
    },
    {
        "args": [
            ["T", [16, 16, 8, 88]],
            ["T", [16, 16, 8, 88]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.int32!index", [1]],
        ],
        "kwargs": {},
        "key": [16, 16, 8, 88],
    },
    {
        "args": [
            ["T", [16, 16, 128]],
            ["T", [16, 16, 128]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.int32!index", [1]],
        ],
        "kwargs": {},
        "key": [16, 16, 128],
    },
    {
        "args": [
            ["T", [20, 6, 65536]],
            ["T", [20, 6, 65536]],
            ["T:torch.float32", [6]],
            ["T:torch.float32", [6]],
            ["T:torch.float32", [6]],
            ["T:torch.float32", [6]],
            ["T:torch.float32", [6]],
            ["T:torch.int32!index", [1]],
        ],
        "kwargs": {},
        "key": [20, 6, 65536],
    },
    {
        "args": [
            ["T", [16, 16, 64]],
            ["T", [16, 16, 64]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.int32!index", [1]],
        ],
        "kwargs": {},
        "key": [16, 16, 64],
    },
    {
        "args": [
            ["T", [16, 16, 1024]],
            ["T", [16, 16, 1024]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.int32!index", [1]],
        ],
        "kwargs": {},
        "key": [16, 16, 1024],
    },
    {
        "args": [
            ["T", [16, 16, 4098]],
            ["T", [16, 16, 4098]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.float32", [16]],
            ["T:torch.int32!index", [1]],
        ],
        "kwargs": {},
        "key": [16, 16, 4098],
    },
    {
        "args": [
            ["T", [1, 8, 4, 4]],
            ["T", [1, 8, 4, 4]],
            ["T:torch.float32", [8]],
            ["T:torch.float32", [8]],
            ["T:torch.float32", [8]],
            ["T:torch.float32", [8]],
            ["T:torch.float32", [8]],
            ["T:torch.int32!index", [1]],
        ],
        "kwargs": {},
        "key": [1, 8, 4, 4],
    },
    {
        "args": [
            ["T", [16, 8, 128, 128]],
            ["T", [16, 8, 128, 128]],
            ["T:torch.float32", [8]],
            ["T:torch.float32", [8]],
            ["T:torch.float32", [8]],
            ["T:torch.float32", [8]],
            ["T:torch.float32", [8]],
            ["T:torch.int32!index", [1]],
        ],
        "kwargs": {},
        "key": [16, 8, 128, 128],
    },
]


def native():
    """Resolve the NV native callable, or None when this build lacks it.

    The benchmark times ``torch.batch_norm_backward_elemt``, whose signature differs from the raw ATen
    overload (it wraps extra flags or a packed return). The grid holds that
    call's arguments, so the baseline has to time the same entry point.
    """
    global NATIVE_UNAVAILABLE_REASON
    op, reason = _common.resolve_path("torch.batch_norm_backward_elemt")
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
