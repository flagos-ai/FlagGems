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

"""NV baseline for ``take_along_dim_out``.

Native: ``torch.take_along_dim``

Grid: 12 collection point(s) over 3 dtype(s), taken from the shapes and inputs
this operator's benchmark uses (M, N).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from _common_generator import install
import _common
import torch

OP_NAME = "take_along_dim_out"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
ATEN_NAME = "take_along_dim.out"

NATIVE_UNAVAILABLE_REASON = None

# One entry per collection point: the arguments of a single benchmark case.
# "T" is a tensor of the case dtype, "T:<dtype>" one pinned to another dtype,
# and "T!<kind>" one whose values are constrained (see _common.make_tensor).
# Taken from this operator's own FlagGems benchmark, so a collected record
# matches the case `--base-data` compares it against.
GRID = [
    {
        "args": [["T", [1073741824]], ["T:torch.int64!index", [1073741824]], 0],
        "kwargs": {"out": ["T", [1073741824]]},
        "key": [1073741824],
    },
    {
        "args": [["T", [64, 64]], ["T:torch.int64!index", [64, 64]], 1],
        "kwargs": {"out": ["T", [64, 64]]},
        "key": [64, 64],
    },
    {
        "args": [["T", [4096, 4096]], ["T:torch.int64!index", [4096, 4096]], 1],
        "kwargs": {"out": ["T", [4096, 4096]]},
        "key": [4096, 4096],
    },
    {
        "args": [["T", [64, 512, 512]], ["T:torch.int64!index", [64, 512, 512]], 2],
        "kwargs": {"out": ["T", [64, 512, 512]]},
        "key": [64, 512, 512],
    },
    {
        "args": [
            ["T", [1024, 1024, 1024]],
            ["T:torch.int64!index", [1024, 1024, 1024]],
            2,
        ],
        "kwargs": {"out": ["T", [1024, 1024, 1024]]},
        "key": [1024, 1024, 1024],
    },
    {
        "args": [["T", [268435456]], ["T:torch.int64!index", [268435456]], 0],
        "kwargs": {"out": ["T", [268435456]]},
        "key": [268435456],
    },
    {
        "args": [["T", [10000, 1]], ["T:torch.int64!index", [10000, 1]], 1],
        "kwargs": {"out": ["T", [10000, 1]]},
        "key": [10000, 1],
    },
    {
        "args": [["T", [10000, 256]], ["T:torch.int64!index", [10000, 256]], 1],
        "kwargs": {"out": ["T", [10000, 256]]},
        "key": [10000, 256],
    },
    {
        "args": [["T", [10000, 65536]], ["T:torch.int64!index", [10000, 65536]], 1],
        "kwargs": {"out": ["T", [10000, 65536]]},
        "key": [10000, 65536],
    },
    {
        "args": [["T", [100, 1, 100]], ["T:torch.int64!index", [100, 1, 100]], 2],
        "kwargs": {"out": ["T", [100, 1, 100]]},
        "key": [100, 1, 100],
    },
    {
        "args": [["T", [100, 256, 100]], ["T:torch.int64!index", [100, 256, 100]], 2],
        "kwargs": {"out": ["T", [100, 256, 100]]},
        "key": [100, 256, 100],
    },
    {
        "args": [
            ["T", [100, 65536, 100]],
            ["T:torch.int64!index", [100, 65536, 100]],
            2,
        ],
        "kwargs": {"out": ["T", [100, 65536, 100]]},
        "key": [100, 65536, 100],
    },
]


def native():
    """Resolve the NV native callable, or None when this build lacks it.

    The benchmark times ``torch.take_along_dim``, whose signature differs from the raw ATen
    overload (it wraps extra flags or a packed return). The grid holds that
    call's arguments, so the baseline has to time the same entry point.
    """
    global NATIVE_UNAVAILABLE_REASON
    op, reason = _common.resolve_path("torch.take_along_dim")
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
