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

"""NV baseline for ``rsqrt``.

Native: ``torch.rsqrt``

Shapes and dtypes come from this operator's own FlagGems benchmark
(base.UnaryPointwiseBenchmark): the shape list is its core_shapes.yaml entry
(the UnaryPointwiseBenchmark entry) followed by the class's `set_more_shapes()` additions, deduped in
that order the way `base.set_shapes` merges them. A collected record therefore
describes the same workload as the benchmark case `--base-data` compares it
against.

Grid: 14 collection point(s) over 3 dtype(s).
"""

import _common
import torch

OP_NAME = "rsqrt"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False

NATIVE_UNAVAILABLE_REASON = None

# One entry per collection point: the arguments of a single benchmark case.
# "T" is a tensor of the case dtype and "T!<kind>" one whose values are
# constrained (see _common.make_tensor); `describe` records shape, dtype and
# stride but never values, so a constraint does not change what a record
# matches.
GRID = [
    {
        "args": [["T!positive", [1073741824]]],
        "kwargs": {},
        "key": [1073741824],
    },
    {
        "args": [["T!positive", [64, 64]]],
        "kwargs": {},
        "key": [64, 64],
    },
    {
        "args": [["T!positive", [4096, 4096]]],
        "kwargs": {},
        "key": [4096, 4096],
    },
    {
        "args": [["T!positive", [64, 512, 512]]],
        "kwargs": {},
        "key": [64, 512, 512],
    },
    {
        "args": [["T!positive", [1024, 1024, 1024]]],
        "kwargs": {},
        "key": [1024, 1024, 1024],
    },
    {
        "args": [["T!positive", [1024, 1]]],
        "kwargs": {},
        "key": [1024, 1],
    },
    {
        "args": [["T!positive", [1024, 16]]],
        "kwargs": {},
        "key": [1024, 16],
    },
    {
        "args": [["T!positive", [1024, 256]]],
        "kwargs": {},
        "key": [1024, 256],
    },
    {
        "args": [["T!positive", [1024, 4096]]],
        "kwargs": {},
        "key": [1024, 4096],
    },
    {
        "args": [["T!positive", [1024, 65536]]],
        "kwargs": {},
        "key": [1024, 65536],
    },
    {
        "args": [["T!positive", [64, 64, 1]]],
        "kwargs": {},
        "key": [64, 64, 1],
    },
    {
        "args": [["T!positive", [64, 64, 16]]],
        "kwargs": {},
        "key": [64, 64, 16],
    },
    {
        "args": [["T!positive", [64, 64, 256]]],
        "kwargs": {},
        "key": [64, 64, 256],
    },
    {
        "args": [["T!positive", [64, 64, 4096]]],
        "kwargs": {},
        "key": [64, 64, 4096],
    },
]


def native():
    """Resolve the NV native callable, or None when this build lacks it."""
    global NATIVE_UNAVAILABLE_REASON
    op, reason = _common.resolve_path("torch.rsqrt")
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
