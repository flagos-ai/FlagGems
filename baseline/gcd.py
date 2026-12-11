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

"""NV baseline for ``gcd``.

Native: ``torch.gcd``

Shapes and dtypes come from this operator's own FlagGems benchmark
(base.BinaryPointwiseBenchmark): the shape list is its core_shapes.yaml entry
(yaml:gcd) followed by the class's `set_more_shapes()` additions, deduped in
that order the way `base.set_shapes` merges them. A collected record therefore
describes the same workload as the benchmark case `--base-data` compares it
against.

Grid: 14 collection point(s) over 2 dtype(s).
"""

import _common
import torch

OP_NAME = "gcd"
DTYPES = [torch.int16, torch.int32]
IS_INPLACE = False

NATIVE_UNAVAILABLE_REASON = None

# One entry per collection point: the arguments of a single benchmark case.
# "T" is a tensor of the case dtype and "T!<kind>" one whose values are
# constrained (see _common.make_tensor); `describe` records shape, dtype and
# stride but never values, so a constraint does not change what a record
# matches.
GRID = [
    {
        "args": [["T", [65536]], ["T", [65536]]],
        "kwargs": {},
        "key": [65536],
    },
    {
        "args": [["T", [1024, 1024]], ["T", [1024, 1024]]],
        "kwargs": {},
        "key": [1024, 1024],
    },
    {
        "args": [["T", [256, 4096]], ["T", [256, 4096]]],
        "kwargs": {},
        "key": [256, 4096],
    },
    {
        "args": [["T", [64, 256, 256]], ["T", [64, 256, 256]]],
        "kwargs": {},
        "key": [64, 256, 256],
    },
    {
        "args": [["T", [1024, 1]], ["T", [1024, 1]]],
        "kwargs": {},
        "key": [1024, 1],
    },
    {
        "args": [["T", [1024, 16]], ["T", [1024, 16]]],
        "kwargs": {},
        "key": [1024, 16],
    },
    {
        "args": [["T", [1024, 256]], ["T", [1024, 256]]],
        "kwargs": {},
        "key": [1024, 256],
    },
    {
        "args": [["T", [1024, 4096]], ["T", [1024, 4096]]],
        "kwargs": {},
        "key": [1024, 4096],
    },
    {
        "args": [["T", [1024, 65536]], ["T", [1024, 65536]]],
        "kwargs": {},
        "key": [1024, 65536],
    },
    {
        "args": [["T", [64, 64, 1]], ["T", [64, 64, 1]]],
        "kwargs": {},
        "key": [64, 64, 1],
    },
    {
        "args": [["T", [64, 64, 16]], ["T", [64, 64, 16]]],
        "kwargs": {},
        "key": [64, 64, 16],
    },
    {
        "args": [["T", [64, 64, 256]], ["T", [64, 64, 256]]],
        "kwargs": {},
        "key": [64, 64, 256],
    },
    {
        "args": [["T", [64, 64, 4096]], ["T", [64, 64, 4096]]],
        "kwargs": {},
        "key": [64, 64, 4096],
    },
    {
        "args": [["T", [64, 64, 65536]], ["T", [64, 64, 65536]]],
        "kwargs": {},
        "key": [64, 64, 65536],
    },
]


def native():
    """Resolve the NV native callable, or None when this build lacks it."""
    global NATIVE_UNAVAILABLE_REASON
    op, reason = _common.resolve_path("torch.gcd")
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
