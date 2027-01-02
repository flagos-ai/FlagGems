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

"""Shared spec-grid helpers for operator test expansion.

The operator-test spec requires five case classes: value ranges, 0-5 dim
shapes, dtype sweeps, broadcast pairs, and scalar params.  The constants and
input generators here encode that spec once so per-operator test files only
keep what is genuinely operator-specific (dtype matrices, call signature,
assertion style).

Range bounds use ``None`` as a placeholder for the dtype's own extreme; the
generators resolve it through ``torch.finfo``/``torch.iinfo``.
"""

import torch

import flag_gems

# Type-2 shapes: 0 through 5 dims, from the operator-test spec.
SPEC_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (256,),  # regular 1-dim
    (1024, 1024),  # regular 2-dim
    (20, 320, 15),  # regular 3-dim
    (16, 128, 64, 60),  # 4-dim
    (16, 7, 57, 32, 29),  # 5-dim
]

# Type-1 value ranges: [-1,1], [0,1], [-1,0], [0,dtype_max], [dtype_min,0].
# None resolves to the dtype's own min/max inside the input generators.
SPEC_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]

# Type-4 broadcast pairs: the right operand expands against the full-size
# left operand.  One 1-dim and one multi-dim broadcast per spec shape.
SPEC_BROADCAST_SHAPE_PAIRS = [
    ((1024, 1024), (1024, 1)),
    ((1024, 1024), (1, 1024)),
    ((1024, 1024), (1024,)),
    ((20, 320, 15), (20, 320, 1)),
    ((20, 320, 15), (1, 320, 15)),
    ((20, 320, 15), (15,)),
    ((16, 128, 64, 60), (1, 128, 1, 60)),
    ((16, 128, 64, 60), (60,)),
    ((16, 7, 57, 32, 29), (1, 1, 57, 1, 29)),
    ((16, 7, 57, 32, 29), (29,)),
]

# Type-5 params: bool, int (positive/negative/zero incl. dtype boundaries),
# float (positive/negative/zero incl. -0.0, nan, inf).
SPEC_SCALAR_PARAMS = [
    ("bool_true", True),
    ("bool_false", False),
    ("int_pos", 3),
    ("int_neg", -3),
    ("int_zero", 0),
    ("int32_max", torch.iinfo(torch.int32).max),
    ("int32_min", torch.iinfo(torch.int32).min),
    ("float_pos", 0.5),
    ("float_neg", -0.5),
    ("float_zero", 0.0),
    ("float_neg_zero", -0.0),
    ("float_nan", float("nan")),
    ("float_inf", float("inf")),
    ("float_neginf", float("-inf")),
]


def _resolve_range(low, high, info):
    """Fill None range ends from a finfo/iinfo result."""
    if high is None:
        high = info.max
    if low is None:
        low = info.min
    return low, high


def spec_float_input(dtype, shape, low, high, pin_zero=False):
    """Sample a float tensor in [low, high] with both ends pinned.

    None bounds resolve to the dtype's own extremes.  All sampling happens in
    float32 and casts to `dtype`, so fp8 (which has no uniform_) works too;
    the pinned bounds travel through the same cast.  With ``pin_zero`` one
    element is forced to 0.0 (e.g. sinc(0) == 1).
    """
    finfo = torch.finfo(dtype)
    low, high = _resolve_range(low, high, finfo)
    low, high = float(low), float(high)
    values = torch.rand(shape, dtype=torch.float32, device=flag_gems.device)
    inp = (values * (high - low) + low).to(dtype)
    if inp.numel() > 1:
        edges = torch.tensor(
            [low, high], dtype=torch.float32, device=flag_gems.device
        ).to(dtype)
        flat = inp.view(-1)
        flat[:2] = edges
        if pin_zero:
            flat[-1] = torch.zeros((), dtype=dtype, device=flag_gems.device)
    return inp


def spec_int_input(dtype, shape, low, high):
    """Sample an integer tensor in [low, high] with both ends pinned.

    Integer inputs are built on CPU (GPU random init has no integer
    implementation) and clamped to the dtype's representable window (uint8
    cannot hold -1, so [-1,0] degenerates to [0,0]).  Sampling spans the full
    window per ATen native semantics; the exclusive-upper-bound overflow of
    torch.randint on int64 is avoided by clamping the inclusive form to
    iinfo.max as well.
    """
    info = torch.iinfo(dtype)
    low, high = _resolve_range(low, high, info)
    low = max(int(low), int(info.min))
    high = min(int(high), int(info.max))
    if low > high:
        low = high
    high = min(high, torch.iinfo(torch.int64).max - 1)
    inp = torch.randint(low, high + 1, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    if inp.numel() > 1:
        edges = torch.tensor([low, high], dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp.view(-1)[:2] = edges
    return inp


def spec_bool_input(shape):
    """Build a random bool tensor on CPU."""
    return torch.randint(0, 2, shape, dtype=torch.bool, device="cpu").to(
        flag_gems.device
    )
