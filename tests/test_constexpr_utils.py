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

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.utils.constexpr_utils import PLAIN_TUPLE_CONSTEXPR


@triton.jit
def _offset_kernel(ptr, index: tl.constexpr, strides: tl.constexpr):
    offset = 0
    for axis in tl.static_range(len(index) - 1, -1, -1):
        offset += (index[axis] if PLAIN_TUPLE_CONSTEXPR else index.value[axis]) * (
            strides[axis] if PLAIN_TUPLE_CONSTEXPR else strides.value[axis]
        )
    tl.store(ptr, offset)


def test_read_of_tuple_constexpr():
    # Every element of two tuple constexprs, the index being the variable of a static loop.
    out = torch.empty(1, dtype=torch.int32, device=flag_gems.device)
    _offset_kernel[(1,)](out, (2, 1, 3), (24, 12, 4))
    assert out.item() == 2 * 24 + 1 * 12 + 3 * 4


@triton.jit
def _last_kernel(ptr, shape: tl.constexpr):
    tl.store(
        ptr,
        (shape[-1] if PLAIN_TUPLE_CONSTEXPR else shape.value[-1])
        * (shape[-2] if PLAIN_TUPLE_CONSTEXPR else shape.value[-2]),
    )


def test_read_of_tuple_constexpr_at_a_negative_index():
    out = torch.empty(1, dtype=torch.int32, device=flag_gems.device)
    _last_kernel[(1,)](out, (2, 3, 4))
    assert out.item() == 12


@triton.jit
def _span_kernel(ptr, strides: tl.constexpr, count: tl.constexpr):
    # A kernel compares such a span at compile time, to choose the width of its index.
    span: tl.constexpr = count * (
        (strides[-2] if PLAIN_TUPLE_CONSTEXPR else strides.value[-2])
        + (strides[-1] if PLAIN_TUPLE_CONSTEXPR else strides.value[-1])
    )
    if span > 100:
        width = 64
    else:
        width = 32
    tl.store(ptr, width)


def test_read_of_tuple_constexpr_is_a_constant_of_compile_time():
    # The element takes part in a comparison of compile time, which a value of run time cannot.
    out = torch.empty(1, dtype=torch.int32, device=flag_gems.device)
    _span_kernel[(1,)](out, (24, 12, 4), 2)
    assert out.item() == 32
    _span_kernel[(1,)](out, (4800, 120, 40), 2)
    assert out.item() == 64
