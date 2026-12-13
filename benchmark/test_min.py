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

import pytest
import torch

import flag_gems

from . import base, consts


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="aten and cpu dosenot support",
)
@pytest.mark.min
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_min():
    bench = base.UnaryReductionBenchmark(
        op_name="min", torch_op=torch.min, dtypes=consts.FLOAT_DTYPES
    )
    bench.run()


def _reduction_dtypes_for_vendor():
    # enflame: the native baseline `torch.min(inp, dim)` aborts the whole
    # process for the 16-bit dtypes (topsaten status NOT_SUPPORT: the int64
    # index output is unsupported for Half/BFloat16), so only float32 can be
    # timed there. Every other vendor keeps the full dtype list.
    if flag_gems.vendor_name == "enflame":
        return [torch.float32]
    return consts.FLOAT_DTYPES


@pytest.mark.min_dim
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_min_dim():
    bench = base.UnaryReductionBenchmark(
        op_name="min_dim", torch_op=torch.min, dtypes=_reduction_dtypes_for_vendor()
    )
    bench.run()


def min_values(inp, dim=None, keepdim=False):
    """Native reference: both min overloads, values only."""
    if dim is None:
        return torch.min(inp)
    return torch.min(inp, dim, keepdim=keepdim).values


def gems_min_values(inp, dim=None, keepdim=False):
    """FlagGems candidate entry: both min overloads, values only."""
    if dim is None:
        return flag_gems.min(inp)
    return flag_gems.min_dim(inp, dim, keepdim=keepdim).values


@pytest.mark.min_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_min_backward():
    # UnaryReductionBenchmark feeds (inp, 1) for every multi-dimensional shape
    # and (inp,) for the 1-D shape, so this single benchmark covers both the
    # value-selecting `min.dim` adjoint and the global `min` tie-splitting
    # adjoint over the five core shapes.
    bench = base.UnaryReductionBenchmark(
        op_name="min",
        torch_op=min_values,
        dtypes=_reduction_dtypes_for_vendor(),
        is_backward=True,
    )
    bench.set_gems(gems_min_values)
    bench.run()
