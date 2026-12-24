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

from . import accuracy_utils as utils


@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin TLE fast-path index validation",
)
@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("functional", marks=pytest.mark.scatter_reduce_two),
        pytest.param("inplace", marks=pytest.mark.scatter_reduce_two_),
        pytest.param("out", marks=pytest.mark.scatter_reduce_two_out),
    ],
)
@pytest.mark.parametrize("bad_index", [-1, 64, 2**32])
def test_scatter_reduce_tle_fast_path_invalid_index(variant, bad_index):
    """Reject out-of-range int64 indices before the fast path addresses memory."""
    shape = (64, 64)
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    src = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    index = torch.zeros(shape, dtype=torch.int64, device=flag_gems.device)
    index[0, 0] = bad_index
    original_inp = inp.clone()
    with pytest.raises(RuntimeError, match="out of bounds"):
        if variant == "functional":
            flag_gems.scatter_reduce(inp, 1, index, src, "sum")
        elif variant == "inplace":
            flag_gems.scatter_reduce_(inp, 1, index, src, "sum")
        else:
            out = torch.empty_like(inp)
            flag_gems.scatter_reduce_out(inp, 1, index, src, "sum", out=out)
    utils.gems_assert_equal(inp, utils.to_reference(original_inp))
