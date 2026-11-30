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


def _make_input(shape, dtype):
    """fp8/integer inputs have no direct GPU random init; sample in fp32 and cast."""
    if dtype in utils.BYTE_DTYPES:
        return utils.randint_in_range(shape, dtype).to(flag_gems.device)
    if dtype in utils.FP8_DTYPES:
        return torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(
            dtype
        )
    return torch.randn(shape, dtype=dtype, device=flag_gems.device)


def _assert_view_metadata(res, ref, x):
    """The view contract shared by every supported input: identical shape,
    stride, storage alias and view-ness as native ATen."""
    assert tuple(res.shape) == tuple(ref.shape)
    assert tuple(res.stride()) == tuple(ref.stride())
    assert res.data_ptr() == x.data_ptr(), "alias must share the input storage"
    assert res._is_view()


@pytest.mark.alias
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES + utils.FP8_DTYPES
)
def test_alias(shape, dtype):
    inp = _make_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.alias(ref_inp)
    res_out = flag_gems.alias(inp)

    utils.gems_assert_equal(res_out, ref_out)
    _assert_view_metadata(res_out, ref_out, inp)


@pytest.mark.alias
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_alias_mutation_propagates(dtype):
    # alias is a view, not a copy: writes through it must reach the original
    # tensor (the _copy variant behaves the other way).
    inp = _make_input((4, 8), dtype)
    res = flag_gems.alias(inp)
    snapshot = inp.clone()
    res.view(-1)[0] = res.view(-1)[1]
    assert inp.view(-1)[0].item() == res.view(-1)[1].item()
    assert not torch.equal(inp, snapshot) or inp.numel() == 1


@pytest.mark.alias
def test_alias_non_contiguous():
    # ATen alias preserves the input layout; it must not fall back to a
    # contiguous copy.
    base = torch.randn(6, 8, device=flag_gems.device)
    inp = base.t()
    res = flag_gems.alias(inp)
    assert res.data_ptr() == inp.data_ptr()
    assert res.stride() == inp.stride()
    utils.gems_assert_equal(res, inp.cpu())
