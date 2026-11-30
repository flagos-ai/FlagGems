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


UNBIND_SHAPES = [
    (2, 3),
    (4, 8),
    (2, 3, 4),
    (2, 4, 8, 16),
]


@pytest.mark.unbind
@pytest.mark.parametrize("shape", UNBIND_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2, 3])
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES + utils.FP8_DTYPES
)
def test_unbind(shape, dim, dtype):
    if dim >= len(shape):
        pytest.skip(f"dim {dim} >= len(shape) {len(shape)}")

    inp = _make_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_outs = torch.unbind(ref_inp, dim)
    res_outs = flag_gems.unbind(inp, dim)

    assert len(res_outs) == len(
        ref_outs
    ), f"Length mismatch: {len(res_outs)} vs {len(ref_outs)}"

    for res, ref, inp_slice in zip(res_outs, ref_outs, torch.unbind(inp, dim)):
        utils.gems_assert_equal(res, ref)
        # Every slice is a zero-copy view of the input (the _copy variant
        # returns fresh storage instead).
        assert res.data_ptr() == inp_slice.data_ptr()
        assert res._is_view()
        assert res.shape == ref.shape
        assert res.stride() == ref.stride()


@pytest.mark.unbind
@pytest.mark.parametrize("shape", UNBIND_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_unbind_default_dim(shape, dtype):
    inp = _make_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_outs = torch.unbind(ref_inp)
    res_outs = flag_gems.unbind(inp)

    assert len(res_outs) == len(ref_outs)
    for res, ref in zip(res_outs, ref_outs):
        utils.gems_assert_equal(res, ref)


@pytest.mark.unbind
def test_unbind_mutation_propagates():
    # unbind is a view op: writing a slice must reach the original tensor.
    inp = torch.randn(4, 8, device=flag_gems.device)
    slices = flag_gems.unbind(inp, 1)
    snapshot = inp.clone()
    slices[2].fill_(0.0)
    assert torch.equal(inp[:, 2], torch.zeros(4, device=flag_gems.device))
    assert not torch.equal(inp, snapshot)


@pytest.mark.unbind
def test_unbind_dim_out_of_range():
    # Mirror ATen's IndexError for out-of-range dims.
    inp = torch.randn(3, 4, device=flag_gems.device)
    with pytest.raises(IndexError):
        flag_gems.unbind(inp, dim=2)
    with pytest.raises(IndexError):
        flag_gems.unbind(inp, dim=-3)
