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

# unbind_copy test shapes
UNBIND_COPY_SHAPES = [
    (2, 3),
    (3, 4),
    (4, 8),
    (2, 3, 4),
    (4, 8, 16),
    (2, 4, 8, 16),
]


@pytest.mark.unbind_copy
@pytest.mark.parametrize("shape", UNBIND_COPY_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_unbind_copy(shape, dim, dtype):
    if dim >= len(shape):
        pytest.skip(f"dim {dim} >= len(shape) {len(shape)}")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.unbind_copy(ref_inp, dim)
    res_out = flag_gems.unbind_copy(inp, dim)

    assert len(res_out) == len(
        ref_out
    ), f"Length mismatch: {len(res_out)} vs {len(ref_out)}"

    for i, (res, ref) in enumerate(zip(res_out, ref_out)):
        utils.gems_assert_equal(res, ref)


def _make_low_precision_input(shape, dtype):
    """fp8/integer inputs have no direct GPU random init; sample in fp32 and cast."""
    if dtype in utils.BYTE_DTYPES:
        return utils.randint_in_range(shape, dtype).to(flag_gems.device)
    # FP8_DTYPES is arch-gated in accuracy_utils.py; the copy kernels accept
    # fp8 like native alias_copy/unbind_copy do.
    return torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)


LOW_PRECISION_DTYPES = utils.BYTE_DTYPES + utils.FP8_DTYPES


@pytest.mark.unbind_copy
@pytest.mark.parametrize("shape", UNBIND_COPY_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
def test_unbind_copy_low_precision(shape, dim, dtype):
    # Native unbind_copy accepts int8/uint8/fp8 (copy semantics); reuse the
    # float case with low-precision inputs.
    if dim >= len(shape):
        pytest.skip(f"dim {dim} >= len(shape) {len(shape)}")

    inp = _make_low_precision_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.unbind_copy(ref_inp, dim)
    res_out = flag_gems.unbind_copy(inp, dim)

    assert len(res_out) == len(ref_out)
    for res, ref in zip(res_out, ref_out):
        utils.gems_assert_equal(res, ref)


@pytest.mark.unbind_copy
@pytest.mark.parametrize("shape", UNBIND_COPY_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_unbind_copy_default_dim(shape, dtype):
    # Test with default dim=0
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.unbind_copy(ref_inp)
    res_out = flag_gems.unbind_copy(inp)

    assert len(res_out) == len(
        ref_out
    ), f"Length mismatch: {len(res_out)} vs {len(ref_out)}"

    for i, (res, ref) in enumerate(zip(res_out, ref_out)):
        utils.gems_assert_equal(res, ref)
