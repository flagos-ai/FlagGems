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
from . import conftest as cfg

# rot90 test shapes - the rotation plane is dims=[0, 1]; higher-rank shapes
# check that the trailing dims are carried through unchanged
if cfg.QUICK_MODE:
    ROT90_SHAPES = [(2, 3), (100, 128), (2, 3, 2), (16, 24, 3, 5)]
    ROT90_K_VALUES = [0, 1, -1]
else:
    ROT90_SHAPES = [(2, 3), (5, 7), (100, 128), (2, 3, 2), (5, 7, 3), (16, 24, 3, 5)]
    ROT90_K_VALUES = [0, 1, 2, 3, -1, -2]


@pytest.mark.rot90
@pytest.mark.parametrize("shape", ROT90_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
@pytest.mark.parametrize("k", ROT90_K_VALUES)
def test_rot90(shape, dtype, k):
    if dtype in utils.BYTE_DTYPES:
        inp = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.rot90(ref_inp, k, [0, 1])
    res_out = flag_gems.rot90(inp, k, [0, 1])

    utils.gems_assert_equal(res_out, ref_out)


# ---------------------------------------------------------------------------
# Spec-grid expansion: >=2-dim spec shapes x full dtype window x k sweep
# (rotation count normalization incl. negative and >4-quarter values), plus
# non-[0,1] dims through the general transpose path.
# ---------------------------------------------------------------------------

ROT90_SPEC_SHAPES = [
    (2, 3),
    (7, 512),
    (256, 256),
    (1024, 1024),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
]

ROT90_SPEC_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
]

ROT90_SPEC_K_VALUES = [0, 1, 2, 3, -1, -2, -3, 7, -7]


def _rot90_input(shape, dtype):
    if dtype in utils.BYTE_DTYPES:
        return torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    if dtype in (torch.int32, torch.int64):
        return torch.randint(-1000, 1000, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    return torch.randn(shape, dtype=dtype, device=flag_gems.device)


@pytest.mark.rot90
@pytest.mark.parametrize("k", ROT90_SPEC_K_VALUES)
@pytest.mark.parametrize("dtype", ROT90_SPEC_DTYPES)
@pytest.mark.parametrize("shape", ROT90_SPEC_SHAPES)
def test_rot90_spec_grid(shape, dtype, k):
    if (
        flag_gems.vendor_name == "enflame"
        and dtype == torch.int64
        and k % 4 != 0
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame device-side aten::rot90 aborts on int64 input when k % 4 != 0"
        )
    inp = _rot90_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.rot90(ref_inp, k, [0, 1])
    res_out = flag_gems.rot90(inp, k, [0, 1])

    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.rot90
@pytest.mark.parametrize("k", ROT90_SPEC_K_VALUES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.parametrize("shape", [(2, 3, 4), (4, 5, 6, 7), (16, 7, 57, 32, 29)])
def test_rot90_dims_high_rank(shape, dtype, k):
    # Higher-rank shapes through the direct [0, 1] plane across the full k
    # sweep; the trailing dims must be carried through unchanged.
    inp = _rot90_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.rot90(ref_inp, k, [0, 1])
    res_out = flag_gems.rot90(inp, k, [0, 1])

    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out, ref_out)


# Rotation planes beyond [0, 1] go through the general transpose path:
# interior planes, non-adjacent planes, and their negative aliases. The plane
# dims must be in range (ATen rejects out-of-range dims the same way).
ROT90_SPEC_DIMS = [[1, 2], [0, 2], [-1, -2], [1, -1], [2, 0], [-2, -3]]


@pytest.mark.rot90
@pytest.mark.parametrize("k", [0, 1, -1, 2, 3, 7])
@pytest.mark.parametrize("dims", ROT90_SPEC_DIMS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.parametrize("shape", [(2, 3, 4), (4, 5, 6, 7), (16, 7, 57, 32, 29)])
def test_rot90_dims_general(shape, dtype, dims, k):
    # Non-[0,1] planes exercise the transpose -> rotate -> transpose-back path,
    # including negative plane indices and the swapped-size output shape.
    inp = _rot90_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.rot90(ref_inp, k, dims)
    res_out = flag_gems.rot90(inp, k, dims)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.rot90
@pytest.mark.parametrize("dims", [(1, 0), (0, 2), (-1, -3)])
@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_rot90_arbitrary_axes(dims, k):
    inp = torch.arange(24, dtype=torch.float32, device=flag_gems.device).reshape(
        2, 3, 4
    )
    inp = inp.transpose(0, 2)
    ref_out = torch.rot90(utils.to_reference(inp), k, dims)
    res_out = flag_gems.rot90(inp, k, dims)

    utils.gems_assert_equal(res_out, ref_out)
