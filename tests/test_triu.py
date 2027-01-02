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

SHAPE_DIAGONAL = list(zip(utils.POINTWISE_SHAPES, [-2, -2, -1, 0, 1, 3]))


@pytest.mark.triu
@pytest.mark.parametrize("shape, diagonal", SHAPE_DIAGONAL)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_triu(shape, diagonal, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp = utils.unsqueeze_tensor(inp, 2)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.triu(ref_inp, diagonal)

    res_out = flag_gems.triu(inp, diagonal)

    utils.gems_assert_equal(res_out, ref_out)
    assert res_out.is_contiguous(), "triu output should be contiguous"


@pytest.mark.triu
@pytest.mark.parametrize("shape, diagonal", SHAPE_DIAGONAL)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_triu_noncontiguous(shape, diagonal, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp = utils.unsqueeze_tensor(inp, 2)

    if inp.dim() >= 2:
        inp = inp.transpose(-2, -1)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.triu(ref_inp, diagonal)

    res_out = flag_gems.triu(inp, diagonal)

    utils.gems_assert_equal(res_out, ref_out)
    assert res_out.is_contiguous(), "triu output should always be contiguous"


@pytest.mark.triu_
@pytest.mark.parametrize("shape, diagonal", SHAPE_DIAGONAL)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_triu_(shape, diagonal, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp = utils.unsqueeze_tensor(inp, 2)

    ref_inp = utils.to_reference(inp.clone())
    inp_original = inp.clone().detach()

    ref_inp.triu_(diagonal)

    original_stride = inp.stride()
    original_data_ptr = inp.data_ptr()

    res = flag_gems.triu_(inp, diagonal)

    utils.gems_assert_equal(inp, ref_inp)

    assert res is inp, "triu_ should return the input tensor itself to support chaining"

    assert (
        inp.data_ptr() == original_data_ptr
    ), "triu_ should modify in-place, data pointer should not change"

    assert (
        inp.stride() == original_stride
    ), f"triu_ should preserve stride. Expected {original_stride}, got {inp.stride()}"

    M, N = inp.shape[-2], inp.shape[-1]
    should_modify = any(j < i + diagonal for i in range(M) for j in range(N))

    if should_modify:
        assert not torch.allclose(inp, inp_original), (
            "triu_ in-place modification not implemented, "
            "the original tensor remains unchanged!"
        )


@pytest.mark.triu_
@pytest.mark.parametrize("shape, diagonal", SHAPE_DIAGONAL)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_triu_inplace_noncontiguous(shape, diagonal, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp = utils.unsqueeze_tensor(inp, 2)

    if inp.dim() >= 2:
        inp = inp.transpose(-2, -1)

    ref_inp = utils.to_reference(inp.clone())
    inp_original = inp.clone().detach()

    ref_inp.triu_(diagonal)

    original_stride = inp.stride()
    original_data_ptr = inp.data_ptr()

    res = flag_gems.triu_(inp, diagonal)

    utils.gems_assert_equal(inp, ref_inp)

    assert res is inp, "triu_ should return the input tensor itself to support chaining"

    assert inp.stride() == original_stride, (
        f"triu_ should preserve stride even for non-contiguous input. "
        f"Expected {original_stride}, got {inp.stride()}"
    )

    assert (
        inp.data_ptr() == original_data_ptr
    ), "triu_ should modify in-place, data pointer should not change"

    M, N = inp.shape[-2], inp.shape[-1]
    should_modify = any(j < i + diagonal for i in range(M) for j in range(N))

    if should_modify:
        assert not torch.allclose(
            inp, inp_original
        ), "triu_ should modify non-contiguous tensor in-place"


EMPTY_SHAPES = [
    (0, 3),
    (3, 0),
    (2, 0, 3),
    (2, 3, 0),
    (0, 3, 4),
    (2, 0, 3, 4),
    (2, 3, 0, 4),
]
EMPTY_DIAGONALS = [-2, -1, 0, 1, 3]

GENERIC_TRIU = pytest.mark.skipif(
    flag_gems.triu is not flag_gems.ops.triu,
    reason="requires the generic triu implementation",
)
GENERIC_TRIU_ = pytest.mark.skipif(
    flag_gems.triu_ is not flag_gems.ops.triu_,
    reason="requires the generic triu_ implementation",
)


def _empty_input(shape, dtype, strided):
    if not strided:
        return torch.empty(shape, dtype=dtype, device=flag_gems.device)

    # PyTorch reports every zero-element tensor as contiguous, so build a view
    # from a larger base that still carries non-dense strides.
    base_shape = tuple(size * 2 if size > 0 else 1 for size in shape)
    base = torch.empty(base_shape, dtype=dtype, device=flag_gems.device)
    index = tuple(slice(None, None, 2) if size > 0 else slice(0, 0) for size in shape)
    view = base[index]
    assert view.shape == shape
    return view


@GENERIC_TRIU
@pytest.mark.triu
@pytest.mark.parametrize("shape", EMPTY_SHAPES)
@pytest.mark.parametrize("diagonal", EMPTY_DIAGONALS)
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_triu_empty(shape, diagonal, strided, dtype, caplog):
    inp = _empty_input(shape, dtype, strided)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.triu(ref_inp, diagonal)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.triu)):
        res_out = flag_gems.triu(inp, diagonal)

    assert f"{utils.gems_log_prefix(flag_gems.triu)} TRIU" in caplog.text
    assert res_out.shape == ref_out.shape
    assert res_out.dtype == dtype
    assert res_out.device == inp.device
    assert res_out.is_contiguous()
    assert res_out.stride() == ref_out.stride()
    utils.gems_assert_close(res_out, ref_out, dtype)


@GENERIC_TRIU_
@pytest.mark.triu_
@pytest.mark.parametrize("shape", EMPTY_SHAPES)
@pytest.mark.parametrize("diagonal", EMPTY_DIAGONALS)
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_triu_inplace_empty(shape, diagonal, strided, dtype, caplog):
    inp = _empty_input(shape, dtype, strided)

    ref_inp = utils.to_reference(inp.clone())
    ref_inp.triu_(diagonal)

    original_stride = inp.stride()
    original_data_ptr = inp.data_ptr()

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.triu_)):
        res = flag_gems.triu_(inp, diagonal)

    assert f"{utils.gems_log_prefix(flag_gems.triu_)} TRIU_" in caplog.text
    assert res is inp, "triu_ should return the input tensor itself to support chaining"
    assert inp.data_ptr() == original_data_ptr
    assert inp.stride() == original_stride
    assert inp.shape == ref_inp.shape
    assert inp.dtype == dtype
    utils.gems_assert_close(inp, ref_inp, dtype)


@GENERIC_TRIU
@pytest.mark.triu
def test_triu_empty_rejects_low_rank(caplog):
    inp = torch.empty((0,), dtype=torch.float32, device=flag_gems.device)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.triu)):
        with pytest.raises(AssertionError):
            flag_gems.triu(inp, 0)

    assert f"{utils.gems_log_prefix(flag_gems.triu)} TRIU" in caplog.text


@GENERIC_TRIU_
@pytest.mark.triu_
def test_triu_inplace_empty_rejects_low_rank(caplog):
    inp = torch.empty((0,), dtype=torch.float32, device=flag_gems.device)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.triu_)):
        with pytest.raises(AssertionError):
            flag_gems.triu_(inp, 0)

    assert f"{utils.gems_log_prefix(flag_gems.triu_)} TRIU_" in caplog.text
