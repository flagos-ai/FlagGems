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

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


@pytest.mark.hardswish_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardswish_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp.clone()).cpu()
    else:
        ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardswish_(ref_inp)
    res_out = flag_gems.hardswish_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardswish
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardswish(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 3.0
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.nn.functional.hardswish(ref_inp)
    res_out = flag_gems.hardswish(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardswish_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardswish_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 3.0
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.empty_like(ref_inp)
    torch.ops.aten.hardswish.out(ref_inp, out=ref_out)

    out = torch.empty_like(inp)
    res_out = flag_gems.hardswish_out(inp, out=out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.hardswish
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardswish_special_values(dtype):
    # Cover boundary values: +/-inf, +/-0, nan and the piecewise knots at +/-3.
    # Compare against PyTorch so whatever aten produces for these (e.g. NaN from
    # -inf * 0 in the mid region) is matched exactly.
    values = [
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
        -0.0,
        -3.0,
        3.0,
        -6.0,
        6.0,
    ]
    inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp, True).cpu()
    else:
        ref_inp = utils.to_reference(inp, True)

    ref_out = torch.nn.functional.hardswish(ref_inp)
    res_out = flag_gems.hardswish(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


if IS_KUNLUNXIN:

    @pytest.mark.hardswish_out
    @pytest.mark.parametrize("out_shape", [(17, 33), (1,), (3, 2), (0,)])
    @pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
    def test_hardswish_out_resizes_mismatched_out(out_shape, dtype):
        shape = (2, 19, 7)
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 3.0
        ref_inp = utils.to_reference(inp, True)

        ref_out = torch.empty(out_shape, dtype=ref_inp.dtype, device=ref_inp.device)
        ref_res = torch.ops.aten.hardswish.out(ref_inp, out=ref_out)

        out = torch.empty(out_shape, dtype=dtype, device=flag_gems.device)
        res_out = flag_gems.hardswish_out(inp, out=out)

        assert res_out is out
        assert out.shape == ref_res.shape == inp.shape
        utils.gems_assert_close(out, ref_res, dtype)

    @pytest.mark.hardswish_out
    @pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
    def test_hardswish_out_empty_input_resizes_out(dtype):
        inp = torch.randn((0, 3), dtype=dtype, device=flag_gems.device)
        ref_inp = utils.to_reference(inp, True)

        ref_out = torch.empty((4, 5), dtype=ref_inp.dtype, device=ref_inp.device)
        ref_res = torch.ops.aten.hardswish.out(ref_inp, out=ref_out)

        out = torch.empty((4, 5), dtype=dtype, device=flag_gems.device)
        res_out = flag_gems.hardswish_out(inp, out=out)

        assert res_out is out
        assert out.shape == ref_res.shape == (0, 3)
        utils.gems_assert_close(out, ref_res, dtype)

    @pytest.mark.hardswish_out
    @pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
    def test_hardswish_out_dtype_mismatch_raises(dtype):
        inp = torch.randn(16, dtype=dtype, device=flag_gems.device)
        other_dtype = torch.float32 if dtype != torch.float32 else torch.float16
        out = torch.empty(16, dtype=other_dtype, device=flag_gems.device)

        with pytest.raises(RuntimeError):
            flag_gems.hardswish_out(inp, out=out)

    @pytest.mark.hardswish_out
    @pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
    def test_hardswish_out_noncontiguous_slice(dtype):
        numel = 64
        sentinel = 3.25
        inp = torch.randn(numel, dtype=dtype, device=flag_gems.device) * 3.0
        ref_inp = utils.to_reference(inp, True)

        ref_buf = torch.full(
            (2 * numel,), sentinel, dtype=ref_inp.dtype, device=ref_inp.device
        )
        ref_out = ref_buf[::2]
        torch.ops.aten.hardswish.out(ref_inp, out=ref_out)

        buf = torch.full((2 * numel,), sentinel, dtype=dtype, device=flag_gems.device)
        out = buf[::2]
        assert not out.is_contiguous()

        res_out = flag_gems.hardswish_out(inp, out=out)

        assert res_out is out
        assert out.shape == ref_out.shape == inp.shape
        assert out.stride() == (2,)
        utils.gems_assert_close(out, ref_out, dtype)
        utils.gems_assert_close(buf[1::2], ref_buf[1::2], dtype)
        utils.gems_assert_close(buf, ref_buf, dtype)
