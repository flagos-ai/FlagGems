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


@pytest.mark.masked_fill
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("value_type", ["tensor", "scalar_tensor", "scalar"])
def test_masked_fill(shape, dtype, threshold, value_type):
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold
    if value_type == "tensor":
        # Keep the value a 0-dim tensor (the .Tensor overload), but match the
        # input dtype: the on-device reference (native torch.masked_fill on XPU)
        # rejects a mismatched dtype ("data type not matched! kint64/kfloat16").
        value = torch.tensor(1024, dtype=dtype, device=flag_gems.device)
    elif value_type == "scalar_tensor":
        value = torch.scalar_tensor(1024, dtype=dtype, device=flag_gems.device)
    else:
        value = 1024

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    if torch.is_tensor(value):
        ref_out = torch.masked_fill(ref_inp, ref_mask, utils.to_reference(value))
    else:
        ref_out = torch.masked_fill(ref_inp, ref_mask, value)
    res_out = flag_gems.masked_fill(inp, mask, value)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.masked_fill_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("value_type", ["tensor", "scalar_tensor", "scalar"])
def test_masked_fill_(shape, dtype, threshold, value_type):
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold
    if value_type == "tensor":
        # Match the input dtype for the same reason as in ``test_masked_fill``:
        # the on-device reference rejects a mismatched value dtype.
        value = torch.tensor(1024, dtype=dtype, device=flag_gems.device)
    elif value_type == "scalar_tensor":
        value = torch.scalar_tensor(1024, dtype=dtype, device=flag_gems.device)
    else:
        value = 1024

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    if torch.is_tensor(value):
        ref_inp.masked_fill_(ref_mask, utils.to_reference(value))
    else:
        ref_inp.masked_fill_(ref_mask, value)
    flag_gems.masked_fill_(inp, mask, value)

    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.masked_fill_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
def test_masked_fill_scalar(shape, dtype, threshold):
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold
    value = 1024

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    ref_out = torch.masked_fill(ref_inp, ref_mask, value)
    res_out = flag_gems.masked_fill(inp, mask, value)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.masked_fill_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("value", [1024, -512, 0.5, -0.25])
def test_masked_fill_scalar_(shape, dtype, threshold, value):
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    ref_inp.masked_fill_(ref_mask, value)
    flag_gems.masked_fill_(inp, mask, value)

    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.masked_fill
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX regression")
@pytest.mark.parametrize(
    "data,mask_data",
    [
        ([[2.0, 3.0, 4.0]], [[True], [False]]),
        (5.0, [True, False]),
    ],
)
def test_metax_masked_fill_broadcast_expands_input(data, mask_data):
    inp = torch.tensor(data, device=flag_gems.device)
    mask = torch.tensor(mask_data, device=flag_gems.device)
    original = utils.to_reference(inp).clone()
    expected = original.masked_fill(utils.to_reference(mask), 0.0)
    actual = flag_gems.masked_fill(inp, mask, 0.0)
    assert actual.device == inp.device
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(inp, original)


@pytest.mark.masked_fill
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX regression")
@pytest.mark.parametrize("method", ["masked_fill", "masked_fill_"])
@pytest.mark.parametrize(
    "dtype,data,value",
    [
        (torch.int64, [12345678912345, 12345678912345], 0.5),
        (torch.bool, [False, False], 0.5),
        (torch.float64, [2.0, 3.00000000001], 2.00000000001),
        (torch.complex64, [2 + 3j, 5 + 7j], 0.5 + 3j),
    ],
)
def test_metax_masked_fill_preserves_dtype_precision(method, dtype, data, value):
    inp = torch.tensor(data, dtype=dtype, device=flag_gems.device)
    mask = torch.tensor([True, False], device=flag_gems.device)
    baseline = utils.to_reference(inp).clone()
    expected = getattr(baseline, method)(utils.to_reference(mask), value)
    actual = getattr(flag_gems, method)(inp, mask, value)
    assert actual.device == inp.device
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(inp, baseline)


@pytest.mark.masked_fill
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX regression")
@pytest.mark.parametrize("method", ["masked_fill", "masked_fill_"])
@pytest.mark.parametrize(
    "mask_dtype,value,message",
    [
        (torch.int32, 1.0, "boolean"),
        (torch.bool, 1e10, "overflow"),
    ],
)
def test_metax_masked_fill_rejects_invalid_arguments(
    method, mask_dtype, value, message
):
    inp = torch.tensor([2.0, 3.0], dtype=torch.float16, device=flag_gems.device)
    mask = torch.tensor([1, 0], dtype=mask_dtype, device=flag_gems.device)
    with pytest.raises(RuntimeError, match=message):
        getattr(flag_gems, method)(inp, mask, value)
