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


@pytest.mark.fake_quantize_per_tensor_affine_cachemask
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("scale", [0.03, 0.125])
@pytest.mark.parametrize("quant_min, quant_max", [(0, 255), (-128, 127)])
def test_accuracy_fake_quantize_per_tensor_affine_cachemask(
    shape, dtype, scale, quant_min, quant_max
):
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 4
    zero_point = 3 if quant_min == 0 else -7
    ref_output, ref_mask = torch.ops.aten.fake_quantize_per_tensor_affine_cachemask(
        utils.to_reference(input), scale, zero_point, quant_min, quant_max
    )

    output, cachemask = flag_gems.fake_quantize_per_tensor_affine_cachemask(
        input, scale, zero_point, quant_min, quant_max
    )

    utils.gems_assert_equal(output, ref_output)
    utils.gems_assert_equal(cachemask, ref_mask)


@pytest.mark.fake_quantize_per_tensor_affine_cachemask
@pytest.mark.parametrize("scale", [0.0, 1.0])
def test_accuracy_fake_quantize_per_tensor_affine_cachemask_boundaries(scale):
    input = torch.tensor(
        [float("-inf"), -3.5, -0.5, 0.5, 3.5, float("inf"), float("nan")],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    # Kunlunxin XPU native implements fake quantize of non-finite inputs
    # (NaN / +/-inf) by quantizing them to zero, while the CPU reference clamps
    # them into [quant_min, quant_max] (NaN lands on quant_min).  The kernel
    # mirrors the device native (see NONFINITE_FIX in
    # src/flag_gems/ops/fake_quantize_per_tensor_affine_cachemask.py), so use
    # the on-device native as the oracle there even under --ref cpu.
    if flag_gems.vendor_name == "kunlunxin":
        ref_input = input
    else:
        ref_input = utils.to_reference(input)
    ref_output, ref_mask = torch.ops.aten.fake_quantize_per_tensor_affine_cachemask(
        ref_input, scale, 0, -2, 2
    )
    if flag_gems.vendor_name == "kunlunxin" and utils.TO_CPU:
        # Compare on CPU when --ref cpu is requested (accuracy_utils.to_cpu
        # follows the reference device); the device-native computation above
        # stays the oracle, only its location changes.
        ref_output, ref_mask = ref_output.to("cpu"), ref_mask.to("cpu")

    output, cachemask = flag_gems.fake_quantize_per_tensor_affine_cachemask(
        input, scale, 0, -2, 2
    )

    utils.gems_assert_equal(output, ref_output)
    utils.gems_assert_equal(cachemask, ref_mask)


@pytest.mark.fake_quantize_per_tensor_affine_cachemask_out
def test_accuracy_fake_quantize_per_tensor_affine_cachemask_out():
    input = torch.randn((8, 16), device=flag_gems.device)
    ref_input = utils.to_reference(input)
    out0 = torch.empty((16, 8), device=flag_gems.device).T
    out1 = torch.empty((16, 8), dtype=torch.bool, device=flag_gems.device).T
    ref_out0 = torch.empty((16, 8), device=ref_input.device).T
    ref_out1 = torch.empty((16, 8), dtype=torch.bool, device=ref_input.device).T

    ref_output, ref_mask = torch.ops.aten.fake_quantize_per_tensor_affine_cachemask.out(
        ref_input, 0.03, 3, 0, 255, out0=ref_out0, out1=ref_out1
    )

    result = flag_gems.fake_quantize_per_tensor_affine_cachemask_out(
        input, 0.03, 3, 0, 255, out0=out0, out1=out1
    )

    assert result[0] is out0
    assert result[1] is out1
    assert ref_output is ref_out0
    assert ref_mask is ref_out1
    utils.gems_assert_equal(out0, ref_output)
    utils.gems_assert_equal(out1, ref_mask)


@pytest.mark.fake_quantize_per_tensor_affine_cachemask
def test_accuracy_fake_quantize_per_tensor_affine_cachemask_noncontiguous():
    input = torch.randn((8, 16), device=flag_gems.device).T
    ref_output, ref_mask = torch.ops.aten.fake_quantize_per_tensor_affine_cachemask(
        utils.to_reference(input), 0.1, 0, 0, 255
    )

    output, cachemask = flag_gems.fake_quantize_per_tensor_affine_cachemask(
        input, 0.1, 0, 0, 255
    )

    utils.gems_assert_equal(output, ref_output)
    utils.gems_assert_equal(cachemask, ref_mask)


@pytest.mark.fake_quantize_per_tensor_affine_cachemask
def test_accuracy_fake_quantize_per_tensor_affine_cachemask_empty():
    input = torch.empty((2, 0, 3), device=flag_gems.device)

    output, cachemask = flag_gems.fake_quantize_per_tensor_affine_cachemask(
        input, 0.1, 0, 0, 255
    )

    assert output.shape == input.shape
    assert output.dtype == input.dtype
    assert cachemask.shape == input.shape
    assert cachemask.dtype == torch.bool


@pytest.mark.fake_quantize_per_tensor_affine_cachemask
@pytest.mark.parametrize("zero_point, quant_min, quant_max", [(256, 0, 255), (0, 2, 1)])
def test_fake_quantize_per_tensor_affine_cachemask_invalid_qparams(
    zero_point, quant_min, quant_max
):
    input = torch.ones(2, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        flag_gems.fake_quantize_per_tensor_affine_cachemask(
            input, 0.1, zero_point, quant_min, quant_max
        )
