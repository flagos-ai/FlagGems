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


def ref_fake_quantize_per_tensor_affine_cachemask_backward(grad, mask):
    # Kunlunxin eager computes `grad * mask` with the sign of zero lost (a
    # masked-out negative grad collapses to +0.0), while the kernel and the CPU
    # reference preserve -0.0. Compute the reference on CPU there so the
    # mask_semantics signbit check compares against the IEEE-correct sign.
    # Other backends keep the on-device reference (their eager matches it).
    if flag_gems.vendor_name != "kunlunxin":
        return torch.ops.aten.fake_quantize_per_tensor_affine_cachemask_backward(
            grad, mask
        )
    grad_cpu = grad.cpu() if isinstance(grad, torch.Tensor) else grad
    mask_cpu = mask.cpu() if isinstance(mask, torch.Tensor) else mask
    ref = torch.ops.aten.fake_quantize_per_tensor_affine_cachemask_backward(
        grad_cpu, mask_cpu
    )
    if not utils.TO_CPU and isinstance(grad, torch.Tensor):
        ref = ref.to(grad.dtype).to(grad.device)
    return ref


@pytest.mark.fake_quantize_per_tensor_affine_cachemask_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fake_quantize_per_tensor_affine_cachemask_backward(shape, dtype):
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randint(0, 2, shape, dtype=torch.bool, device=flag_gems.device)
    ref_grad = utils.to_reference(grad)
    ref_mask = utils.to_reference(mask)

    ref_out = torch.ops.aten.fake_quantize_per_tensor_affine_cachemask_backward(
        ref_grad, ref_mask
    )
    res_out = flag_gems.fake_quantize_per_tensor_affine_cachemask_backward(grad, mask)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.fake_quantize_per_tensor_affine_cachemask_backward
def test_fake_quantize_per_tensor_affine_cachemask_backward_mask_semantics():
    grad = torch.tensor(
        [-3.0, -0.0, 1.5, float("inf"), -float("inf"), float("nan")],
        device=flag_gems.device,
    )
    mask = torch.tensor([False, False, True, False, False, False], device=grad.device)
    ref_out = ref_fake_quantize_per_tensor_affine_cachemask_backward(
        utils.to_reference(grad), utils.to_reference(mask)
    )

    res_out = flag_gems.fake_quantize_per_tensor_affine_cachemask_backward(grad, mask)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)
    # CPU and CUDA can produce NaNs with different sign bits for inf * 0. NaN
    # sign is not part of the operator contract, but signed zero still is.
    res_not_nan = ~torch.isnan(res_out)
    ref_not_nan = ~torch.isnan(ref_out)
    if flag_gems.vendor_name == "ascend":
        # NPU signbit can report False for a stored negative zero, so compare
        # the sign bits on the host.
        res_out = res_out.cpu()
        ref_out = ref_out.cpu()
        res_not_nan = res_not_nan.cpu()
        ref_not_nan = ref_not_nan.cpu()
    utils.gems_assert_equal(
        torch.signbit(res_out)[res_not_nan], torch.signbit(ref_out)[ref_not_nan]
    )


@pytest.mark.fake_quantize_per_tensor_affine_cachemask_backward
def test_fake_quantize_per_tensor_affine_cachemask_backward_noncontiguous():
    grad = torch.randn((2, 3, 5), device=flag_gems.device).transpose(0, 2)
    mask = torch.randint(
        0, 2, (2, 3, 5), dtype=torch.bool, device=flag_gems.device
    ).transpose(0, 2)
    ref_out = torch.ops.aten.fake_quantize_per_tensor_affine_cachemask_backward(
        utils.to_reference(grad), utils.to_reference(mask)
    )

    res_out = flag_gems.fake_quantize_per_tensor_affine_cachemask_backward(grad, mask)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.fake_quantize_per_tensor_affine_cachemask_backward
def test_fake_quantize_per_tensor_affine_cachemask_backward_empty():
    grad = torch.empty((2, 0, 3), device=flag_gems.device)
    mask = torch.empty((2, 0, 3), dtype=torch.bool, device=flag_gems.device)

    output = flag_gems.fake_quantize_per_tensor_affine_cachemask_backward(grad, mask)

    assert output.shape == grad.shape
    assert output.dtype == grad.dtype
