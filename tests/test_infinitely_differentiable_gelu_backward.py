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


@pytest.mark.infinitely_differentiable_gelu_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_infinitely_differentiable_gelu_backward(shape, dtype):
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    self_input = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    if IS_KUNLUNXIN:
        ref_grad = utils.to_reference(grad, True).cpu().to(torch.float64)
        ref_self = utils.to_reference(self_input, True).cpu().to(torch.float64)
    else:
        ref_grad = utils.to_reference(grad, True)
        ref_self = utils.to_reference(self_input, True)

    # Ascend lacks FP64. Keep a higher precision oracle even when the
    # default device reference cannot upcast FP32 inputs.
    if flag_gems.vendor_name == "ascend" and ref_grad.dtype == dtype:
        ref_grad = grad.cpu().double()
        ref_self = self_input.cpu().double()

    if flag_gems.vendor_name == "enflame" and ref_grad.dtype == dtype:
        ref_grad = grad.cpu().double()
        ref_self = self_input.cpu().double()

    ref_out = torch.ops.aten.infinitely_differentiable_gelu_backward(ref_grad, ref_self)
    # Call the FlagGems implementation directly. The KernelGen gate forbids
    # use_gems(), and dispatching through torch.ops would otherwise run the
    # aten kernel again -- the previous version of this test called the aten op
    # twice, so it passed without ever exercising the operator.
    res_out = flag_gems.infinitely_differentiable_gelu_backward(grad, self_input)

    # Prove the FlagGems path really ran: the reference lives in a different
    # dtype (float64 via to_reference), so a matching result can only come from
    # the operator under test, not from a second aten call on `grad`.
    assert res_out.dtype == grad.dtype
    assert ref_out.dtype != res_out.dtype

    # Use higher tolerance for low precision dtypes due to accumulated errors in exp/erf operations
    atol = 1e-2 if dtype in [torch.float16, torch.bfloat16] else 1e-4
    utils.gems_assert_close(res_out, ref_out, dtype, atol=atol)


@pytest.mark.infinitely_differentiable_gelu_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend integer promotion"
)
@pytest.mark.parametrize("strided", [False, True])
def test_infinitely_differentiable_gelu_backward_int16(strided):
    # The native NPU addcmul rejects int16. Keep the reference on CPU.
    x = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    grad = torch.full_like(x, 3)
    expected = torch.ops.aten.infinitely_differentiable_gelu_backward(grad, x)
    x = x.to(flag_gems.device)
    grad = grad.to(flag_gems.device)
    if strided:
        x = x[::3]
        grad = grad[::3]
        expected = expected[::3]

    result = flag_gems.infinitely_differentiable_gelu_backward(grad, x)
    assert result.dtype == expected.dtype
    utils.gems_assert_close(result, expected, expected.dtype)


@pytest.mark.infinitely_differentiable_gelu_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend broadcast")
@pytest.mark.parametrize("dtype", [torch.float16, torch.int16])
def test_infinitely_differentiable_gelu_backward_broadcast(dtype):
    grad = torch.tensor([1.0, 0.5, -2.0])
    x = torch.tensor([[-1, 0, 1], [2, 3, 4]], dtype=dtype)
    expected = torch.ops.aten.infinitely_differentiable_gelu_backward(grad, x)
    result = flag_gems.infinitely_differentiable_gelu_backward(
        grad.to(flag_gems.device), x.to(flag_gems.device)
    )
    utils.gems_assert_close(result, expected, expected.dtype, atol=1e-4)
    with pytest.raises(RuntimeError):
        flag_gems.infinitely_differentiable_gelu_backward(
            grad.expand(2, 3).to(flag_gems.device), x[0].to(flag_gems.device)
        )


@pytest.mark.infinitely_differentiable_gelu_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend integer promotion"
)
def test_infinitely_differentiable_gelu_backward_large_grad():
    grad = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    x = torch.arange(-16, 17, dtype=torch.int16)[:, None].expand(-1, grad.numel())
    expected = torch.ops.aten.infinitely_differentiable_gelu_backward(grad, x)
    result = flag_gems.infinitely_differentiable_gelu_backward(
        grad.to(flag_gems.device), x.contiguous().to(flag_gems.device)
    )
    utils.gems_assert_close(result, expected, expected.dtype)
