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


def _check_prelu_kernel_backward(grad_output, x, weight):
    # Ascend reduces grad_weight and rejects last-dimension weights.
    # CPU ATen returns the per-element gradients expected from this kernel.
    if flag_gems.vendor_name == "ascend":
        ref_args = (grad_output.cpu(), x.cpu(), weight.cpu())
    else:
        ref_args = tuple(utils.to_reference(t) for t in (grad_output, x, weight))
    ref_input, ref_weight = torch.ops.aten._prelu_kernel_backward(*ref_args)

    # The override key omits the leading underscore of the built-in operator.
    op = getattr(flag_gems, "prelu_kernel_backward", flag_gems._prelu_kernel_backward)
    grad_input, grad_weight = op(grad_output, x, weight)
    assert grad_input.device == grad_weight.device == x.device
    utils.gems_assert_close(grad_input, ref_input, x.dtype)
    utils.gems_assert_close(grad_weight, ref_weight, x.dtype)


@pytest.mark.prelu_kernel_backward
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_prelu_kernel_backward(shape, dtype):
    # Test with scalar weight
    grad_output = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.tensor([0.25], dtype=dtype, device=flag_gems.device)

    _check_prelu_kernel_backward(grad_output, x, weight)


@pytest.mark.prelu_kernel_backward
@pytest.mark.parametrize("shape", [(2, 3, 4), (4, 8, 16)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_prelu_kernel_backward_per_channel(shape, dtype):
    # Test with per-channel weight (C channels matching last dimension)
    C = shape[-1]
    grad_output = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(C, dtype=dtype, device=flag_gems.device)

    _check_prelu_kernel_backward(grad_output, x, weight)
