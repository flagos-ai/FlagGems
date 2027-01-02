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


def _run_prelu_kernel_backward(grad_output, x, weight):
    # The override key omits the leading underscore of the built-in operator.
    op = getattr(flag_gems, "prelu_kernel_backward", flag_gems._prelu_kernel_backward)
    return op(grad_output, x, weight)


def _cpu_reference(*tensors):
    """Move reference inputs to CPU for the per-element aten oracle.

    Native ``aten._prelu_kernel_backward`` disagrees across backends for scalar
    and per-channel weights (Ascend returns a scalar-shaped ``grad_weight`` for
    a scalar weight, while XPU rejects per-channel weight). The CPU kernel
    returns the per-element ``grad_weight`` contract FlagGems implements.
    """
    return tuple(utils.to_reference(t).cpu() for t in tensors)


@pytest.mark.prelu_kernel_backward
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_prelu_kernel_backward(shape, dtype):
    # Test with scalar weight
    grad_output = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.tensor([0.25], dtype=dtype, device=flag_gems.device)

    ref_grad_output, ref_x, ref_weight = _cpu_reference(grad_output, x, weight)

    ref_out = torch.ops.aten._prelu_kernel_backward(ref_grad_output, ref_x, ref_weight)
    res_out = _run_prelu_kernel_backward(grad_output, x, weight)

    # Check both outputs
    utils.gems_assert_close(res_out[0], ref_out[0], dtype)
    utils.gems_assert_close(res_out[1], ref_out[1], dtype)


@pytest.mark.prelu_kernel_backward
@pytest.mark.parametrize("shape", [(2, 3, 4), (4, 8, 16)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_prelu_kernel_backward_per_channel(shape, dtype):
    # Test with per-channel weight (C channels matching last dimension)
    C = shape[-1]
    grad_output = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(C, dtype=dtype, device=flag_gems.device)

    ref_grad_output, ref_x, ref_weight = _cpu_reference(grad_output, x, weight)

    ref_out = torch.ops.aten._prelu_kernel_backward(ref_grad_output, ref_x, ref_weight)
    res_out = _run_prelu_kernel_backward(grad_output, x, weight)

    # Check both outputs
    utils.gems_assert_close(res_out[0], ref_out[0], dtype)
    utils.gems_assert_close(res_out[1], ref_out[1], dtype)


@pytest.mark.prelu_kernel_backward
@pytest.mark.parametrize("per_channel", [False, True])
def test_prelu_kernel_backward_special_values(per_channel):
    """Scalar and per-channel paths must agree on subnormals, infs and NaNs."""
    if flag_gems.vendor_name != "kunlunxin":
        pytest.skip("covers kunlunxin scalar/per-channel predicate")

    finfo = torch.finfo(torch.float32)
    min_subnormal = finfo.tiny * finfo.eps
    values = torch.tensor(
        [
            0.0,
            -0.0,
            min_subnormal,
            -min_subnormal,
            1.0,
            -1.0,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=torch.float32,
    )
    shape = (2, values.numel())
    x_cpu = torch.stack((values, values.flip([0])))
    grad_cpu = torch.full(shape, 1.5, dtype=torch.float32)
    if per_channel:
        weight_cpu = torch.full((shape[-1],), 0.5, dtype=torch.float32)
    else:
        weight_cpu = torch.tensor([0.25], dtype=torch.float32)

    x = x_cpu.to(flag_gems.device)
    grad_output = grad_cpu.to(flag_gems.device)
    weight = weight_cpu.to(flag_gems.device)

    ref_grad_output, ref_x, ref_weight = _cpu_reference(grad_output, x, weight)
    ref_out = torch.ops.aten._prelu_kernel_backward(ref_grad_output, ref_x, ref_weight)
    res_out = _run_prelu_kernel_backward(grad_output, x, weight)

    utils.gems_assert_close(res_out[0], ref_out[0], torch.float32, equal_nan=True)
    utils.gems_assert_close(res_out[1], ref_out[1], torch.float32, equal_nan=True)


@pytest.mark.prelu_kernel_backward
@pytest.mark.parametrize("per_channel", [False, True])
def test_prelu_kernel_backward_mixed_dtypes(per_channel):
    """Mixed dtype inputs must normalize to x.dtype like the generic op."""
    if flag_gems.vendor_name != "kunlunxin":
        pytest.skip("covers kunlunxin mixed-dtype normalization")

    shape = (4, 8)
    x = torch.randn(shape, dtype=torch.float16, device=flag_gems.device)
    grad_output = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    if per_channel:
        weight = torch.randn(shape[-1], dtype=torch.bfloat16, device=flag_gems.device)
    else:
        weight = torch.randn(1, dtype=torch.bfloat16, device=flag_gems.device)

    res_out = _run_prelu_kernel_backward(grad_output, x, weight)
    assert res_out[0].dtype == x.dtype
    assert res_out[1].dtype == x.dtype

    ref_grad_output, ref_x, ref_weight = _cpu_reference(
        grad_output.to(x.dtype), x, weight.to(x.dtype)
    )
    ref_out = torch.ops.aten._prelu_kernel_backward(ref_grad_output, ref_x, ref_weight)
    utils.gems_assert_close(res_out[0], ref_out[0], x.dtype)
    utils.gems_assert_close(res_out[1], ref_out[1], x.dtype)
