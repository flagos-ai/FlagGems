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
from flag_gems.ops.mse_loss_backward import mse_loss_backward as generic_backward

from . import accuracy_utils as utils


@pytest.mark.mse_loss_backward
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_mse_loss_backward(shape, dtype, reduction):
    if flag_gems.vendor_name == "metax":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    grad_output = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_grad_output = utils.to_reference(grad_output)
    ref_inp = utils.to_reference(inp)
    ref_target = utils.to_reference(target)

    ref_out = torch.ops.aten.mse_loss_backward(
        ref_grad_output, ref_inp, ref_target, reduction
    )
    res_out = flag_gems.mse_loss_backward(grad_output, inp, target, reduction)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.mse_loss_backward
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(4,), (2, 3), (1025,)])
@pytest.mark.parametrize("implementation", ["generic", "public"])
def test_mse_loss_backward_scalar_grad(shape, dtype, reduction, implementation):
    if flag_gems.vendor_name == "enflame" and reduction == 0:
        pytest.skip(
            "aten::mse_loss_backward aborts (SIGABRT) on the GCU device "
            "reference for reduction=0 with a 0-dim scalar grad_output; "
            "the FlagGems kernel passes these cases under --ref cpu"
        )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = torch.randn_like(inp)
    # A scalar view with known adjacent values exposes incorrect offset loads
    # deterministically, without relying on unallocated device memory.
    storage = torch.tensor([1.0, 7.0, 11.0, 13.0], dtype=dtype, device=flag_gems.device)
    grad_output = storage[0].reshape(())
    ref_out = torch.ops.aten.mse_loss_backward(
        utils.to_reference(grad_output),
        utils.to_reference(inp),
        utils.to_reference(target),
        reduction,
    )
    if implementation == "generic":
        res_out = generic_backward(grad_output, inp, target, reduction)
    else:
        res_out = flag_gems.mse_loss_backward(grad_output, inp, target, reduction)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.mse_loss_backward
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "case",
    [
        "1d_strided_self",
        "1d_slice_step2",
        "size1_outer_strided",
        "1d_expanded_self",
        "1d_expanded_target",
        "1d_strided_grad",
        "1d_expanded_grad",
        "2d_transposed",
        "4d_channels_last",
        "neg_stride_flip",
    ],
)
@pytest.mark.parametrize("implementation", ["generic", "public"])
def test_mse_loss_backward_non_contiguous(case, dtype, reduction, implementation):
    torch.manual_seed(0)
    dev = flag_gems.device

    if case == "1d_strided_self":
        inp = torch.randn((16, 4), dtype=dtype, device=dev)[:, 0]
        target = torch.randn((16,), dtype=dtype, device=dev)
        grad_output = torch.tensor(1.0, dtype=dtype, device=dev)
    elif case == "1d_slice_step2":
        inp = torch.randn((32,), dtype=dtype, device=dev)[::2]
        target = torch.randn((32,), dtype=dtype, device=dev)[1::2]
        grad_output = torch.tensor(1.5, dtype=dtype, device=dev)
    elif case == "size1_outer_strided":
        inp = torch.randn((1, 16), dtype=dtype, device=dev)[:, ::2]
        target = torch.randn((1, 8), dtype=dtype, device=dev)
        grad_output = torch.tensor(1.0, dtype=dtype, device=dev)
    elif case == "1d_expanded_self":
        inp = torch.tensor([1.0], dtype=dtype, device=dev).expand(64)
        target = torch.randn((64,), dtype=dtype, device=dev)
        grad_output = torch.tensor(1.0, dtype=dtype, device=dev)
    elif case == "1d_expanded_target":
        inp = torch.randn((64,), dtype=dtype, device=dev)
        target = torch.tensor([0.5], dtype=dtype, device=dev).expand(64)
        grad_output = torch.tensor(1.0, dtype=dtype, device=dev)
    elif case == "1d_strided_grad":
        inp = torch.randn((16,), dtype=dtype, device=dev)
        target = torch.randn((16,), dtype=dtype, device=dev)
        grad_output = torch.randn((16, 4), dtype=dtype, device=dev)[:, 0]
    elif case == "1d_expanded_grad":
        inp = torch.randn((64,), dtype=dtype, device=dev)
        target = torch.randn((64,), dtype=dtype, device=dev)
        grad_output = torch.tensor([2.0], dtype=dtype, device=dev).expand(64)
    elif case == "2d_transposed":
        inp = torch.randn((12, 8), dtype=dtype, device=dev).t()
        target = torch.randn((8, 12), dtype=dtype, device=dev)
        grad_output = torch.randn((12, 8), dtype=dtype, device=dev).t()
    elif case == "4d_channels_last":
        inp = torch.randn((2, 3, 4, 5), dtype=dtype, device=dev).to(
            memory_format=torch.channels_last
        )
        target = torch.randn((2, 3, 4, 5), dtype=dtype, device=dev).to(
            memory_format=torch.channels_last
        )
        grad_output = torch.randn((2, 3, 4, 5), dtype=dtype, device=dev)
    elif case == "neg_stride_flip":
        inp = torch.randn((16,), dtype=dtype, device=dev).flip(0)
        target = torch.randn((16,), dtype=dtype, device=dev)
        grad_output = torch.tensor(1.0, dtype=dtype, device=dev)
    else:
        raise ValueError(f"Unknown case: {case}")

    if flag_gems.vendor_name == "enflame" and reduction == 0 and grad_output.ndim == 0:
        pytest.skip("GCU device reference aborts on 0-dim grad_output with reduction=0")

    ref_out = torch.ops.aten.mse_loss_backward(
        utils.to_reference(grad_output),
        utils.to_reference(inp),
        utils.to_reference(target),
        reduction,
    )
    if implementation == "generic":
        res_out = generic_backward(grad_output, inp, target, reduction)
    else:
        res_out = flag_gems.mse_loss_backward(grad_output, inp, target, reduction)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.mse_loss_backward
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "grad_shape,inp_shape,target_shape",
    [
        ((), (1, 8), (4, 8)),
        ((), (4, 8), (1, 8)),
        ((1, 8), (4, 8), (4, 8)),
        ((), (), ()),
    ],
)
def test_mse_loss_backward_broadcast_and_scalar(
    grad_shape, inp_shape, target_shape, dtype, reduction
):
    if flag_gems.vendor_name == "enflame" and reduction == 0 and len(grad_shape) == 0:
        pytest.skip("GCU device reference aborts on 0-dim grad_output with reduction=0")
    torch.manual_seed(0)
    dev = flag_gems.device
    grad_output = torch.randn(grad_shape, dtype=dtype, device=dev)
    inp = torch.randn(inp_shape, dtype=dtype, device=dev)
    target = torch.randn(target_shape, dtype=dtype, device=dev)

    ref_out = torch.ops.aten.mse_loss_backward(
        utils.to_reference(grad_output),
        utils.to_reference(inp),
        utils.to_reference(target),
        reduction,
    )
    res_out = generic_backward(grad_output, inp, target, reduction)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.mse_loss_backward
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(0,), (2, 0), (2, 0, 4)])
def test_mse_loss_backward_empty(shape, dtype, reduction):
    dev = flag_gems.device
    inp = torch.empty(shape, dtype=dtype, device=dev)
    target = torch.empty(shape, dtype=dtype, device=dev)
    grad_output = (
        torch.empty(shape, dtype=dtype, device=dev)
        if reduction == 0
        else torch.tensor(1.0, dtype=dtype, device=dev)
    )
    ref_out = torch.ops.aten.mse_loss_backward(
        utils.to_reference(grad_output),
        utils.to_reference(inp),
        utils.to_reference(target),
        reduction,
    )
    res_out = generic_backward(grad_output, inp, target, reduction)
    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    assert res_out.numel() == 0
