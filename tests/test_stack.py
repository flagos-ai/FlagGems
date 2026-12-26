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

if flag_gems.vendor_name == "cambricon":
    CAMBRICON_STACK_SHAPES = [
        [
            (8, 8, 128),
            (8, 8, 128),
            (8, 8, 128),
        ],
        [
            (32, 64, 128, 8),
            (32, 64, 128, 8),
            (32, 64, 128, 8),
            (32, 64, 128, 8),
        ],
    ]

    STACK_SHAPES_TEST = utils.STACK_SHAPES + CAMBRICON_STACK_SHAPES
else:
    STACK_SHAPES_TEST = utils.STACK_SHAPES


def _private_stack_reference(inputs, dim):
    # The installed Ascend host's internal CPU _stack traps with SIGILL.
    # Public CPU stack is checked against native NPU _stack on this contract.
    if flag_gems.vendor_name == "ascend" and utils.TO_CPU:
        return torch.stack(inputs, dim)
    return torch._stack(inputs, dim)


@pytest.mark.stack
@pytest.mark.parametrize("shape", STACK_SHAPES_TEST)
@pytest.mark.parametrize("dim", utils.STACK_DIM_LIST)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.INT_DTYPES)
def test_stack(shape, dim, dtype):
    if dtype in utils.FLOAT_DTYPES:
        inp = [torch.randn(s, dtype=dtype, device=flag_gems.device) for s in shape]
    else:
        inp = [
            torch.randint(low=0, high=0x7FFF, size=s, dtype=dtype, device="cpu").to(
                flag_gems.device
            )
            for s in shape
        ]

    ref_inp = [utils.to_reference(_) for _ in inp]
    ref_out = torch.stack(ref_inp, dim)

    res_out = flag_gems.stack(inp, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.underscore_stack
@pytest.mark.parametrize("shape", utils.STACK_SHAPES)
@pytest.mark.parametrize("dim", utils.STACK_DIM_LIST)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.INT_DTYPES)
def test__stack(shape, dim, dtype):
    if dtype in utils.FLOAT_DTYPES:
        inp = [torch.randn(s, dtype=dtype, device=flag_gems.device) for s in shape]
    else:
        inp = [
            torch.randint(low=0, high=0x7FFF, size=s, dtype=dtype, device="cpu").to(
                flag_gems.device
            )
            for s in shape
        ]

    ref_inp = [utils.to_reference(_) for _ in inp]
    ref_out = _private_stack_reference(ref_inp, dim)

    expected_device, expected_dtype = inp[0].device, inp[0].dtype
    expected_shape = list(inp[0].shape)
    expected_shape.insert(dim if dim >= 0 else dim + len(expected_shape) + 1, len(inp))
    before = [
        (x.device, x.dtype, tuple(x.shape), x.stride(), x.data_ptr(), x.is_conj())
        for x in inp
    ]
    input_bytes = [
        x.cpu().contiguous().reshape(-1).view(torch.uint8).clone() for x in inp
    ]
    res_out = flag_gems._stack(inp, dim)
    assert isinstance(res_out, torch.Tensor)
    assert res_out.device == expected_device and res_out.dtype == expected_dtype
    assert tuple(res_out.shape) == tuple(expected_shape)
    if res_out.numel():
        assert res_out.data_ptr() not in {x[4] for x in before}
    for value, metadata, saved in zip(inp, before, input_bytes):
        assert (
            value.device,
            value.dtype,
            tuple(value.shape),
            value.stride(),
            value.data_ptr(),
            value.is_conj(),
        ) == metadata
        assert torch.equal(
            value.cpu().contiguous().reshape(-1).view(torch.uint8), saved
        )

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.underscore_stack
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test__stack_dim_out_of_range(dtype):
    inp = [torch.randn(3, 4, dtype=dtype, device=flag_gems.device) for _ in range(2)]
    with pytest.raises(IndexError):
        flag_gems._stack(inp, 4)


@pytest.mark.underscore_stack
@pytest.mark.parametrize("shape", utils.STACK_SHAPES)
@pytest.mark.parametrize("dim", utils.STACK_DIM_LIST)
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test__stack_complex(shape, dim, dtype):
    if (
        flag_gems.vendor_name == "ascend"
        and not utils.TO_CPU
        and dtype == torch.complex32
    ):
        pytest.skip("Ascend native private stack does not support complex32")
    if flag_gems.vendor_name == "ascend":
        inp = [
            torch.randn(s, dtype=dtype, device="cpu").to(flag_gems.device)
            for s in shape
        ]
    else:
        inp = [torch.randn(s, dtype=dtype, device=flag_gems.device) for s in shape]

    ref_inp = [utils.to_reference(_) for _ in inp]
    ref_out = _private_stack_reference(ref_inp, dim)

    expected_device, expected_dtype = inp[0].device, inp[0].dtype
    expected_shape = list(inp[0].shape)
    expected_shape.insert(dim if dim >= 0 else dim + len(expected_shape) + 1, len(inp))
    before = [
        (x.device, x.dtype, tuple(x.shape), x.stride(), x.data_ptr(), x.is_conj())
        for x in inp
    ]
    input_bytes = [
        x.cpu().contiguous().reshape(-1).view(torch.uint8).clone() for x in inp
    ]
    res_out = flag_gems._stack(inp, dim)
    assert isinstance(res_out, torch.Tensor)
    assert res_out.device == expected_device and res_out.dtype == expected_dtype
    assert tuple(res_out.shape) == tuple(expected_shape)
    if res_out.numel():
        assert res_out.data_ptr() not in {x[4] for x in before}
    for value, metadata, saved in zip(inp, before, input_bytes):
        assert (
            value.device,
            value.dtype,
            tuple(value.shape),
            value.stride(),
            value.data_ptr(),
            value.is_conj(),
        ) == metadata
        assert torch.equal(
            value.cpu().contiguous().reshape(-1).view(torch.uint8), saved
        )

    comparison_dtype = torch.complex64 if dtype == torch.complex32 else dtype
    assert torch.equal(
        res_out.cpu().to(comparison_dtype), ref_out.cpu().to(comparison_dtype)
    )


@pytest.mark.underscore_stack
def test__stack_dim_out_of_range_single_input():
    # With a single tensor the per-entry loop never runs; an out-of-range dim
    # must still be rejected (matches ATen).
    inp = [torch.randn(3, 4, dtype=torch.float32, device=flag_gems.device)]
    with pytest.raises(IndexError):
        flag_gems._stack(inp, 4)


@pytest.mark.underscore_stack
@pytest.mark.parametrize("shape", utils.STACK_SHAPES)
@pytest.mark.parametrize("dim", utils.STACK_DIM_LIST)
def test__stack_zero_sized(shape, dim):
    # ``shape`` is a list of per-tensor shapes; make the trailing dimension
    # zero so the output has zero volume while strides stay non-zero.
    zero_shape = list(shape[0])
    zero_shape[-1] = 0
    inp = [
        torch.empty(zero_shape, dtype=torch.float32, device=flag_gems.device)
        for _ in range(3)
    ]

    ref_inp = [utils.to_reference(_) for _ in inp]
    ref_out = _private_stack_reference(ref_inp, dim)

    expected_device, expected_dtype = inp[0].device, inp[0].dtype
    expected_shape = list(inp[0].shape)
    expected_shape.insert(dim if dim >= 0 else dim + len(expected_shape) + 1, len(inp))
    before = [
        (x.device, x.dtype, tuple(x.shape), x.stride(), x.data_ptr(), x.is_conj())
        for x in inp
    ]
    input_bytes = [
        x.cpu().contiguous().reshape(-1).view(torch.uint8).clone() for x in inp
    ]
    res_out = flag_gems._stack(inp, dim)
    assert isinstance(res_out, torch.Tensor)
    assert res_out.device == expected_device and res_out.dtype == expected_dtype
    assert tuple(res_out.shape) == tuple(expected_shape)
    if res_out.numel():
        assert res_out.data_ptr() not in {x[4] for x in before}
    for value, metadata, saved in zip(inp, before, input_bytes):
        assert (
            value.device,
            value.dtype,
            tuple(value.shape),
            value.stride(),
            value.data_ptr(),
            value.is_conj(),
        ) == metadata
        assert torch.equal(
            value.cpu().contiguous().reshape(-1).view(torch.uint8), saved
        )

    assert res_out.shape == ref_out.shape
    assert res_out.numel() == 0


@pytest.mark.stack
@pytest.mark.parametrize("dim", [0, -1])
def test_stack_backward_scalar_and_duplicate_input(dim):
    a = torch.tensor(
        1.5, dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    b = torch.tensor(
        -2.5, dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    ref_a = a.detach().cpu().requires_grad_()
    ref_b = b.detach().cpu().requires_grad_()

    res_out = flag_gems.stack([a, b, a], dim=dim)
    ref_out = torch.stack([ref_a, ref_b, ref_a], dim=dim)
    utils.gems_assert_close(res_out, ref_out, torch.float32)

    grad = torch.tensor([2.0, -3.0, 5.0], dtype=torch.float32, device=flag_gems.device)
    res_ga, res_gb = torch.autograd.grad(res_out, (a, b), grad)
    ref_ga, ref_gb = torch.autograd.grad(ref_out, (ref_a, ref_b), grad.cpu())
    utils.gems_assert_close(res_ga, ref_ga, torch.float32)
    utils.gems_assert_close(res_gb, ref_gb, torch.float32)


@pytest.mark.stack
def test_stack_backward_noncontiguous_grad_and_double_backward():
    a = torch.randn(
        (3, 4), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    b = torch.randn(
        (3, 4), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    ref_a = a.detach().cpu().requires_grad_()
    ref_b = b.detach().cpu().requires_grad_()

    res_out = flag_gems.stack([a, b], dim=1)  # shape (3, 2, 4)
    ref_out = torch.stack([ref_a, ref_b], dim=1)

    # Non-contiguous transposed upstream gradient with requires_grad=True
    grad_base = torch.randn((4, 2, 3), dtype=torch.float32, device=flag_gems.device)
    grad = grad_base.transpose(0, 2).requires_grad_()
    assert not grad.is_contiguous() and grad.shape == res_out.shape
    ref_grad = grad.detach().cpu().requires_grad_()

    res_ga, res_gb = torch.autograd.grad(res_out, (a, b), grad, create_graph=True)
    ref_ga, ref_gb = torch.autograd.grad(
        ref_out, (ref_a, ref_b), ref_grad, create_graph=True
    )
    assert res_ga.requires_grad and res_gb.requires_grad
    utils.gems_assert_close(res_ga, ref_ga, torch.float32)
    utils.gems_assert_close(res_gb, ref_gb, torch.float32)

    (res_gg,) = torch.autograd.grad((res_ga * 2.0 + res_gb * 3.0).sum(), grad)
    (ref_gg,) = torch.autograd.grad((ref_ga * 2.0 + ref_gb * 3.0).sum(), ref_grad)
    utils.gems_assert_close(res_gg, ref_gg, torch.float32)
