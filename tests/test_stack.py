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


@pytest.mark.stack
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("shape", [(8, 8), (5, 13)])
def test_stack_bool(shape, dim, caplog):
    mask = torch.arange(shape[0] * shape[1]).reshape(shape) % 3 == 0
    inputs = [mask.to(flag_gems.device), (~mask).to(flag_gems.device)]
    expected = torch.stack([mask, ~mask], dim)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.stack)):
        result = flag_gems.stack(inputs, dim)
    assert f"{utils.gems_log_prefix(flag_gems.stack)} STACK" in caplog.text
    assert result.device == inputs[0].device
    assert result.dtype == torch.bool
    assert torch.equal(result.cpu(), expected)


@pytest.mark.stack
@pytest.mark.parametrize("dtype", [torch.bool, torch.int64, torch.float32])
@pytest.mark.parametrize("dim", [0, -1])
def test_stack_scalars(dtype, dim, caplog):
    values = torch.arange(4).to(dtype)
    inputs = [value.to(flag_gems.device) for value in values]
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.stack)):
        result = flag_gems.stack(inputs, dim)
    assert f"{utils.gems_log_prefix(flag_gems.stack)} STACK" in caplog.text
    assert result.device == inputs[0].device
    assert result.dtype == dtype
    assert torch.equal(result.cpu(), values)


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
