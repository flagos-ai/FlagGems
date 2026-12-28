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


@pytest.mark.ge
@pytest.mark.parametrize("offset", [0, 2**24])
def test_ge_sampler_threshold(offset, caplog):
    # #8301: the top-k mask broadcasts a single threshold over the vocabulary.
    # Above 2**24, rounding an odd threshold to fp32 changes the mask.
    values = torch.arange(offset, offset + 248320).view(1, -1)
    threshold = torch.tensor([[offset + 21 if offset else 20]])
    ref = torch.ge(values, threshold)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.ge)):
        out = flag_gems.ge(values.to(flag_gems.device), threshold.to(flag_gems.device))
    assert f"{utils.gems_log_prefix(flag_gems.ge)} GE" in caplog.text
    torch.testing.assert_close(out.cpu(), ref)


@pytest.mark.ge
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ge(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.ge(ref_inp1, ref_inp2)
    res_out = flag_gems.ge(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ge
@pytest.mark.ge_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(0,), (7, 9), (3, 4, 5)])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("operand", ["tensor", "broadcast", "scalar"])
def test_ge_native_nondifferentiability(dtype, shape, strided, operand):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if strided and len(shape) > 1:
        inp1 = inp1.transpose(0, -1)
    inp1.requires_grad_()
    if operand == "scalar":
        inp2 = 0.5
    else:
        other_shape = inp1.shape if operand == "tensor" else inp1.shape[-1:]
        inp2 = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
        inp2.requires_grad_()
    weights = torch.randn_like(inp1)

    def run(fn, x, other, weight):
        out = fn(x, other)
        assert out.dtype == torch.bool
        assert not out.requires_grad
        assert out.grad_fn is None
        # Only the downstream weights participate in autograd.
        inputs = (x, other) if isinstance(other, torch.Tensor) else (x,)
        weight = weight.detach().requires_grad_()
        grads = torch.autograd.grad(
            (out.to(dtype) * weight).sum(), (*inputs, weight), allow_unused=True
        )
        assert all(grad is None for grad in grads[:-1])
        return out, grads[-1]

    ref, ref_grad = run(
        torch.ge,
        utils.to_reference(inp1),
        utils.to_reference(inp2) if isinstance(inp2, torch.Tensor) else inp2,
        utils.to_reference(weights),
    )
    out, grad = run(flag_gems.ge, inp1, inp2, weights)
    utils.gems_assert_equal(out, ref)
    utils.gems_assert_close(grad, ref_grad, dtype)
    utils.gems_assert_close(grad, utils.to_reference(out.to(dtype)), dtype)


@pytest.mark.ge
@pytest.mark.ge_scalar
@pytest.mark.ge_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ge_scalar_rounding_no_grad(dtype):
    x = torch.tensor([1.0], device=flag_gems.device, dtype=dtype, requires_grad=True)
    threshold = 1.0001
    # Use CPU ATen for the wrapped-scalar contract; device eager can compare
    # the threshold before rounding it to the tensor dtype.
    ref = torch.ge(x.detach().cpu(), threshold)
    for fn in (flag_gems.ge, flag_gems.ge_scalar):
        out = fn(x, threshold)
        assert out.device == x.device
        utils.gems_assert_equal(out.cpu(), ref)
        assert out.grad_fn is None and not out.requires_grad


@pytest.mark.ge
@pytest.mark.ge_scalar
def test_ge_wrapped_integer_scalar():
    x = torch.tensor([-2, -1, 0], device=flag_gems.device, dtype=torch.int8)
    ref = torch.ge(x.cpu(), 255)
    for fn in (flag_gems.ge, flag_gems.ge_scalar):
        utils.gems_assert_equal(fn(x, 255), ref)


@pytest.mark.ge_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ge_scalar(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = 0
    ref_inp1 = utils.to_reference(inp1)

    ref_out = torch.ge(ref_inp1, inp2)
    res_out = flag_gems.ge_scalar(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


def _require_fp64_storage():
    # Some XPU runtimes narrow doubles on transfer, before any comparison.
    # Probe the actual round trip so a capable runtime still runs the test.
    if flag_gems.vendor_name == "mthreads":
        pytest.skip("MThreads does not implement FP64 storage arithmetic")
    if flag_gems.vendor_name == "kunlunxin" and not utils.fp64_is_supported:
        probe = torch.tensor([16777216, 16777217], dtype=torch.float64)
        restored = probe.to(flag_gems.device).cpu()
        if restored.dtype == torch.float32 or restored[0] == restored[1]:
            pytest.skip("XPU cannot preserve adjacent FP64 values on transfer")


@pytest.mark.ne
@pytest.mark.gt
@pytest.mark.ge
@pytest.mark.lt
@pytest.mark.le
@pytest.mark.parametrize("dtype", [torch.int64, torch.float64])
def test_comparisons_preserve_wide_values(dtype):
    if dtype == torch.float64:
        _require_fp64_storage()
    ref_a = torch.tensor([16777217, 16777218, -16777217], dtype=dtype)
    ref_b = torch.tensor([16777216, 16777218, -16777216], dtype=dtype)
    a, b = ref_a.to(flag_gems.device), ref_b.to(flag_gems.device)
    for name in ["ne", "gt", "ge", "lt", "le"]:
        expected = getattr(torch, name)(ref_a, ref_b)
        utils.gems_assert_equal(getattr(flag_gems, name)(a, b), expected)


@pytest.mark.ne
@pytest.mark.gt
@pytest.mark.ge
@pytest.mark.lt
@pytest.mark.le
@pytest.mark.parametrize("name", ["ne", "gt", "ge", "lt", "le"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_comparison_broadcast_order(name, dtype):
    if dtype == torch.float64:
        _require_fp64_storage()
    # Include adjacent representable values, signed zeros and unordered pairs.
    values = torch.tensor(
        [
            float("-inf"),
            -2.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            1.0 + torch.finfo(dtype).eps,
            float("inf"),
            float("nan"),
        ],
        dtype=dtype,
    )
    expected = getattr(torch, name)(values[:, None], values[None, :])
    x = values.to(flag_gems.device)
    actual = getattr(flag_gems, name)(x[:, None], x[None, :])
    utils.gems_assert_equal(actual, expected)


@pytest.mark.ge
@pytest.mark.parametrize(
    "dtype", [torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.int64]
)
@pytest.mark.parametrize("neg", [False, True])
def test_ascend_fp64_tensor_comparisons_special_values(dtype, neg):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend FP64 tensor comparison uses integer bit keys")
    ref_a = (
        torch.tensor(
            [
                float("nan"),
                float("-inf"),
                -0.0,
                0.0,
                2.0**-149,
                -1,
                16777217,
                float("inf"),
            ],
            dtype=torch.float64,
        )
        .view(2, 4)
        .t()
    )
    ref_b = torch.tensor(
        [[16777216, 0]] if dtype == torch.int64 else [[2.0**-149, -0.0]], dtype=dtype
    )
    a, b = ref_a.to(flag_gems.device), ref_b.to(flag_gems.device)
    if neg:
        a = a._neg_view()
        ref_a = ref_a.neg()
    for name in ("ne", "gt", "ge", "lt", "le"):
        expected = getattr(torch, name)(ref_a, ref_b)
        actual = getattr(flag_gems, name)(a, b)
        utils.gems_assert_equal(actual, expected)


@pytest.mark.ge
@pytest.mark.ne
@pytest.mark.div_mode
@pytest.mark.parametrize("weak_zero_dim", [False, True])
def test_comparison_common_dtype_differs_from_arithmetic_opmath(weak_zero_dim):
    if weak_zero_dim:
        if flag_gems.vendor_name == "mthreads":
            pytest.skip("MThreads does not implement FP64 storage arithmetic")
        a = torch.tensor([1.0], dtype=torch.float16)
        b = torch.tensor(1.0001, dtype=torch.float64)
    else:
        a = torch.tensor([65504.0], dtype=torch.float16)
        b = torch.tensor([65505], dtype=torch.int64)
    x, y = a.to(flag_gems.device), b.to(flag_gems.device)
    for name in ["ne", "gt", "ge", "lt", "le"]:
        expected = getattr(torch, name)(a, b)
        actual = getattr(flag_gems, name)(x, y)
        utils.gems_assert_equal(actual, expected)
    for mode in [None, "trunc", "floor"]:
        expected = torch.div(a, b, rounding_mode=mode)
        actual = flag_gems.div_mode(x, y, rounding_mode=mode)
        if mode is None:
            utils.gems_assert_close(actual, expected, expected.dtype)
        else:
            # Both inputs yield integral results after rounding.
            utils.gems_assert_equal(actual, expected)
    expected = torch.fmod(a, b)
    utils.gems_assert_close(flag_gems.fmod_tensor(x, y), expected, expected.dtype)
