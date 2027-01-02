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


@pytest.mark.atanh_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_atanh_(shape, dtype):
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 1.8 - 0.9
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = ref_inp.atanh_()

    inp1 = inp.clone()
    res_out = flag_gems.atanh_(inp1)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp1, ref_inp, dtype)
    assert res_out is inp1


# ---------------------------------------------------------------------------
# Domain-matrix additions: value-range coverage ([-1,1], [0,1], [-1,0] and the
# out-of-domain edges beyond both bounds) crossed with shapes and dtypes.
# ---------------------------------------------------------------------------

ATANH_INPLACE_VALUE_RANGES = [
    "full_domain",
    "positive",
    "negative",
    "above_max",
    "below_min",
]


def _atanh__range_input(shape, dtype, range_name):
    """Build inputs for the atanh_ domain matrix: valid domain (-1, 1) plus the
    out-of-domain bands beyond both endpoints (ATen yields NaN there)."""
    if range_name == "full_domain":
        return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            -1.0, 1.0
        )
    if range_name == "positive":
        return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            0.0, 1.0
        )
    if range_name == "negative":
        return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            -1.0, 0.0
        )
    if range_name == "above_max":
        return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            1.5, 4.0
        )
    if range_name == "below_min":
        return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            -4.0, -1.5
        )
    raise ValueError(f"Unknown range_name: {range_name}")


@pytest.mark.atanh_
@pytest.mark.parametrize("range_name", ATANH_INPLACE_VALUE_RANGES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_atanh__range(shape, dtype, range_name):
    inp = _atanh__range_input(shape, dtype, range_name)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = ref_inp.atanh_()

    inp1 = inp.clone()
    res_out = flag_gems.atanh_(inp1)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(inp1, ref_inp, dtype, equal_nan=True)
    assert res_out is inp1


@pytest.mark.atanh_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_atanh__inplace_identity(shape, dtype):
    # In-place contract: the returned tensor is the input object itself.
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 1.8 - 0.9
    res_out = flag_gems.atanh_(inp)
    assert res_out is inp


@pytest.mark.atanh_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_atanh__special_values(dtype):
    # Param coverage type 5: zero (with sign preserved), nan and the infinities.
    values = torch.tensor(
        [0.0, -0.0, float("nan"), float("inf"), -float("inf")],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_values = utils.to_reference(values.clone(), True)

    ref_out = ref_values.atanh_()

    res_values = values.clone()
    res_out = flag_gems.atanh_(res_values)

    utils.gems_assert_close(res_out, ref_out.to(dtype), dtype, equal_nan=True)
    assert res_out is res_values


@pytest.mark.atanh_
@pytest.mark.parametrize("shape", utils.POINTWISE_NONCONTIG_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_atanh__noncontiguous(shape, dtype):
    # Param coverage type 5: non-contiguous inputs must produce the same
    # values as their contiguous copies. Shapes with any 1-sized dim give
    # a contiguous result ( stride-1 squeeze), and 0-dim has no stride at
    # all, so both are excluded from the shape list.
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 1.8 - 0.9
    noncontig = inp.repeat(2, *[1] * (inp.ndim - 1))[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.contiguous().clone(), True)

    ref_out = ref_inp.atanh_()
    res_out = flag_gems.atanh_(noncontig)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.atanh_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_atanh__zero_size(dtype):
    # Param coverage type 5: 0-size tensors must pass through unchanged.
    for shape in [(0,), (0, 3), (2, 0, 4)]:
        inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 1.8 - 0.9
        res_out = flag_gems.atanh_(inp)
        assert res_out.numel() == 0
        assert res_out.dtype == dtype


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_atanh__ascend_poles_and_signed_zero(dtype):
    one = torch.tensor(1.0, dtype=dtype)
    below = torch.nextafter(one, torch.zeros_like(one)).item()
    above = torch.nextafter(one, 2 * one).item()
    values = torch.tensor(
        [
            -float("inf"),
            -above,
            -1.0,
            -below,
            -1e-5,
            -0.0,
            0.0,
            1e-5,
            below,
            1.0,
            above,
            float("inf"),
            float("nan"),
        ],
        dtype=dtype,
    )
    integer_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    operand = values.view(integer_dtype).to(flag_gems.device).view(dtype)
    version = operand._version
    output = flag_gems.atanh_(operand)
    # CPU bit views keep both signs of zero across device transfers.
    expected = utils.to_reference(values, True).double().atanh().to(dtype)
    actual = operand.view(integer_dtype).cpu().view(dtype)
    assert output is operand and operand._version == version + 1
    utils.gems_assert_equal(actual.signbit()[5:7], expected.signbit()[5:7])
    utils.gems_assert_equal(actual.isposinf(), expected.isposinf())
    utils.gems_assert_equal(actual.isneginf(), expected.isneginf())
    utils.gems_assert_close(actual, expected, dtype, equal_nan=True)


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "layout", ["flat-tail", "transposed", "inner-stride", "channels-last"]
)
def test_atanh__ascend_dynamic_view(dtype, layout):
    if layout == "flat-tail":
        shape = (1027,)

        def view(tensor):
            return tensor[1:-1]

    elif layout == "transposed":
        shape = (33, 65)

        def view(tensor):
            return tensor[1:, 1:].transpose(0, 1)

    elif layout == "inner-stride":
        shape = (2, 3, 4, 5, 7, 19)

        def view(tensor):
            return tensor[:, :, 1:, :, :, 1::3]

    else:
        shape = (2, 7, 11, 13)

        def view(tensor):
            return tensor.permute(0, 3, 1, 2)

    expected_base = torch.rand(shape).to(dtype).mul_(1.5).sub_(0.75)
    unchanged = expected_base.clone()
    device_base = expected_base.to(flag_gems.device)
    expected = view(expected_base)
    expected.copy_(utils.to_reference(expected, True).double().atanh().to(dtype))
    operand = view(device_base)
    data_ptr, strides, version = operand.data_ptr(), operand.stride(), operand._version
    output = flag_gems.atanh_(operand)
    assert output is operand and operand.data_ptr() == data_ptr
    assert operand.stride() == strides and operand._version == version + 1
    actual = device_base.cpu()
    utils.gems_assert_close(actual, expected_base, dtype)
    outside = torch.ones_like(unchanged, dtype=torch.bool)
    view(outside).fill_(False)
    utils.gems_assert_equal(actual[outside], unchanged[outside])


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("offset", [0, 1])
def test_atanh__ascend_grid_stride(dtype, offset, caplog):
    # More than one wave of full tiles plus a non-vector-length tail.
    from flag_gems.utils.codegen_config_utils import get_codegen_config

    length = 3 * get_codegen_config().max_grid_size[0] * 8192 + 13
    base = torch.rand(length + offset + 1, dtype=dtype, device=flag_gems.device)
    base.mul_(1.5).sub_(0.75)
    original = base.cpu().clone()
    operand = base[offset:-1]
    expected = utils.to_reference(operand.clone(), True).atanh_()
    address, version = operand.data_ptr(), base._version
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.atanh_)):
        result = flag_gems.atanh_(A=operand)
    assert f"{utils.gems_log_prefix(flag_gems.atanh_)} ATANH_" in caplog.text
    assert result is operand and result.data_ptr() == address
    assert base._version == version + 1
    utils.gems_assert_close(result, expected, dtype)
    utils.gems_assert_equal(base[:offset], original[:offset])
    utils.gems_assert_equal(base[-1:], original[-1:])


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
def test_atanh__ascend_reject_overlapping_writes():
    base = torch.full((1, 5), 0.5, device=flag_gems.device)
    original = utils.to_reference(base.clone())
    version = base._version
    with pytest.raises(RuntimeError, match="single memory location"):
        flag_gems.atanh_(base.expand(3, 5))
    assert base._version == version
    utils.gems_assert_equal(base, original)


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_atanh__ascend_strided_launch_reuse(dtype):
    # Reuse the grid on a different stream with a new pointer and strides.
    for step, offset, length in [(3, 1, 497), (2, 0, 501), (4, 2, 509)]:
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            base = torch.rand(length * step, dtype=dtype, device=flag_gems.device)
            base.mul_(1.5).sub_(0.75)
            reference = utils.to_reference(base.clone(), True)
            reference[offset::step].atanh_()
            operand = base[offset::step]
            version = base._version
            result = flag_gems.atanh_(operand)
            assert result is operand and base._version == version + 1
            utils.gems_assert_close(base, reference, dtype)


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_atanh__ascend_crossover(dtype):
    from flag_gems.utils.codegen_config_utils import get_codegen_config

    length = 6144 * get_codegen_config().max_grid_size[0]
    values = torch.linspace(-0.1, 0.1, length, dtype=torch.float32).to(dtype)
    edge = torch.tensor(0.07 if dtype == torch.float32 else 1.0 / 64, dtype=dtype)
    neighbors = torch.stack(
        [torch.nextafter(edge, edge - 1), edge, torch.nextafter(edge, edge + 1)]
    )
    values[:6] = torch.cat((-neighbors, neighbors))
    operand = values.to(flag_gems.device)
    reference = utils.to_reference(operand.clone(), True).atanh_()
    version = operand._version
    result = flag_gems.atanh_(operand)
    assert result is operand and operand._version == version + 1
    utils.gems_assert_close(result, reference, dtype, atol=1e-7)


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
def test_atanh__ascend_strided_guards():
    base = torch.full((37,), 0.5, device=flag_gems.device, requires_grad=True)
    version = base._version
    with pytest.raises(RuntimeError, match="view of a leaf"):
        flag_gems.atanh_(base[1::2])
    with pytest.raises(RuntimeError, match="single memory location"):
        flag_gems.atanh_(base.detach()[:1].expand(19))
    assert base._version == version
    utils.gems_assert_equal(
        base.detach(), utils.to_reference(torch.full_like(base, 0.5))
    )


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
@pytest.mark.parametrize("delta", [-1, 0, 1])
@pytest.mark.parametrize("stride", [1, 3])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_atanh__ascend_wave_boundary(delta, stride, dtype):
    from flag_gems.utils.codegen_config_utils import get_codegen_config

    workers = get_codegen_config().max_grid_size[0]
    size = workers * (4608 if stride == 1 else 16) + delta
    base = torch.rand(size * stride + 2, device=flag_gems.device, dtype=dtype)
    base.mul_(1.5).sub_(0.75)
    reference = utils.to_reference(base.clone(), True)
    reference[1:-1:stride].atanh_()
    original = base.cpu().clone()
    operand = base[1:-1:stride]
    version = operand._version
    result = flag_gems.atanh_(operand)
    assert result is operand and base._version == version + 1
    utils.gems_assert_close(base, reference, base.dtype)
    untouched = torch.ones_like(original, dtype=torch.bool)
    untouched[1:-1:stride] = False
    utils.gems_assert_equal(base.cpu()[untouched], original[untouched])


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
@pytest.mark.parametrize("kind", ["split", "chunk", "no_grad", "inference"])
def test_atanh__reject_before_mutation(kind):
    root = torch.full((32,), 0.5, device=flag_gems.device, requires_grad=True)
    base = root.clone()
    if kind == "no_grad":
        with torch.no_grad():
            operand = base[1:]
        message = "no_grad"
    elif kind == "inference":
        with torch.inference_mode():
            base = root.clone()
        operand = base
        message = "inference tensor"
    else:
        operand = getattr(base, kind)(2)[0]
        message = "multiple views"
    expected = utils.to_reference(base.detach().clone())
    version = None if base.is_inference() else base._version
    with pytest.raises(RuntimeError, match=message):
        flag_gems.atanh_(operand)
    if version is not None:
        assert base._version == version
    utils.gems_assert_equal(base.detach(), expected)


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int32, torch.bool])
def test_atanh__reject_integer(dtype):
    x = torch.ones(19, dtype=dtype, device=flag_gems.device)
    original = utils.to_reference(x.clone())
    version = x._version
    with pytest.raises(RuntimeError, match="can't be cast"):
        flag_gems.atanh_(x)
    assert x._version == version
    utils.gems_assert_equal(x, original)


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("step", [1, 3])
def test_atanh__saved_values_and_negative_gradient(negative, step):
    root = torch.linspace(-0.8, 0.8, 3075, device=flag_gems.device).requires_grad_()
    base = root.clone()
    operand = base if step == 1 else base[1::step]
    if negative:
        operand = torch._neg_view(operand)
    ref = utils.to_reference(root.detach().clone()).requires_grad_()
    view = ref if step == 1 else ref[1::step]
    expected = torch.atanh(-view if negative else view)
    version = base._version
    result = flag_gems.atanh_(operand)
    assert result is operand and base._version == version + 1
    assert result.is_neg() == negative
    utils.gems_assert_close(result, expected, root.dtype)
    dout = torch._neg_view(torch.rand_like(base)[::step])
    expected_grad = torch.autograd.grad(expected, ref, utils.to_reference(dout))[0]
    actual_grad = torch.autograd.grad(result, root, dout)[0]
    utils.gems_assert_close(actual_grad, expected_grad, root.dtype)


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend atanh_ regression"
)
def test_atanh__saved_output_version():
    root = torch.linspace(-0.7, 0.7, 513, device=flag_gems.device).requires_grad_()
    result = flag_gems.atanh_(root.clone())
    with torch.no_grad():
        result.zero_()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(result, root, torch.ones_like(result))
