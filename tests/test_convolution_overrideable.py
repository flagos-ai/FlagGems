import importlib

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# (input_shape, weight_shape, groups) — channels chosen >= 16 to satisfy the
# tl.dot K >= 16 constraint of the underlying im2col kernel.
CONV_SHAPES = [
    ((1, 16, 8, 8), (6, 16, 3, 3), 1),
    ((2, 16, 9, 9), (4, 16, 3, 3), 1),
    ((4, 32, 8, 8), (16, 32, 2, 2), 1),
    ((2, 32, 10, 10), (8, 16, 3, 3), 2),
]


PADDINGS = [0, 1]


STRIDES = [1, 2]


def _reference_convolution(
    inp, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    # convolution_overrideable is a dispatch-only stub with no native CUDA
    # kernel, so the reference uses the fully-general aten::convolution.
    return torch.ops.aten.convolution(
        inp,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    )


@pytest.mark.convolution_overrideable
@pytest.mark.parametrize("shape, kernel, groups", CONV_SHAPES)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_convolution_overrideable(shape, kernel, groups, stride, padding, bias, dtype):
    torch.backends.cudnn.allow_tf32 = False
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    if bias:
        bias_tensor = torch.randn([kernel[0]], dtype=dtype, device=flag_gems.device)
    else:
        bias_tensor = None

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias_tensor, True) if bias else None

    dilation = [1, 1]
    output_padding = [0, 0]
    transposed = False

    ref_out = _reference_convolution(
        ref_inp,
        ref_weight,
        ref_bias,
        [stride, stride],
        [padding, padding],
        dilation,
        transposed,
        output_padding,
        groups,
    ).to(dtype)

    res_out = flag_gems.convolution_overrideable(
        inp,
        weight,
        bias_tensor,
        [stride, stride],
        [padding, padding],
        dilation,
        transposed,
        output_padding,
        groups,
    )

    # Scale tolerance by the contraction size (in_channels/group * kH * kW).
    reduce_dim = max((kernel[1]) * kernel[2] * kernel[3], 1)
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=reduce_dim)


@pytest.mark.convolution_overrideable
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_convolution_overrideable_transposed(dtype):
    torch.backends.cudnn.allow_tf32 = False
    inp = torch.randn((2, 16, 8, 8), dtype=dtype, device=flag_gems.device)
    # transposed weight layout: (in_channels, out_channels/groups, kH, kW)
    weight = torch.randn((16, 6, 3, 3), dtype=dtype, device=flag_gems.device)
    bias_tensor = torch.randn([6], dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias_tensor, True)

    ref_out = _reference_convolution(
        ref_inp,
        ref_weight,
        ref_bias,
        [1, 1],
        [1, 1],
        [1, 1],
        True,
        [0, 0],
        1,
    ).to(dtype)

    res_out = flag_gems.convolution_overrideable(
        inp,
        weight,
        bias_tensor,
        [1, 1],
        [1, 1],
        [1, 1],
        True,
        [0, 0],
        1,
    )

    # Transposed weight layout is (in_channels, out_channels/groups, kH, kW), so
    # each output element accumulates over in_channels * kH * kW terms (groups=1
    # here). Size the tolerance off that reduction extent, matching the
    # conv_transpose2d accuracy test; the previous value used out_channels and
    # under-counted the reduction, making the bf16 case flaky by ~1 ULP.
    reduce_dim = max(weight.shape[0] * weight.shape[2] * weight.shape[3], 1)
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=reduce_dim)


@pytest.mark.convolution_overrideable_out
@pytest.mark.parametrize("shape, kernel, groups", CONV_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_convolution_overrideable_out(shape, kernel, groups, dtype):
    torch.backends.cudnn.allow_tf32 = False
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    bias_tensor = torch.randn([kernel[0]], dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias_tensor, True)

    ref_out = _reference_convolution(
        ref_inp,
        ref_weight,
        ref_bias,
        [1, 1],
        [1, 1],
        [1, 1],
        False,
        [0, 0],
        groups,
    ).to(dtype)

    out = torch.empty_like(ref_out.to(flag_gems.device))
    pointer = out.data_ptr()
    res_out = flag_gems.convolution_overrideable_out(
        inp,
        weight,
        bias_tensor,
        [1, 1],
        [1, 1],
        [1, 1],
        False,
        [0, 0],
        groups,
        out=out,
    )

    reduce_dim = max((kernel[1]) * kernel[2] * kernel[3], 1)
    assert res_out is out
    assert out.data_ptr() == pointer
    assert out.device == inp.device
    assert out.dtype == dtype
    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=reduce_dim)


@pytest.mark.convolution_overrideable
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend row-kernel regression"
)
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_convolution_overrideable_grouped_strided(transposed, dtype):
    # Both operands and the bias have nontrivial strides. Each group has three
    # input channels, so the final reduction tile has an inactive lane.
    inp = torch.randn(1, 6, 5, 14, device=flag_gems.device, dtype=dtype)[..., ::2]
    channels = (6, 2) if transposed else (4, 3)
    weight = torch.randn(*channels, 3, 2, device=inp.device, dtype=dtype).transpose(
        -1, -2
    )
    bias = torch.randn(8, device=inp.device, dtype=dtype)[::2]
    args = ([2, 2], [2, 2], [2, 2], transposed, [1, 0] if transposed else [0, 0], 2)
    reference = torch.ops.aten.convolution(
        inp.cpu().double(), weight.cpu().double(), bias.cpu().double(), *args
    ).to(dtype)
    actual = flag_gems.convolution_overrideable(inp, weight, bias, *args)
    utils.gems_assert_close(actual.cpu(), reference, dtype, reduce_dim=18)


@pytest.mark.convolution_overrideable
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend strided Cube regression"
)
@pytest.mark.parametrize(
    "channels,out_channels,padding",
    [(32, 24, 0), (32, 24, 1), (16, 17, 1), (16, 32, 1)],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("with_bias", [False, True])
def test_convolution_overrideable_strided_cube(
    channels, out_channels, padding, dtype, with_bias
):
    # Non-aligned spatial and channel tails exercise masks in the Cube path.
    inp = torch.randn(2, channels, 17, 25, device=flag_gems.device, dtype=dtype)
    weight = torch.randn(out_channels, channels, 3, 3, device=inp.device, dtype=dtype)
    bias = (
        torch.randn(2 * out_channels, device=inp.device, dtype=dtype)[::2]
        if with_bias
        else None
    )
    args = ([2, 2], [padding, padding], [1, 1], False, [0, 0], 1)
    reference = _reference_convolution(
        inp.cpu().double(),
        weight.cpu().double(),
        bias.cpu().double() if with_bias else None,
        *args,
    ).to(dtype)
    actual = flag_gems.convolution_overrideable(inp, weight, bias, *args)
    assert actual.is_contiguous()
    utils.gems_assert_close(actual, reference, dtype, reduce_dim=channels * 3 * 3)


@pytest.mark.convolution_overrideable
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend launch grid regression"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("channels", [6, 33])
def test_convolution_overrideable_split_launch(dtype, channels, monkeypatch):
    backend = importlib.import_module(flag_gems.convolution_overrideable.__module__)
    monkeypatch.setattr(backend, "_MAX_CORE_DIM", 3)
    # Noncontiguous weights force the row path, including wide multi-tile reductions.
    inp = torch.randn(
        (2, channels, 385, 7), dtype=dtype, device=flag_gems.device
    ).transpose(-2, -1)
    weight = torch.randn(
        (4, channels, 3, 3), dtype=dtype, device=flag_gems.device
    ).transpose(-2, -1)
    bias = torch.randn(4, dtype=dtype, device=flag_gems.device)
    params = ([1, 1], [1, 1], [1, 1], False, [0, 0], 1)
    expected = _reference_convolution(
        utils.to_reference(inp, True),
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
        *params,
    ).to(dtype)
    actual = flag_gems.convolution_overrideable(inp, weight, bias, *params)
    utils.gems_assert_close(actual, expected, dtype, reduce_dim=channels * 9)


@pytest.mark.convolution_overrideable
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend short halo regression"
)
@pytest.mark.parametrize(
    "shape,out_channels",
    [((2, 16, 16, 32), 24), ((2, 32, 24, 24), 32), ((2, 16, 32, 16), 17)],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_convolution_overrideable_small_halo(shape, out_channels, dtype):
    inp = torch.randn(shape, device=flag_gems.device, dtype=dtype)
    channels = shape[1]
    weight = torch.randn(out_channels, channels, 3, 3, device=inp.device, dtype=dtype)
    args = ([1, 1], [1, 1], [1, 1], False, [0, 0], 1)
    reference = _reference_convolution(
        inp.cpu().double(), weight.cpu().double(), None, *args
    ).to(dtype)
    actual = flag_gems.convolution_overrideable(inp, weight, None, *args)
    assert actual.is_contiguous()
    utils.gems_assert_close(actual, reference, dtype, reduce_dim=channels * 3 * 3)


@pytest.mark.convolution_overrideable
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend stride-two regression",
)
@pytest.mark.parametrize(
    "shape", [(16, 32, 16, 32), (16, 32, 24, 24), (32, 32, 24, 32)]
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_convolution_overrideable_stride2(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn((24, 32, 3, 3), dtype=dtype, device=inp.device)
    params = ([2, 2], [1, 1], [1, 1], False, [0, 0], 1)
    expected = _reference_convolution(
        inp.cpu().double(), weight.cpu().double(), None, *params
    ).to(dtype)
    actual = flag_gems.convolution_overrideable(inp, weight, None, *params)
    assert actual.is_contiguous()
    utils.gems_assert_close(actual, expected, dtype, reduce_dim=32 * 9)
