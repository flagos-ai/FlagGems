import importlib

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# conv_transpose3d test shapes: (input_shape, weight_shape)
# input: (N, in_channels, iD, iH, iW); weight: (in_channels, out_channels/groups, kD, kH, kW)
# A few small volumes keep the 3D transposed conv cheap while covering channel up/down mixes.
SHAPE_CONV_TRANSPOSE3D = [
    ((2, 4, 4, 5, 6), (4, 8, 3, 3, 3)),
    ((1, 8, 6, 6, 6), (8, 16, 3, 3, 3)),
    ((2, 16, 8, 8, 8), (16, 8, 2, 2, 2)),
]
# Cover both non-strided/strided and zero/nonzero padding paths.
STRIDES = [1, 2]
PADDINGS = [0, 1]


@pytest.mark.conv_transpose3d
@pytest.mark.parametrize("shape, kernel", SHAPE_CONV_TRANSPOSE3D)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_conv_transpose3d(shape, kernel, stride, padding, dtype):
    use_cpu_reference = (
        flag_gems.vendor_name == "mthreads"
        and stride == 2
        and shape == (2, 16, 8, 8, 8)
        and kernel == (16, 8, 2, 2, 2)
    )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=False)
    ref_inp = inp.cpu().double() if use_cpu_reference else utils.to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = (
        weight.cpu().double() if use_cpu_reference else utils.to_reference(weight, True)
    )

    ref_out = torch.nn.functional.conv_transpose3d(
        ref_inp, ref_weight, bias=None, stride=stride, padding=padding, dilation=1
    )
    res_out = flag_gems.conv_transpose3d(
        inp, weight, bias=None, stride=stride, padding=padding, dilation=1
    )

    if use_cpu_reference:
        assert res_out.device == inp.device
    in_channels = kernel[0]
    out_channels = kernel[1]
    kernel_volume = kernel[2] * kernel[3] * kernel[4]
    utils.gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel_volume * max(in_channels, out_channels),
    )


@pytest.mark.conv_transpose3d
@pytest.mark.parametrize("shape, kernel", SHAPE_CONV_TRANSPOSE3D)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_conv_transpose3d_bias(shape, kernel, stride, padding, dtype):
    use_cpu_reference = (
        flag_gems.vendor_name == "mthreads"
        and stride == 2
        and shape == (2, 16, 8, 8, 8)
        and kernel == (16, 8, 2, 2, 2)
    )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=False)
    ref_inp = inp.cpu().double() if use_cpu_reference else utils.to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = (
        weight.cpu().double() if use_cpu_reference else utils.to_reference(weight, True)
    )
    out_channels = kernel[1]
    bias = torch.randn(out_channels, dtype=dtype, device=flag_gems.device)
    ref_bias = (
        bias.cpu().double() if use_cpu_reference else utils.to_reference(bias, True)
    )

    ref_out = torch.nn.functional.conv_transpose3d(
        ref_inp, ref_weight, bias=ref_bias, stride=stride, padding=padding, dilation=1
    )
    res_out = flag_gems.conv_transpose3d(
        inp, weight, bias=bias, stride=stride, padding=padding, dilation=1
    )

    if use_cpu_reference:
        assert res_out.device == inp.device
    in_channels = kernel[0]
    kernel_volume = kernel[2] * kernel[3] * kernel[4]
    utils.gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel_volume * max(in_channels, out_channels),
    )


@pytest.mark.conv_transpose3d
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_conv_transpose3d_dilation(stride, padding, dtype):
    # Small 5-dim shapes (N, C_in, D, H, W) / (C_in, C_out, kD, kH, kW) keep the
    # dilated 3D transposed conv cheap while still exercising all spatial dims.
    shape = (2, 4, 5, 5, 5)
    kernel = (4, 8, 3, 3, 3)
    dilation = 2
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=False)
    ref_inp = utils.to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = utils.to_reference(weight, True)

    ref_out = torch.nn.functional.conv_transpose3d(
        ref_inp,
        ref_weight,
        bias=None,
        stride=stride,
        padding=padding,
        dilation=dilation,
    )
    res_out = flag_gems.conv_transpose3d(
        inp, weight, bias=None, stride=stride, padding=padding, dilation=dilation
    )

    in_channels = kernel[0]
    out_channels = kernel[1]
    kernel_volume = kernel[2] * kernel[3] * kernel[4]
    utils.gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel_volume * max(in_channels, out_channels),
    )


@pytest.mark.conv_transpose3d
@pytest.mark.parametrize(
    "shape, kernel, groups",
    [
        ((2, 8, 4, 4, 4), (8, 4, 3, 3, 3), 2),
        ((1, 12, 5, 5, 5), (12, 4, 2, 2, 2), 3),
    ],
)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_conv_transpose3d_groups(shape, kernel, groups, stride, padding, dtype):
    use_cpu_reference = (
        flag_gems.vendor_name == "mthreads"
        and stride == 2
        and groups == 3
        and shape == (1, 12, 5, 5, 5)
        and kernel == (12, 4, 2, 2, 2)
    )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=False)
    ref_inp = inp.cpu().double() if use_cpu_reference else utils.to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = (
        weight.cpu().double() if use_cpu_reference else utils.to_reference(weight, True)
    )

    ref_out = torch.nn.functional.conv_transpose3d(
        ref_inp,
        ref_weight,
        bias=None,
        stride=stride,
        padding=padding,
        dilation=1,
        groups=groups,
    )
    res_out = flag_gems.conv_transpose3d(
        inp,
        weight,
        bias=None,
        stride=stride,
        padding=padding,
        dilation=1,
        groups=groups,
    )

    if use_cpu_reference:
        assert res_out.device == inp.device
    in_channels_per_group = kernel[0] // groups
    kernel_volume = kernel[2] * kernel[3] * kernel[4]
    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=kernel_volume * in_channels_per_group
    )


@pytest.mark.conv_transpose3d
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_conv_transpose3d_output_padding(dtype):
    # Small 5-dim shapes (N, C_in, D, H, W) / (C_in, C_out, kD, kH, kW); output_padding
    # requires stride > 1, so a compact case is enough to validate the extra offset.
    shape = (2, 4, 5, 5, 5)
    kernel = (4, 8, 3, 3, 3)
    stride = 2
    padding = 1
    output_padding = 1
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=False)
    ref_inp = utils.to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = utils.to_reference(weight, True)

    ref_out = torch.nn.functional.conv_transpose3d(
        ref_inp,
        ref_weight,
        bias=None,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=1,
    )
    res_out = flag_gems.conv_transpose3d(
        inp,
        weight,
        bias=None,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=1,
    )

    in_channels = kernel[0]
    out_channels = kernel[1]
    kernel_volume = kernel[2] * kernel[3] * kernel[4]
    utils.gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel_volume * max(in_channels, out_channels),
    )


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("batched", [True, False])
def test_conv_transpose3d_ascend_strided_operands(dtype, batched):
    input_shape = (2, 4, 3, 4, 10) if batched else (4, 3, 4, 10)
    device = flag_gems.device
    inp = torch.randn(input_shape, device=device, dtype=dtype)[..., ::2]
    weight = torch.randn((4, 3, 2, 3, 4), device=device, dtype=dtype)[..., ::2]
    bias = torch.randn(12, device=device, dtype=dtype)[::2]
    parameters = dict(
        stride=(2, 1, 2),
        padding=(1, 0, 1),
        output_padding=(1, 1, 0),
        groups=2,
        dilation=(1, 2, 1),
    )
    sources = tuple(t.cpu() for t in (inp, weight, bias))
    ref = torch.nn.functional.conv_transpose3d(
        *(t.double() for t in sources), **parameters
    ).to(dtype)
    output = flag_gems.conv_transpose3d(inp, weight, bias, **parameters)
    utils.gems_assert_close(output, ref, dtype, reduce_dim=24)
    for actual, original in zip((inp, weight, bias), sources):
        torch.testing.assert_close(actual.cpu(), original, rtol=0, atol=0)


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
def test_conv_transpose3d_ascend_functional_dispatch(caplog):
    dtype = torch.float16
    device = flag_gems.device
    inp = torch.randn((1, 8, 3, 4, 5), device=device, dtype=dtype)
    weight = torch.randn((8, 8, 3, 3, 3), device=device, dtype=dtype)
    ref = torch.nn.functional.conv_transpose3d(
        inp.cpu().double(), weight.cpu().double(), stride=2, padding=1
    ).to(dtype)
    operator = flag_gems.conv_transpose3d
    library = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=library, include=["conv_transpose3d"])
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(operator)):
            out = torch.nn.functional.conv_transpose3d(inp, weight, stride=2, padding=1)
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous_registrar
    assert "GEMS_ASCEND CONV_TRANSPOSE3D" in caplog.text
    utils.gems_assert_close(out, ref, dtype, reduce_dim=216)


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
def test_conv_transpose3d_ascend_empty_batch():
    inp = torch.empty((0, 4, 3, 4, 5), device=flag_gems.device, dtype=torch.float32)
    weight = torch.empty((4, 8, 2, 3, 4), device=flag_gems.device, dtype=inp.dtype)
    out = flag_gems.conv_transpose3d(inp, weight)
    assert out.shape == (0, 8, 4, 6, 8)
    assert out.dtype == inp.dtype and out.device == inp.device


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_conv_transpose3d_ascend_aligned_stride_two(dtype):
    device = flag_gems.device
    inp = torch.randn((1, 32, 8, 8, 16), device=device, dtype=dtype)
    weight = torch.randn((32, 8, 3, 3, 3), device=device, dtype=dtype)
    parameters = dict(stride=2, padding=1, groups=2)
    ref = torch.nn.functional.conv_transpose3d(
        inp.cpu().double(), weight.cpu().double(), **parameters
    ).to(dtype)
    out = flag_gems.conv_transpose3d(inp, weight, **parameters)
    assert out.shape == (1, 16, 15, 15, 31)
    assert out.is_contiguous()
    utils.gems_assert_close(out, ref, dtype, reduce_dim=16 * 3**3)


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
def test_conv_transpose3d_ascend_bounded_workspace(monkeypatch):
    device = flag_gems.device
    dtype = torch.float32
    inp = torch.randn((1, 4, 3, 4, 5), device=device, dtype=dtype)
    weight = torch.randn((4, 3, 2, 2, 3), device=device, dtype=dtype)
    bias = torch.randn(6, device=device, dtype=dtype)
    kwargs = dict(groups=2, stride=(2, 1, 2), padding=(1, 0, 1), dilation=(1, 2, 1))
    op = flag_gems.conv_transpose3d
    backend = importlib.import_module(op.__module__)
    monkeypatch.setattr(backend, "_MAX_COLUMN_BYTES", 0)
    out = op(inp, weight, bias, **kwargs)
    ref = torch.nn.functional.conv_transpose3d(
        inp.cpu().double(), weight.cpu().double(), bias.cpu().double(), **kwargs
    ).to(dtype)
    utils.gems_assert_close(out, ref, dtype, reduce_dim=24)


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize("stride,padding,groups", [(1, 0, 1), (2, 1, 1), (2, 1, 2)])
@pytest.mark.parametrize("operand", ["input", "weight"])
def test_conv_transpose3d_ascend_nonfinite_padding(stride, padding, groups, operand):
    inp = torch.ones((1, 16 * groups, 8, 8, 8), dtype=torch.float16)
    weight = torch.ones((16 * groups, 16 // groups, 3, 3, 3), dtype=torch.float16)
    if operand == "input":
        inp[0, 0, 0, 0, 0] = float("inf")
    else:
        weight[0, 0, 2, 2, 2] = float("inf")
    kwargs = dict(stride=stride, padding=padding, groups=groups)
    expected = torch.nn.functional.conv_transpose3d(
        inp.double(), weight.double(), **kwargs
    ).to(inp.dtype)
    actual = flag_gems.conv_transpose3d(
        inp.to(flag_gems.device), weight.to(flag_gems.device), **kwargs
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="kunlunxin-specific fp16 path"
)
def test_conv_transpose3d_fp16_input_weight_same_shape():
    dtype = torch.float16
    shape = (1, 1, 3, 3, 3)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)

    ref_out = torch.nn.functional.conv_transpose3d(ref_inp, ref_weight)
    res_out = flag_gems.conv_transpose3d(inp, weight)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=27)


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="kunlunxin-specific fp16 path"
)
def test_conv_transpose3d_fp16_unaligned_input():
    dtype = torch.float16
    warmup = torch.randn((1, 1, 3, 3, 3), dtype=dtype, device=flag_gems.device)
    warmup_w = torch.randn((1, 1, 3, 3, 3), dtype=dtype, device=flag_gems.device)
    flag_gems.conv_transpose3d(warmup, warmup_w)
    base = torch.randn((2, 1, 3, 3, 3), dtype=dtype, device=flag_gems.device)
    inp = base.narrow(0, 1, 1)
    weight = torch.randn((1, 1, 3, 3, 3), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)

    ref_out = torch.nn.functional.conv_transpose3d(ref_inp, ref_weight)
    res_out = flag_gems.conv_transpose3d(inp, weight)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=27)
