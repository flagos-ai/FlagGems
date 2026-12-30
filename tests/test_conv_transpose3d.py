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
    sources = tuple(t.cpu().clone() for t in (inp, weight, bias))
    ref = torch.nn.functional.conv_transpose3d(
        *(t.double() for t in sources), **parameters
    ).to(dtype)
    output = flag_gems.conv_transpose3d(inp, weight, bias, **parameters)
    utils.gems_assert_close(output, ref, dtype, reduce_dim=24)
    for actual, original in zip((inp, weight, bias), sources):
        utils.gems_assert_equal(actual, original)
        assert (
            output.untyped_storage().data_ptr() != actual.untyped_storage().data_ptr()
        )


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
    assert operator.__module__.endswith("_ascend.ops.conv_transpose3d")
    assert f"{utils.gems_log_prefix(operator)} CONV_TRANSPOSE3D" in caplog.text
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
    ref = torch.nn.functional.conv_transpose3d(
        inp.cpu().double(), weight.cpu().double()
    )
    utils.gems_assert_equal(out, ref.to(inp.dtype))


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
    monkeypatch.setattr(backend, "_MAX_WORKSPACE_BYTES", 0)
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
    utils.gems_assert_equal(actual, expected, equal_nan=True)


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize(
    "depth,width,groups,stride,bias,channels",
    [
        (7, 19, 2, 1, True, 22),
        (9, 31, 1, 1, False, 11),
        (5, 33, 1, 2, False, 32),
        (6, 17, 1, 2, True, 33),
        (17, 13, 1, 1, True, 7),
        (9, 31, 1, 1, False, 16),
        (4, 127, 1, 1, True, 16),
        (2, 257, 1, 2, True, 17),
        (17, 123, 1, 1, True, 5),
    ],
)
def test_conv_transpose3d_ascend_spatial_tails(
    depth, width, groups, stride, bias, channels
):
    # Exercise incomplete channel/depth tiles and multi-strip output rows.
    device = flag_gems.device
    dtype = torch.float16
    inp = torch.randn((1, channels, depth, 17, width), dtype=dtype)
    weight = torch.randn((channels, 9, 3, 3, 3), dtype=dtype)
    offset = torch.randn(9 * groups, dtype=dtype) if bias else None
    args = (inp, weight, offset)
    kwargs = dict(padding=1, groups=groups, stride=stride)
    ref = torch.nn.functional.conv_transpose3d(
        *(x.double() if x is not None else None for x in args), **kwargs
    ).to(dtype)
    inputs = tuple(x.to(device) if x is not None else None for x in args)
    out = flag_gems.conv_transpose3d(*inputs, **kwargs)
    utils.gems_assert_close(out, ref, dtype, reduce_dim=channels // groups * 27)
    assert out.is_contiguous()
    for source, actual in zip(args, inputs):
        if actual is not None:
            utils.gems_assert_equal(actual, source)
            assert (
                out.untyped_storage().data_ptr() != actual.untyped_storage().data_ptr()
            )


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize("channels", [3, 16])
def test_conv_transpose3d_ascend_depth_padding_nonfinite(channels):
    inp = torch.ones((1, channels, 3, 16, 17), dtype=torch.float16)
    weight = torch.ones((channels, 4, 3, 3, 3), dtype=inp.dtype)
    inp[0, 1, 0, 1, 0] = -float("inf")
    weight[1, 2, 0, 1, 2] = float("nan")
    ref = torch.nn.functional.conv_transpose3d(
        inp.double(), weight.double(), padding=1
    ).to(inp.dtype)
    out = flag_gems.conv_transpose3d(
        inp.to(flag_gems.device), weight.to(flag_gems.device), padding=1
    )
    utils.gems_assert_equal(out, ref, equal_nan=True)


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize(
    "depth,channels,kernel,padding",
    [(8, 16, (3, 3, 3), (1, 1, 1)), (4, 13, (2, 5, 5), (0, 2, 2))],
)
def test_conv_transpose3d_ascend_filter_panels(depth, channels, kernel, padding):
    # Cover a full bank and a partial bank with a larger filter footprint.
    inp = torch.randn((1, 16, depth, 15, 19), dtype=torch.float16)
    weight = torch.randn((16, channels, *kernel), dtype=inp.dtype)
    ref = torch.nn.functional.conv_transpose3d(
        inp.double(), weight.double(), padding=padding
    ).to(inp.dtype)
    x, w = inp.to(flag_gems.device), weight.to(flag_gems.device)
    out = flag_gems.conv_transpose3d(x, w, padding=padding)
    utils.gems_assert_close(out, ref, inp.dtype, reduce_dim=weight.numel() // channels)
    utils.gems_assert_equal(x, inp)
    utils.gems_assert_equal(w, weight)
    assert out.is_contiguous()
    for tensor in (x, w):
        assert out.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr()


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize(
    "batch,depth,height,width,padding,groups,with_bias",
    [
        (7, 8, 24, 32, 1, 1, True),
        (7, 7, 33, 31, 1, 1, False),
        (5, 8, 32, 33, 1, 1, False),
        (5, 9, 31, 32, 1, 1, False),
        (4, 13, 23, 37, 1, 2, True),
        (3, 14, 32, 32, 1, 1, False),
        (4, 10, 27, 35, 1, 2, True),
        (3, 16, 29, 33, 1, 1, False),
        (1, 6, 32, 119, 0, 1, False),
        (1, 7, 31, 161, 0, 2, False),
        (2, 8, 32, 120, 0, 1, False),
        (1, 9, 33, 254, 0, 1, False),
        (1, 9, 33, 255, 0, 1, False),
        (1, 9, 33, 256, 0, 1, False),
        (1, 9, 33, 257, 0, 1, False),
        (1, 6, 17, 511, 0, 1, False),
        (5, 17, 25, 34, 1, 1, False),
        (3, 8, 32, 63, 1, 1, False),
    ],
)
def test_conv_transpose3d_ascend_plane_boundaries(
    monkeypatch, batch, depth, height, width, padding, groups, with_bias
):
    op = flag_gems.conv_transpose3d
    backend = importlib.import_module(op.__module__)
    # Force multiple segments, including an uneven final segment. Independent
    # images make any read across their shared zero border observable.
    if groups == 1 and padding and depth <= 8:
        monkeypatch.setattr(backend, "_MAX_WORKSPACE_BYTES", 2 << 20)
    dtype = torch.float16
    x = torch.randn((batch, groups * 16, depth, height, width), dtype=dtype)
    w = torch.randn((groups * 16, 16, 3, 3, 3), dtype=dtype)
    bias = torch.randn(groups * 16, dtype=dtype) if with_bias else None
    cpu = (x, w, bias)
    params = dict(groups=groups, padding=padding)
    ref = torch.nn.functional.conv_transpose3d(
        *(t.double() if t is not None else None for t in cpu), **params
    ).to(dtype)
    inputs = tuple(t.to(flag_gems.device) if t is not None else None for t in cpu)
    out = op(*inputs, **params)
    utils.gems_assert_close(out, ref, dtype, reduce_dim=w.size(0) // groups * 27)
    assert out.is_contiguous()
    for source, actual in zip(cpu, inputs):
        if actual is not None:
            utils.gems_assert_equal(actual, source)
            assert (
                out.untyped_storage().data_ptr() != actual.untyped_storage().data_ptr()
            )


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize("operand", ["input", "weight"])
def test_conv_transpose3d_ascend_long_plane_nonfinite(operand):
    # Only a true tap of the original filter may propagate an infinity.
    x = torch.ones((1, 3, 7, 32, 127), dtype=torch.float16)
    w = torch.ones((3, 5, 3, 3, 3), dtype=x.dtype)
    if operand == "input":
        x[0, 1, 6, 31, 126] = float("inf")
    else:
        w[1, 3, 2, 2, 2] = -float("inf")
    ref = torch.nn.functional.conv_transpose3d(x.double(), w.double()).to(x.dtype)
    out = flag_gems.conv_transpose3d(x.to(flag_gems.device), w.to(flag_gems.device))
    utils.gems_assert_equal(out, ref, equal_nan=True)


@pytest.mark.conv_transpose3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize(
    "depth, width, channels, pad",
    [(8, 33, 16, 1), (9, 33, 16, 1), (10, 31, 13, 2), (15, 32, 16, 1), (23, 31, 13, 1)],
)
def test_conv_transpose3d_ascend_shared_halo(monkeypatch, depth, width, channels, pad):
    # Give every image a different edge value. A missing guard at a segment
    # boundary or a leak from a neighbouring row changes the exact result.
    op = flag_gems.conv_transpose3d
    backend = importlib.import_module(op.__module__)
    monkeypatch.setattr(backend, "_MAX_WORKSPACE_BYTES", 6 << 20)
    x = torch.zeros((13, channels, depth, 29, width), dtype=torch.float16)
    border = torch.arange(1, 14, dtype=x.dtype).view(-1, 1, 1, 1)
    x[:, :, :, :, 0] = border
    x[:, :, :, :, -1] = -border
    w = torch.ones((channels, 16, 3, 3, 3), dtype=x.dtype)
    padding = (1, 1, pad)
    ref = torch.nn.functional.conv_transpose3d(
        x.double(), w.double(), padding=padding
    ).to(x.dtype)
    inputs = (x.to(flag_gems.device), w.to(flag_gems.device))
    out = op(*inputs, padding=padding)
    utils.gems_assert_equal(out, ref)
    for source, actual in zip((x, w), inputs):
        utils.gems_assert_equal(actual, source)
        assert out.untyped_storage().data_ptr() != actual.untyped_storage().data_ptr()
