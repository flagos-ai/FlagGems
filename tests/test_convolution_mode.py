import pytest
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn

from . import accuracy_utils as utils

vendor_name = flag_gems.vendor_name

# Each case contains the input shape, weight shape and group count.
# The second weight dimension is the number of input channels per group.
SHAPE_CONV_MODE_1D = [
    ((2, 3, 10), (6, 3, 5), 1),
    ((3, 4, 14), (8, 2, 3), 2),
]


SHAPE_CONV_MODE_2D = [
    ((1, 3, 8, 8), (6, 3, 3, 3), 1),
    ((2, 4, 9, 9), (8, 2, 3, 3), 2),
]


SHAPE_CONV_MODE_3D = [
    ((1, 3, 7, 7, 7), (6, 3, 3, 3, 3), 1),
]


STR_PADDINGS = ["valid", "same"]


@pytest.fixture(autouse=True)
def _disable_tf32(monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)


def _run_and_assert(
    input_shape, weight_shape, groups, stride, padding, dilation, dtype, bias_flag
):
    if padding == "same" and any(s != 1 for s in stride):
        if vendor_name != "ascend":
            pytest.skip("padding='same' requires unit strides")
        x = torch.empty(input_shape, device=flag_gems.device, dtype=dtype)
        w = x.new_empty(weight_shape)
        b = x.new_empty((weight_shape[0],)) if bias_flag else None
        with pytest.raises(ValueError, match="same"):
            flag_gems._convolution_mode(x, w, b, stride, padding, dilation, groups)
        return
    inp, weight, bias, ref_inp, ref_weight, ref_bias = _make_inputs(
        input_shape, weight_shape, dtype, bias_flag
    )
    dil = (dilation,) * len(stride) if isinstance(dilation, int) else dilation
    # Low-level ATen requires a batch axis even for an unbatched input.
    unbatched = inp.ndim == weight.ndim - 1
    if unbatched:
        ref_inp = ref_inp.unsqueeze(0)
    ref_out = torch.ops.aten._convolution_mode(
        ref_inp, ref_weight, ref_bias, stride, padding, dil, groups
    ).to(dtype)
    if unbatched:
        ref_out = ref_out.squeeze(0)
    res_out = flag_gems._convolution_mode(
        inp, weight, bias, stride, padding, dil, groups
    )
    assert res_out.device == inp.device
    assert res_out.dtype == dtype
    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, dtype)


def _make_inputs(input_shape, weight_shape, dtype, bias_flag):
    inp = torch.randn(input_shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(weight_shape, dtype=dtype, device=flag_gems.device)
    bias = (
        torch.randn(weight_shape[0], dtype=dtype, device=flag_gems.device)
        if bias_flag
        else None
    )
    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True) if bias is not None else None
    return inp, weight, bias, ref_inp, ref_weight, ref_bias


@pytest.mark.convolution_mode
@pytest.mark.parametrize("input_shape, weight_shape, groups", SHAPE_CONV_MODE_2D)
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("padding", STR_PADDINGS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.skipif(
    vendor_name == "tsingmicro", reason="Issue #4131: conv kernels not working"
)
def test_convolution_mode_2d(
    input_shape, weight_shape, groups, stride, padding, dtype, bias
):
    _run_and_assert(
        input_shape, weight_shape, groups, (stride, stride), padding, 1, dtype, bias
    )


@pytest.mark.convolution_mode
@pytest.mark.parametrize("input_shape, weight_shape, groups", SHAPE_CONV_MODE_2D)
@pytest.mark.parametrize("padding", STR_PADDINGS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.skipif(
    vendor_name == "tsingmicro", reason="Issue #4131: conv kernels not working"
)
def test_convolution_mode_2d_dilation(
    input_shape, weight_shape, groups, padding, dtype, bias
):
    _run_and_assert(input_shape, weight_shape, groups, (1, 1), padding, 2, dtype, bias)


@pytest.mark.convolution_mode
@pytest.mark.parametrize("input_shape, weight_shape, groups", SHAPE_CONV_MODE_1D)
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("padding", STR_PADDINGS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.skipif(
    vendor_name == "tsingmicro", reason="Issue #4131: conv kernels not working"
)
def test_convolution_mode_1d(
    input_shape, weight_shape, groups, stride, padding, dtype, bias
):
    _run_and_assert(
        input_shape, weight_shape, groups, (stride,), padding, 1, dtype, bias
    )


@pytest.mark.convolution_mode
@pytest.mark.parametrize("input_shape, weight_shape, groups", SHAPE_CONV_MODE_3D)
@pytest.mark.parametrize("padding", STR_PADDINGS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.skipif(
    vendor_name == "tsingmicro", reason="Issue #4131: conv kernels not working"
)
def test_convolution_mode_3d(input_shape, weight_shape, groups, padding, dtype, bias):
    _run_and_assert(
        input_shape, weight_shape, groups, (1, 1, 1), padding, 1, dtype, bias
    )


@pytest.mark.convolution_mode
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_convolution_mode_invalid_padding(dtype):
    inp = torch.empty(1, 3, 8, 8, dtype=dtype, device=flag_gems.device)
    weight = inp.new_empty((6, 3, 3, 3))
    with pytest.raises((ValueError, RuntimeError), match="Invalid padding string"):
        flag_gems._convolution_mode(inp, weight, None, (1, 1), "reflect", (1, 1), 1)


@pytest.mark.convolution_mode
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_convolution_mode_same_strided_raises(dtype):
    inp = torch.empty(1, 3, 8, 8, dtype=dtype, device=flag_gems.device)
    weight = inp.new_empty((6, 3, 3, 3))
    with pytest.raises(
        (ValueError, RuntimeError), match="not supported for strided convolutions"
    ):
        flag_gems._convolution_mode(inp, weight, None, (2, 2), "same", (1, 1), 1)


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend backend selection")
def test_convolution_mode_ascend_dispatch(caplog):
    op = flag_gems._convolution_mode
    assert op.__module__.endswith("_ascend.ops._convolution_mode")
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        _run_and_assert((1, 8, 7), (4, 8, 3), 1, (1,), "valid", 1, torch.float32, False)
    assert f"{utils.gems_log_prefix(op)} _CONVOLUTION_MODE" in caplog.text


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend convolution paths")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape, weight, groups, stride, padding, dilation",
    [
        ((2, 12, 527), (18, 4, 5), 3, (2,), "valid", (1,)),
        ((4, 23), (8, 2, 4), 2, (1,), "same", (3,)),
        ((2, 4, 9, 35), (6, 2, 2, 4), 2, (1, 1), "same", (1, 3)),
        ((2, 4, 10, 11), (6, 4, 5, 5), 1, (1, 1), "valid", (1, 1)),
        # Short spatial tiles can also occur at the end of a large plane.
        ((2, 16, 7, 7), (6, 16, 3, 3), 1, (1, 1), "same", (1, 1)),
        ((2, 8, 10, 11), (6, 8, 5, 5), 1, (1, 1), "valid", (1, 1)),
        ((1, 16, 65, 64), (16, 16, 5, 5), 1, (1, 1), "same", (2, 2)),
        ((4, 5, 6, 7), (6, 2, 2, 3, 2), 2, (1, 1, 1), "same", (3, 1, 1)),
        ((2, 4, 8, 7, 8), (6, 2, 3, 2, 3), 2, (2, 1, 2), "valid", (2, 2, 1)),
        # One and two FP32 channel blocks per group after folding depth.
        ((2, 8, 12, 24, 24), (16, 4, 2, 3, 3), 2, (2, 2, 2), "valid", (2, 2, 2)),
        ((1, 24, 5, 9, 13), (21, 8, 2, 2, 3), 3, (1, 1, 1), "same", (1, 3, 1)),
        ((1, 4, 4, 33, 35), (8, 2, 2, 3, 3), 2, (1, 1, 1), "same", (1, 1, 1)),
        ((0, 2, 4, 5, 6), (4, 2, 2, 2, 2), 1, (1, 1, 1), "valid", (1, 1, 1)),
    ],
)
def test_convolution_mode_ascend(
    shape, weight, groups, stride, padding, dilation, dtype
):
    _run_and_assert(shape, weight, groups, stride, padding, dilation, dtype, True)


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend strided operands")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_convolution_mode_noncontiguous(dtype):
    device = flag_gems.device
    x = torch.randn(2, 4, 7, 6, 5, device=device, dtype=dtype).transpose(2, 4)
    w = torch.randn(6, 2, 2, 3, 2, device=device, dtype=dtype).transpose(2, 3)
    b = torch.randn(12, device=device, dtype=dtype)[::2]
    args = ((1, 1, 1), "same", (1, 1, 2), 2)
    ref = torch.ops.aten._convolution_mode(
        *(utils.to_reference(t, True) for t in (x, w, b)), *args
    )
    actual = flag_gems._convolution_mode(x, w, b, *args)
    utils.gems_assert_close(actual, ref.to(dtype), dtype)


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend input validation")
@pytest.mark.parametrize(
    "name, value",
    [
        ("stride", ()),
        ("stride", (0, 1)),
        ("stride", (1, -1)),
        ("stride", (1, 1, 1)),
        ("dilation", (1, 0)),
        ("dilation", (-1, 1)),
        ("dilation", ()),
        ("dilation", (1, 1, 1)),
        ("groups", 0),
        ("groups", 2),
        ("padding", "SAME"),
        ("bias", (5,)),
        ("bias", (6, 1)),
    ],
)
def test_convolution_mode_invalid_arguments(name, value):
    x = torch.empty(1, 3, 8, 8, device=flag_gems.device)
    w = x.new_empty((6, 3, 3, 3))
    args = dict(stride=(1, 1), padding="valid", dilation=(1, 1), groups=1, bias=None)
    args[name] = x.new_empty(value) if name == "bias" else value
    with pytest.raises((ValueError, RuntimeError), match=name):
        flag_gems._convolution_mode(x, w, **args)


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend input validation")
@pytest.mark.parametrize("name", ["weight", "bias"])
@pytest.mark.parametrize("mismatch", ["dtype", "device"])
def test_convolution_mode_mismatch(name, mismatch):
    x = torch.empty(1, 3, 8, 8, device=flag_gems.device, dtype=torch.float32)
    args = dict(weight=x.new_empty((6, 3, 3, 3)), bias=x.new_empty((6,)))
    args[name] = args[name].half() if mismatch == "dtype" else args[name].cpu()
    with pytest.raises(RuntimeError, match=name):
        flag_gems._convolution_mode(
            x, **args, stride=(1, 1), padding="valid", dilation=(1, 1), groups=1
        )


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend device guard")
@pytest.mark.parametrize("channels", [2, 4])
def test_convolution_mode_device_guard(channels):
    if torch_device_fn.device_count() < 2:
        pytest.skip("requires two visible devices")
    target = torch.device(flag_gems.device, 1)
    with torch_device_fn.device(target):
        # Folding the kernel depth gives 4 channels for the general kernel
        # and 8 for the FP32 Load3D path.
        x = torch.randn((1, channels, 4, 5, 6), device=target)
        w = torch.randn((4, channels, 2, 3, 2), device=target)
        b = torch.randn((4,), device=target)
        args = ((1, 1, 1), "same", (1, 1, 1), 1)
        ref = torch.ops.aten._convolution_mode(
            *(utils.to_reference(t, True) for t in (x, w, b)), *args
        )
    current = torch.device(flag_gems.device, 0)
    with torch_device_fn.device(current):
        # Warm up on the other device before reusing the same specialization.
        local = [torch.randn(t.shape, device=current) for t in (x, w, b)]
        assert flag_gems._convolution_mode(*local, *args).device == current
        actual = flag_gems._convolution_mode(x, w, b, *args)
        assert torch_device_fn.current_device() == 0
        assert actual.device == target
    utils.gems_assert_close(actual, ref.to(x.dtype), x.dtype)


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend large convolution paths")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape, weight, padding",
    [
        ((1, 32, 64, 64), (24, 32, 3, 3), "valid"),
        # Both sides of a full-width tile, with a short final row group.
        ((2, 64, 69, 128), (32, 64, 3, 3), "same"),
        ((2, 64, 69, 128), (32, 64, 3, 3), "valid"),
        ((1, 64, 64, 65), (16, 64, 5, 5), "valid"),
        ((1, 64, 64, 65), (16, 64, 5, 5), "same"),
        # Partial filter tile, and a 9x9 kernel beyond the Load3D pack budget.
        ((2, 8, 13, 17), (33, 8, 3, 3), "same"),
        ((1, 5, 13, 17), (7, 5, 9, 9), "valid"),
    ],
)
def test_convolution_mode_large_tiles(shape, weight, padding, dtype):
    _run_and_assert(shape, weight, 1, (1, 1), padding, 1, dtype, False)


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend split-K convolution")
@pytest.mark.parametrize(
    "shape, weight, groups, padding",
    [
        # Two splits per group, with partial spatial and output channel tiles.
        ((2, 96, 35, 173), (38, 48, 5, 5), 2, "valid"),
        # Four splits per group and a single row in the final window.
        ((2, 128, 37, 210), (32, 64, 5, 5), 2, "same"),
    ],
)
def test_convolution_mode_grouped_partials(shape, weight, groups, padding):
    _run_and_assert(shape, weight, groups, (1, 1), padding, 1, torch.float32, True)


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend convolution precision")
def test_convolution_mode_mixed_hf32():
    import torch_npu

    # An HF32 native 3D convolution can leave the Cube mode set even after
    # allow_hf32 changes back. Compare both sides of that call with CPU FP64.
    native = torch.ops.aten._convolution_mode
    device = flag_gems.device
    x = torch.randn((2, 8, 8, 24, 24), dtype=torch.float32, device=device)
    w = torch.randn((16, 8, 3, 3, 3), dtype=torch.float32, device=device)
    b = torch.randn((16,), dtype=torch.float32, device=device)
    args = ((1, 1, 1), "same", (1, 1, 1), 1)
    ref = native(x.cpu().double(), w.cpu().double(), b.cpu().double(), *args).float()
    initial = torch.npu.conv.allow_hf32
    for enabled in (False, True, False):
        with torch_npu.npu.aclnn.flags(allow_hf32=enabled):
            before = flag_gems._convolution_mode(x, w, b, *args)
            assert torch.npu.conv.allow_hf32 == enabled
            native(x, w, b, *args)
            after = flag_gems._convolution_mode(x, w, b, *args)
            assert torch.npu.conv.allow_hf32 == enabled
            utils.gems_assert_close(before.cpu(), ref, torch.float32)
            utils.gems_assert_close(after.cpu(), ref, torch.float32)
    assert torch.npu.conv.allow_hf32 == initial


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend NPU stream dispatch")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_convolution_mode_nondefault_stream(dtype):
    # Warm the launchers on the calling stream. Reuse the same specializations
    # with different inputs on a non-default stream.
    shape = (2, 8, 12, 24, 24)
    weight = (16, 4, 2, 3, 3)
    args = ((2, 2, 2), "valid", (2, 2, 2), 2)
    x, w, b, *_ = _make_inputs(shape, weight, dtype, True)
    flag_gems._convolution_mode(x, w, b, *args)
    original = torch_device_fn.current_stream()
    stream = torch_device_fn.Stream()
    stream.wait_stream(original)
    with torch_device_fn.stream(stream):
        x, w, b, xr, wr, br = _make_inputs(shape, weight, dtype, True)
        expected = torch.ops.aten._convolution_mode(xr, wr, br, *args)
        actual = flag_gems._convolution_mode(x, w, b, *args)
        assert torch_device_fn.current_stream() == stream
    original.wait_stream(stream)
    assert torch_device_fn.current_stream() == original
    utils.gems_assert_close(actual, expected.to(dtype), dtype)


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend short Load3D windows")
@pytest.mark.parametrize("height,width", [(3, 3), (67, 16)])
def test_convolution_mode_short_window(height, width):
    # A 16-point window (also at the tail) with 32 filters must fit each
    # L0B half. Two output tiles preclude splitting the 1152-term reduction.
    _run_and_assert(
        (1, 128, height, width),
        (64, 128, 3, 3),
        1,
        (1, 1),
        "valid",
        1,
        torch.float32,
        False,
    )


def _native_fp32_conv3d():
    """Exercise the native Cube precision state within the caller's HF32 scope."""
    x = torch.randn((2, 8, 8, 24, 24), device=flag_gems.device, dtype=torch.float32)
    w = torch.randn((16, 8, 3, 3, 3), device=flag_gems.device, dtype=torch.float32)
    torch.ops.aten._convolution_mode(x, w, None, [1] * 3, "same", [1] * 3, 1)


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend empty convolution")
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("batch,channels", [(0, 4), (2, 0)])
@pytest.mark.parametrize("padding", STR_PADDINGS)
def test_convolution_mode_empty(ndim, batch, channels, padding):
    shapes = [(batch, channels, *((7,) * ndim)), (6, channels, *((3,) * ndim)), (6,)]
    opts = ((1,) * ndim, padding, (1,) * ndim, 1)
    inputs = [
        torch.randn(s, device=flag_gems.device, requires_grad=True) for s in shapes
    ]
    # Some torch_npu versions reject valid padding with zero input channels.
    refs = [t.detach().cpu().requires_grad_() for t in inputs]
    ref = torch.ops.aten._convolution_mode(*refs, *opts)
    out = flag_gems._convolution_mode(*inputs, *opts)
    assert out.shape == ref.shape and out.device == inputs[0].device
    assert out.grad_fn is not None
    gradients = torch.autograd.grad(out, inputs, torch.ones_like(out))
    expected = torch.autograd.grad(ref, refs, torch.ones_like(ref))
    for grad, gold in zip(gradients, expected):
        utils.gems_assert_equal(grad.cpu(), gold)


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend convolution autograd")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape,weight,groups,stride,padding,dilation",
    [
        ((2, 4, 15), (6, 2, 4), 2, (1,), "same", (1,)),
        ((2, 8, 7, 9), (8, 8, 3, 3), 1, (2, 1), "valid", (1, 2)),
        ((2, 4, 9, 11), (6, 2, 2, 3), 2, (1, 1), "same", (1, 2)),
        ((1, 4, 5, 6, 7), (6, 2, 2, 3, 2), 2, (1, 1, 1), "same", (1, 1, 1)),
    ],
)
def test_convolution_mode_gradients(
    shape, weight, groups, stride, padding, dilation, dtype
):
    shapes = (shape, weight, (weight[0],))
    inputs = [
        torch.randn(s, device=flag_gems.device, dtype=dtype, requires_grad=True)
        for s in shapes
    ]
    refs = [t.detach().cpu().double().requires_grad_() for t in inputs]
    opts = (stride, padding, dilation, groups)
    ref = torch.ops.aten._convolution_mode(*refs, *opts)
    out = flag_gems._convolution_mode(*inputs, *opts)
    assert out.grad_fn is not None
    dy = torch.randn_like(out, requires_grad=True)
    ref_dy = dy.detach().cpu().double().requires_grad_()
    if dtype == torch.float32:
        import torch_npu

        # Reproduce the Cube mode left by an unrelated native convolution
        # between forward and backward, even when the test runs in isolation.
        with torch_npu.npu.aclnn.flags(allow_hf32=True):
            _native_fp32_conv3d()
    grads = torch.autograd.grad(out, inputs, dy, create_graph=True)
    gold = torch.autograd.grad(ref, refs, ref_dy, create_graph=True)
    probes = [torch.randn_like(g) for g in grads]
    second = torch.autograd.grad(grads, [dy, *inputs[:2]], probes)
    ref_second = torch.autograd.grad(
        gold, [ref_dy, *refs[:2]], [t.cpu().double() for t in probes]
    )
    for actual, expected in zip((out, *grads, *second), (ref, *gold, *ref_second)):
        assert actual.device == out.device and actual.dtype == dtype
        utils.gems_assert_close(actual.cpu(), expected.to(dtype), dtype)


@pytest.mark.convolution_mode
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend grouped HF32 state")
def test_convolution_mode_unaligned_group_hf32():
    import torch_npu

    # Three channels and three depth taps give nine channels per group.
    # This cannot use the FP32 Load3D path, which takes multiples of eight.
    device = flag_gems.device
    inputs = [
        torch.randn(s, device=device, dtype=torch.float16)
        for s in ((2, 9, 9, 15, 13), (27, 3, 3, 3, 3), (27,))
    ]
    args = ((1, 1, 1), "same", (1, 1, 2), 3)
    native = torch.ops.aten._convolution_mode
    gold = native(*(t.cpu().double() for t in inputs), *args).half()
    before = flag_gems._convolution_mode(*inputs, *args)
    with torch_npu.npu.aclnn.flags(allow_hf32=True):
        _native_fp32_conv3d()
        after = flag_gems._convolution_mode(*inputs, *args)
        assert torch.npu.conv.allow_hf32
    utils.gems_assert_close(before.cpu(), gold, torch.float16)
    utils.gems_assert_equal(after.cpu(), before.cpu())
