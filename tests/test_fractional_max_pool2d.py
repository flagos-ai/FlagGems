import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Custom shapes for fractional_max_pool2d: (batch, channels, height, width), kernel_size, output_size
FRACTIONAL_MAXPOOL2D_CONFIGS = [
    # Classic case: 2x2 kernel, output size 16x16
    ((4, 3, 32, 32), 2, (16, 16)),
    # Different output sizes
    ((8, 16, 28, 28), 2, (14, 14)),
    # Test different output sizes
    ((2, 4, 20, 20), 2, (10, 10)),
    # Larger case
    ((1, 64, 56, 56), 2, (28, 28)),
    # No padding, different kernel sizes
    ((2, 8, 16, 16), 2, (8, 8)),
    # Non-square output
    ((2, 8, 16, 20), 2, (8, 10)),
]


@pytest.mark.fractional_max_pool2d
@pytest.mark.parametrize(
    "shape, kernel_size, output_size", FRACTIONAL_MAXPOOL2D_CONFIGS
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fractional_max_pool2d(shape, kernel_size, output_size, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, True)

    # Use the same random_samples for both to ensure identical pooling regions.
    # PyTorch C++ requires _random_samples dtype == input dtype.
    # Keep FP32 samples for the public API and match the upcast reference input.
    N, C = shape[0], shape[1]
    random_samples = torch.rand(N, C, 2, dtype=torch.float32, device=flag_gems.device)
    ref_random_samples = random_samples.to(device=ref_inp.device, dtype=ref_inp.dtype)

    ref_out, ref_indices = torch.nn.functional.fractional_max_pool2d(
        ref_inp,
        kernel_size=kernel_size,
        output_size=output_size,
        return_indices=True,
        _random_samples=ref_random_samples,
    )

    res_out, res_indices = flag_gems.fractional_max_pool2d(
        inp,
        kernel_size=kernel_size,
        output_size=output_size,
        _random_samples=random_samples,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    # Indices should match exactly since we use the same random_samples
    utils.gems_assert_equal(res_indices, ref_indices)


@pytest.mark.fractional_max_pool2d_backward
@pytest.mark.parametrize(
    "shape, kernel_size, output_size", FRACTIONAL_MAXPOOL2D_CONFIGS
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fractional_max_pool2d_backward(shape, kernel_size, output_size, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, upcast=True)

    # Use the same random_samples for both.
    N, C = shape[0], shape[1]
    random_samples = torch.rand(N, C, 2, dtype=torch.float32, device=flag_gems.device)
    ref_random_samples = random_samples.to(device=ref_inp.device, dtype=ref_inp.dtype)

    ref_out, ref_indices = torch.nn.functional.fractional_max_pool2d(
        ref_inp,
        kernel_size=kernel_size,
        output_size=output_size,
        return_indices=True,
        _random_samples=ref_random_samples,
    )
    res_out, res_indices = flag_gems.fractional_max_pool2d(
        inp,
        kernel_size=kernel_size,
        output_size=output_size,
        _random_samples=random_samples,
    )

    out_grad = torch.randn_like(res_out, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, upcast=True)
    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)
    res_in_grad = flag_gems.fractional_max_pool2d_backward(
        out_grad,
        inp,
        kernel_size=kernel_size,
        output_size=output_size,
        indices=res_indices,
    )

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.fractional_max_pool2d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend backend regression"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape,kernel_size,output_size",
    [
        ((2, 13, 9), (3, 2), (6, 4)),
        ((2, 3, 7, 11), (2, 3), (1, 4)),
        ((1, 3, 7, 11), (2, 2), (0, 4)),
        ((0, 3, 7, 11), (2, 2), (3, 4)),
    ],
)
def test_fractional_max_pool2d_ascend_strides(dtype, shape, kernel_size, output_size):
    source = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(
        *shape[:-2], shape[-1], shape[-2]
    )
    source = (source % 53).to(dtype).transpose(-1, -2)
    batches = shape[0] if len(shape) == 4 else 1
    samples = torch.empty((batches + 1, 2, shape[-3]), dtype=dtype)
    samples[:, 0] = 0.86
    samples[:, 1] = 0.19
    samples = samples.transpose(1, 2)
    aten = torch.ops.aten.fractional_max_pool2d.default
    expected = aten(source, kernel_size, output_size, samples)
    inp = source.transpose(-1, -2).to(flag_gems.device).transpose(-1, -2)
    random_samples = samples.transpose(1, 2).to(flag_gems.device).transpose(1, 2)

    actual = flag_gems.fractional_max_pool2d(
        inp, kernel_size, output_size, _random_samples=random_samples
    )
    utils.gems_assert_equal(actual[0], expected[0])
    utils.gems_assert_equal(actual[1], expected[1])


@pytest.mark.fractional_max_pool2d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend backend regression"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fractional_max_pool2d_ascend_special_values(dtype, caplog):
    source = torch.tensor(
        [
            [
                [
                    [float("-inf"), float("-inf"), 3, 3, float("nan"), 1],
                    [float("-inf"), float("-inf"), 3, 2, 2, float("nan")],
                ]
            ]
        ],
        dtype=dtype,
    )
    samples = torch.zeros((1, 1, 2), dtype=dtype)
    ref, ref_indices = torch.ops.aten.fractional_max_pool2d.default(
        source, (2, 2), (1, 3), samples
    )
    inp = source.to(flag_gems.device)
    random_samples = samples.to(flag_gems.device)
    op = flag_gems.fractional_max_pool2d
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        output, indices = op(inp, 2, output_size=(1, 3), _random_samples=random_samples)
    assert f"{utils.gems_log_prefix(op)} FRACTIONAL_MAX_POOL2D" in caplog.text
    utils.gems_assert_close(output, ref, dtype, equal_nan=True, atol=0)
    utils.gems_assert_equal(indices, ref_indices)
    values = op(
        inp,
        2,
        output_ratio=(0.5, 0.5),
        return_indices=False,
        _random_samples=random_samples,
    )
    utils.gems_assert_close(values, ref, dtype, equal_nan=True, atol=0)


@pytest.mark.fractional_max_pool2d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend backend regression"
)
@pytest.mark.parametrize(
    "dtype,sample", [(torch.float16, 0.138671875), (torch.bfloat16, 0.1337890625)]
)
@pytest.mark.parametrize("width,strided", [(16, False), (17, False), (16, True)])
def test_fractional_max_pool2d_ascend_rounding(dtype, sample, width, strided):
    # Adjacent windows can differ by an entire row if alpha remains in FP32.
    x = torch.arange(16 * width).reshape(1, 1, 16, width).to(dtype)
    samples = torch.full((1, 1, 2), sample, dtype=dtype)
    ref, idx = torch.ops.aten.fractional_max_pool2d(x, [2, 2], [7, 8], samples)
    if strided:
        inp = x.repeat_interleave(2, dim=-1).to(flag_gems.device)[..., ::2]
    else:
        inp = x.to(flag_gems.device)
    values, indices = flag_gems.fractional_max_pool2d(
        inp, 2, (7, 8), _random_samples=samples.to(flag_gems.device)
    )
    utils.gems_assert_close(values, ref, dtype, atol=0)
    utils.gems_assert_equal(indices, idx)


@pytest.mark.fractional_max_pool2d_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend backend regression"
)
@pytest.mark.parametrize("planes", [65535, 65536, 65537])
def test_fractional_max_pool2d_backward_ascend_grid(planes, caplog):
    x = torch.zeros((1, planes, 7, 7))
    grad = torch.ones((1, planes, 3, 3))
    # Repeated indices exercise accumulation as well as the launch boundary.
    indices = torch.full(grad.shape, 8, dtype=torch.int64)
    ref = torch.ops.aten.fractional_max_pool2d_backward(
        grad, x, [2, 2], [3, 3], indices
    )
    op = flag_gems.fractional_max_pool2d_backward
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        result = op(
            grad.to(flag_gems.device),
            x.to(flag_gems.device),
            2,
            (3, 3),
            indices.to(flag_gems.device),
        )
    assert f"{utils.gems_log_prefix(op)} FRACTIONAL_MAX_POOL2D_BACKWARD" in caplog.text
    utils.gems_assert_equal(result, ref)


@pytest.mark.fractional_max_pool2d_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend backend regression"
)
@pytest.mark.parametrize("height,width", [(31, 35), (71, 73)])
def test_fractional_max_pool2d_backward_external_indices(height, width):
    # Exercise repeated destinations, non-contiguous sources and updates
    # outside the nominal windows, including a span larger than a UB tile.
    x = torch.empty((1, 3, height, width))
    size = (height // 2, width // 2)
    shape = (1, 3, *size)
    count = size[0] * size[1]
    grad = torch.arange(3 * count, dtype=x.dtype).view(shape) % 11
    indices = torch.arange(count).view(1, 1, *size).expand(shape).clone()
    indices[:, 0] = 0
    indices[:, 1, :, ::2] = height * width - 1
    indices[:, 2] = (indices[:, 2] * 17) % (height * width)
    ref = torch.ops.aten.fractional_max_pool2d_backward(grad, x, [2, 2], size, indices)
    device = flag_gems.device
    actual = flag_gems.fractional_max_pool2d_backward(
        grad.to(device).transpose(-1, -2).contiguous().transpose(-1, -2),
        x.to(device),
        2,
        size,
        indices.to(device).transpose(-1, -2).contiguous().transpose(-1, -2),
    )
    utils.gems_assert_equal(actual, ref)


@pytest.mark.fractional_max_pool2d
@pytest.mark.fractional_max_pool2d_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend backend regression"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("channels,height,width", [(87, 56, 56), (3, 224, 225)])
def test_fractional_max_pool2d_ascend_tile_boundaries(dtype, channels, height, width):
    # Cover multiple full transfers, a partial final transfer and long rows.
    # Rounding the random samples can shift a window into a neighboring tile.
    shape = (1, channels, height, width)
    size = (height // 2, width // 2)
    x = (torch.arange(torch.Size(shape).numel()) % 251).reshape(shape).to(dtype)
    samples = (torch.arange(channels * 2).view(1, channels, 2) % 31 / 31).to(dtype)
    y, idx = torch.ops.aten.fractional_max_pool2d(x, [2, 2], size, samples)
    device = flag_gems.device
    inp = x.to(device)
    out, saved = flag_gems.fractional_max_pool2d(
        inp, 2, size, _random_samples=samples.to(device)
    )
    utils.gems_assert_equal(out, y)
    utils.gems_assert_equal(saved, idx)
    grad = (torch.arange(y.numel()) % 13 - 6).reshape_as(y).to(dtype)
    expected = torch.ops.aten.fractional_max_pool2d_backward(
        grad.float(), x.float(), [2, 2], size, idx
    )
    actual = flag_gems.fractional_max_pool2d_backward(
        grad.to(device), inp, 2, size, saved
    )
    utils.gems_assert_equal(actual, expected.to(dtype))
