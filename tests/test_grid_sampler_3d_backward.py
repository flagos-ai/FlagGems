import logging

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.grid_sampler_3d_backward
@pytest.mark.parametrize("interpolation_mode", [0, 1])  # bilinear, nearest
@pytest.mark.parametrize("padding_mode", [0, 1, 2])  # zeros, border, reflection
@pytest.mark.parametrize("align_corners", [True, False])
# PyTorch grid_sampler_3d_backward only supports float32 on CUDA
@pytest.mark.parametrize("dtype", [torch.float32])
def test_grid_sampler_3d_backward(
    interpolation_mode, padding_mode, align_corners, dtype
):
    # Fixed shape: (N, C, D, H, W) for input, (N, oD, oH, oW, 3) for grid
    N, C, D, H, W = 2, 3, 8, 8, 8
    oD, oH, oW = 4, 4, 4
    # Create input and grid
    input_tensor = torch.randn(N, C, D, H, W, device=flag_gems.device, dtype=dtype)
    # Grid values in [-1, 1]
    grid = torch.rand(N, oD, oH, oW, 3, device=flag_gems.device, dtype=dtype) * 2 - 1

    # Create grad_output matching forward output shape
    grad_output = torch.randn(N, C, oD, oH, oW, device=flag_gems.device, dtype=dtype)

    # Use the high precision CPU reference when requested.
    ref_input = utils.to_reference(input_tensor, upcast=utils.TO_CPU)
    ref_grid = utils.to_reference(grid, upcast=utils.TO_CPU)
    ref_grad_output = utils.to_reference(grad_output, upcast=utils.TO_CPU)

    ref_out = torch.ops.aten.grid_sampler_3d_backward.default(
        ref_grad_output,
        ref_input,
        ref_grid,
        interpolation_mode,
        padding_mode,
        align_corners,
        [True, True],
    )

    # Gems result
    res_out = flag_gems.grid_sampler_3d_backward(
        grad_output,
        input_tensor,
        grid,
        interpolation_mode,
        padding_mode,
        align_corners,
        [True, True],
    )

    # Compare grad_input
    utils.gems_assert_close(res_out[0], ref_out[0].to(dtype), dtype)
    # Compare grad_grid
    utils.gems_assert_close(res_out[1], ref_out[1].to(dtype), dtype)


@pytest.mark.grid_sampler_3d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coverage")
@pytest.mark.parametrize("interpolation_mode", [0, 1])
@pytest.mark.parametrize("padding_mode", [0, 1, 2])
@pytest.mark.parametrize("align_corners", [False, True])
def test_grid_sampler_3d_backward_ascend_boundaries(
    interpolation_mode, padding_mode, align_corners, caplog
):
    device = flag_gems.device
    inputs = torch.randn(1, 3, 1, 4, 8, device=device)[..., ::2]
    grad_output = torch.randn(1, 3, 1, 1, 16, device=device)[..., ::2]
    coords = torch.tensor(
        [
            [-7.375, 3.5, 1.25],
            [-1.0, -1.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.5, -0.5, -0.75],
            [1.0, 1.0, -1.0],
            [1.5, 0.375, 1.25],
            [9.125, -6.625, -1.5],
            [-3.25, -5.0, 2.0],
        ],
        device=device,
    ).reshape(1, 1, 1, 8, 3)
    grid = torch.empty(1, 1, 1, 8, 6, device=device)[..., ::2]
    grid.copy_(coords)
    assert grid.stride(-1) == 2

    params = (interpolation_mode, padding_mode, align_corners, [True, True])
    ref = torch.ops.aten.grid_sampler_3d_backward.default(
        grad_output.cpu().double(), inputs.cpu().double(), grid.cpu().double(), *params
    )
    with caplog.at_level(
        logging.DEBUG, logger=utils.gems_log_logger(flag_gems.grid_sampler_3d_backward)
    ):
        actual = flag_gems.grid_sampler_3d_backward(grad_output, inputs, grid, *params)
    prefix = utils.gems_log_prefix(flag_gems.grid_sampler_3d_backward)
    assert prefix == "GEMS_ASCEND"
    assert f"{prefix} GRID_SAMPLER_3D_BACKWARD" in caplog.text
    for res, target in zip(actual, ref):
        utils.gems_assert_close(res, target.to(torch.float32), torch.float32)


@pytest.mark.grid_sampler_3d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coverage")
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32, torch.bfloat16, torch.float64]
)
@pytest.mark.parametrize(
    "mask", [(True, False), (False, True), (False, False), (True, True)]
)
def test_grid_sampler_3d_backward_ascend_output_mask(dtype, mask):
    device = flag_gems.device
    inputs = torch.randn(2, 11, 3, 5, 7, dtype=dtype, device=device)
    grad_output = torch.randn(2, 11, 3, 2, 7, dtype=dtype, device=device)
    grid = torch.randn(2, 3, 2, 7, 3, dtype=dtype, device=device)
    ref = torch.ops.aten.grid_sampler_3d_backward.default(
        grad_output.cpu().double(),
        inputs.cpu().double(),
        grid.cpu().double(),
        0,
        1,
        False,
        [True, True],
    )
    actual = flag_gems.grid_sampler_3d_backward(
        grad_output, inputs, grid, 0, 1, False, list(mask)
    )
    for needed, res, target in zip(mask, actual, ref):
        expected = target.to(dtype) if needed else torch.zeros_like(target, dtype=dtype)
        if needed:
            utils.gems_assert_close(res, expected, dtype)
        else:
            utils.gems_assert_equal(res, expected)


@pytest.mark.grid_sampler_3d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coverage")
@pytest.mark.parametrize("channels, out_w", [(0, 3), (5, 0)])
def test_grid_sampler_3d_backward_ascend_empty(channels, out_w):
    device = flag_gems.device
    inputs = torch.empty(2, channels, 3, 4, 5, device=device)
    grad_output = torch.empty(2, channels, 2, 2, out_w, device=device)
    grid = torch.empty(2, 2, 2, out_w, 3, device=device)
    actual = flag_gems.grid_sampler_3d_backward(
        grad_output, inputs, grid, 0, 0, True, [True, True]
    )
    for res, template in zip(actual, (inputs, grid)):
        utils.gems_assert_equal(res, torch.zeros(template.shape))


@pytest.mark.grid_sampler_3d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coverage")
def test_grid_sampler_3d_backward_shared_storage():
    """Input and grad_output may alias. Neither gradient may alias them."""
    x = torch.randn(2, 9, 3, 5, 7, device=flag_gems.device)
    grid = torch.rand(1, 3, 5, 7, 3, device=x.device).expand(2, -1, -1, -1, -1)
    before_x, before_grid = x.clone(), grid.clone()
    params = (0, 0, False, [True, True])
    ref_x = before_x.cpu().double()
    ref = torch.ops.aten.grid_sampler_3d_backward.default(
        ref_x, ref_x, before_grid.cpu().double(), *params
    )
    actual = flag_gems.grid_sampler_3d_backward(x, x, grid, *params)
    assert len({t.untyped_storage().data_ptr() for t in (x, grid, *actual)}) == 4
    utils.gems_assert_equal(x, before_x.cpu())
    utils.gems_assert_equal(grid, before_grid.cpu())
    for value, expected in zip(actual, ref):
        utils.gems_assert_close(value, expected.float(), x.dtype)


@pytest.mark.grid_sampler_3d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coverage")
def test_grid_sampler_3d_backward_grid_stride():
    """Only the last point contributes, beyond the first 65535 spatial tiles."""
    shape = (80, 97, 137)
    x = torch.ones(1, 1, 1, 1, 1, device=flag_gems.device)
    grid = torch.full((1, *shape, 3), 4.0, device=x.device)
    grid[0, -1, -1, -1] = 0.0
    upstream = torch.ones(1, 1, *shape, device=x.device)
    params = (0, 0, False, [True, True])
    ref = torch.ops.aten.grid_sampler_3d_backward.default(
        upstream.cpu().double(), x.cpu().double(), grid.cpu().double(), *params
    )
    actual = flag_gems.grid_sampler_3d_backward(upstream, x, grid, *params)
    for value, expected in zip(actual, ref):
        utils.gems_assert_equal(value, expected.float())


@pytest.mark.grid_sampler_3d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coverage")
@pytest.mark.parametrize("step", [2, 3, 4])
def test_grid_sampler_3d_backward_interleaved_channels(step):
    """Check split-channel packing with an offset and no trailing storage."""

    def interleaved(shape):
        data = torch.randn(*shape[:-1], shape[-1] * step, device=flag_gems.device)
        return data[..., step - 1 :: step]

    x = interleaved((2, 151, 7, 9, 11))
    grad = interleaved((2, 151, 3, 5, 7))
    grid = interleaved((2, 3, 5, 7, 3))
    params = (0, 0, False, [True, True])
    reference = torch.ops.aten.grid_sampler_3d_backward.default(
        grad.cpu().double(), x.cpu().double(), grid.cpu().double(), *params
    )
    actual = flag_gems.grid_sampler_3d_backward(grad, x, grid, *params)
    for value, expected in zip(actual, reference):
        utils.gems_assert_close(value, expected.float(), x.dtype)
