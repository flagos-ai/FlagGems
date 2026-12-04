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

    # Reference
    ref_input = utils.to_reference(input_tensor, upcast=True)
    ref_grid = utils.to_reference(grid, upcast=True)
    ref_grad_output = utils.to_reference(grad_output, upcast=True)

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
    assert "GEMS_ASCEND GRID_SAMPLER_3D_BACKWARD" in caplog.text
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
        utils.gems_assert_close(res, expected, dtype)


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
