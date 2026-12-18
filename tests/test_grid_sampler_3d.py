import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Input shapes covering various batch/channel/spatial sizes
GRID_SAMPLER_3D_SHAPES = [
    (1, 3, 4, 4, 4),
    (2, 8, 8, 8, 8),
    (1, 16, 16, 16, 16),
    (4, 8, 8, 16, 16),
    (2, 4, 16, 16, 16),
]


def _reference_inputs(inp, grid, upcast):
    """Use CPU references where the native device implementation can crash."""
    if flag_gems.vendor_name in ("ascend", "kunlunxin"):
        refs = (inp.cpu(), grid.cpu())
        if upcast:
            refs = tuple(r.double() for r in refs)
        return refs
    return (
        utils.to_reference(inp, upcast),
        utils.to_reference(grid, upcast),
    )


def _skip_unsupported_reference(interpolation_mode, padding_mode, align_corners):
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and interpolation_mode == 1
        and align_corners
    ):
        pytest.skip("Enflame native nearest grid_sampler_3d lacks align_corners=True")


def _assert_output_abi(result, inp, grid):
    # Validate the target result before the shared CPU numerical comparison.
    assert isinstance(result, torch.Tensor)
    assert result.device == inp.device
    assert result.dtype == inp.dtype
    assert result.shape == (inp.shape[0], inp.shape[1], *grid.shape[1:-1])
    assert result.untyped_storage().data_ptr() not in {
        inp.untyped_storage().data_ptr(),
        grid.untyped_storage().data_ptr(),
    }


@pytest.mark.grid_sampler_3d
@pytest.mark.parametrize("input_shape", GRID_SAMPLER_3D_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("interpolation_mode", [0, 1])  # 0=bilinear, 1=nearest
@pytest.mark.parametrize("padding_mode", [0, 1, 2])  # 0=zeros, 1=border, 2=reflection
@pytest.mark.parametrize("align_corners", [True, False])
def test_grid_sampler_3d(
    input_shape, dtype, interpolation_mode, padding_mode, align_corners
):
    _skip_unsupported_reference(interpolation_mode, padding_mode, align_corners)
    N, C, ID, IH, IW = input_shape
    # Fixed small output size to keep test runtime manageable
    OD, OH, OW = 2, 2, 2

    inp = torch.randn(input_shape, dtype=dtype, device=flag_gems.device)
    grid = torch.randn(N, OD, OH, OW, 3, dtype=dtype, device=flag_gems.device)
    grid = grid * 1.5  # Extend grid range to cover more spatial regions

    # Reference (PyTorch) computation upcast for accuracy
    ref_inp, ref_grid = _reference_inputs(inp, grid, True)

    ref_out = torch.ops.aten.grid_sampler_3d(
        ref_inp, ref_grid, interpolation_mode, padding_mode, align_corners
    )

    res_out = flag_gems.grid_sampler_3d(
        inp, grid, interpolation_mode, padding_mode, align_corners
    )
    _assert_output_abi(res_out, inp, grid)

    # Tolerances aligned with the 2D grid_sample test suite (ATOL_DICT).
    # float16/bfloat16 values measured on NVIDIA H20 with output size (2,2,2):
    # float16 worst ~9e-4, bfloat16 worst ~7e-3.
    if dtype == torch.float32:
        utils.gems_assert_close(res_out, ref_out, dtype, atol=1e-5)
    elif dtype == torch.float16:
        utils.gems_assert_close(res_out, ref_out, dtype, atol=1e-3)
    else:  # bfloat16
        utils.gems_assert_close(res_out, ref_out, dtype, atol=0.016)


# Pairs of (input_shape, output_size) covering downsampling, upsampling,
# non-square outputs, and the minimum 1x1x1 case. The fixed (2, 2, 2) output
# in test_grid_sampler_3d above is intentionally limited for CI runtime; this
# parametrization broadens output-size coverage per review feedback.
# float16/bfloat16 excluded: insufficient grid precision for nearest +
# reflection on larger output sizes (low-precision grid coordinates can round
# to a different pixel than the upcast reference), mirroring the dtype
# restriction used by test_upsample_bilinear2d_aa.
GRID_SAMPLER_3D_OUTPUT_SIZE_CONFIGS = [
    ((1, 3, 4, 4, 4), (1, 1, 1)),  # minimum output
    ((1, 3, 4, 4, 4), (2, 2, 2)),  # small output
    ((2, 8, 8, 8, 8), (4, 4, 4)),  # downsample
    ((2, 8, 8, 8, 8), (8, 8, 8)),  # same size
    ((2, 8, 8, 8, 8), (16, 16, 16)),  # upsample
    ((2, 8, 8, 8, 8), (16, 8, 4)),  # non-square output
]


@pytest.mark.grid_sampler_3d
@pytest.mark.parametrize(
    "input_shape, output_size", GRID_SAMPLER_3D_OUTPUT_SIZE_CONFIGS
)
# float32 only: see comment on GRID_SAMPLER_3D_OUTPUT_SIZE_CONFIGS above.
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("interpolation_mode", [0, 1])  # 0=bilinear, 1=nearest
@pytest.mark.parametrize("padding_mode", [0, 1, 2])  # 0=zeros, 1=border, 2=reflection
@pytest.mark.parametrize("align_corners", [True, False])
def test_grid_sampler_3d_varied_output_sizes(
    input_shape, output_size, dtype, interpolation_mode, padding_mode, align_corners
):
    _skip_unsupported_reference(interpolation_mode, padding_mode, align_corners)
    N, C, ID, IH, IW = input_shape
    OD, OH, OW = output_size

    inp = torch.randn(input_shape, dtype=dtype, device=flag_gems.device)
    grid = torch.randn(N, OD, OH, OW, 3, dtype=dtype, device=flag_gems.device)
    grid = grid * 1.5  # Extend grid range to cover more spatial regions

    # Reference (PyTorch) computation upcast for accuracy
    ref_inp, ref_grid = _reference_inputs(inp, grid, True)

    ref_out = torch.ops.aten.grid_sampler_3d(
        ref_inp, ref_grid, interpolation_mode, padding_mode, align_corners
    )

    res_out = flag_gems.grid_sampler_3d(
        inp, grid, interpolation_mode, padding_mode, align_corners
    )
    _assert_output_abi(res_out, inp, grid)

    utils.gems_assert_close(res_out, ref_out, dtype, atol=1e-5)


@pytest.mark.grid_sampler_3d
def test_grid_sampler_3d_explicit_autograd_rejection():
    torch.manual_seed(0)
    inp = torch.randn(
        (1, 2, 4, 4, 4),
        dtype=torch.float32,
        device=flag_gems.device,
        requires_grad=True,
    )
    grid = torch.randn(
        (1, 2, 2, 2, 3),
        dtype=torch.float32,
        device=flag_gems.device,
        requires_grad=True,
    )
    actual = flag_gems.grid_sampler_3d(inp, grid, 0, 0, False)
    _assert_output_abi(actual, inp, grid)

    assert not actual.requires_grad
    with pytest.raises(RuntimeError, match="does not require grad"):
        torch.autograd.grad(actual.sum(), (inp, grid))


@pytest.mark.grid_sampler_3d
@pytest.mark.parametrize("interpolation_mode", [0, 1])
@pytest.mark.parametrize("align_corners", [False, True])
def test_grid_sampler_3d_nan_coordinates(interpolation_mode, align_corners):
    inp = torch.arange(1, 33, dtype=torch.float32, device=flag_gems.device).reshape(
        1, 2, 2, 2, 4
    )
    grid = torch.tensor(
        [[[[[-0.5, 0.25, 0.0], [float("nan"), 0.0, 0.0]]]]],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    ref = torch.ops.aten.grid_sampler_3d(
        *_reference_inputs(inp, grid, True), interpolation_mode, 0, align_corners
    )
    result = flag_gems.grid_sampler_3d(inp, grid, interpolation_mode, 0, align_corners)
    _assert_output_abi(result, inp, grid)
    nan_pos = torch.isnan(grid).any(dim=-1).unsqueeze(1).expand_as(result)
    assert nan_pos.any() and not torch.isnan(result).any()
    utils.gems_assert_equal(
        result[nan_pos], torch.zeros_like(result[nan_pos], device=ref.device)
    )
    valid = ~nan_pos
    utils.gems_assert_close(
        result[valid], ref[valid.to(ref.device)], torch.float32, atol=1e-5
    )


@pytest.mark.grid_sampler_3d
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("interpolation_mode", [0, 1])
@pytest.mark.parametrize("padding_mode", [0, 1, 2])
@pytest.mark.parametrize("align_corners", [False, True])
def test_grid_sampler_3d_ascend_strides_and_boundary(
    interpolation_mode, padding_mode, align_corners, caplog
):
    # A singleton axis, a strided volume, and a strided grid exercise address
    # calculation and the coordinate rules independently of the staged path.
    volume = torch.arange(1, 41, dtype=torch.float32).reshape(1, 2, 1, 4, 5)
    coords = torch.tensor(
        [
            [-1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0],
            [0.0, 0.0, 0.0],
            [-3.5, 2.75, 0.25],
            [float("nan"), 0.0, 0.0],
            [float("inf"), 0.0, 0.0],
            [-float("inf"), 0.0, 0.0],
            [1.0e10, -1.0e10, 0.0],
        ],
        dtype=torch.float32,
    ).reshape(1, 2, 2, 2, 3)
    inp = volume.to(flag_gems.device).transpose(-1, -2)
    grid = coords.to(flag_gems.device).transpose(1, 2)
    params = (interpolation_mode, padding_mode, align_corners)
    ref_inp, ref_grid = _reference_inputs(inp, grid, True)
    ref = torch.ops.aten.grid_sampler_3d(ref_inp, ref_grid, *params)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.grid_sampler_3d)
    ):
        result = flag_gems.grid_sampler_3d(inp, grid, *params)
    assert (
        f"{utils.gems_log_prefix(flag_gems.grid_sampler_3d)} GRID_SAMPLER_3D"
        in caplog.text
    )
    _assert_output_abi(result, inp, grid)
    assert result.is_contiguous()
    nan_pos = torch.isnan(grid).any(dim=-1).unsqueeze(1).expand_as(result)
    assert nan_pos.any()
    assert not torch.isnan(result).any()
    if padding_mode == 0:
        utils.gems_assert_equal(
            result[nan_pos], torch.zeros_like(result[nan_pos], device=ref.device)
        )
        valid = ~nan_pos
        utils.gems_assert_close(
            result[valid], ref[valid.to(ref.device)], torch.float32, atol=1e-5
        )
    else:
        utils.gems_assert_close(result, ref, torch.float32, atol=1e-5)


@pytest.mark.grid_sampler_3d
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize(
    "shape, output_size",
    [
        ((0, 2, 3, 4, 5), (2, 1, 3)),
        ((1, 0, 3, 4, 5), (2, 1, 3)),
        ((1, 2, 3, 4, 5), (2, 0, 3)),
    ],
)
def test_grid_sampler_3d_ascend_empty_output(shape, output_size):
    n = shape[0]
    inp = torch.empty(shape, device=flag_gems.device)
    grid = torch.empty((n, *output_size, 3), device=flag_gems.device)
    result = flag_gems.grid_sampler_3d(inp, grid)
    ref = torch.ops.aten.grid_sampler_3d(
        *_reference_inputs(inp, grid, True), 0, 0, False
    )
    assert result.device == inp.device
    utils.gems_assert_equal(result, ref.to(inp.dtype))


@pytest.mark.grid_sampler_3d
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize(
    "shape, output_size",
    [
        ((3, 29, 7, 9, 11), (11, 13, 17)),
        ((2, 35, 33, 35, 37), (11, 13, 17)),
        ((9, 33, 33, 33, 33), (39, 39, 39)),
    ],
)
def test_grid_sampler_3d_ascend_persistent_grid(shape, output_size):
    """Exercise default sampling across multiple waves and partial tiles."""
    torch.manual_seed(42)
    inp = torch.randn(shape, device=flag_gems.device)
    grid = torch.randn((shape[0], *output_size, 3), device=flag_gems.device)
    # Make every plane boundary observable, even beyond exact FP32 integers.
    grid[:, 0, 0, 0] = 0.0
    ref_inp, ref_grid = _reference_inputs(inp, grid, True)
    ref = torch.ops.aten.grid_sampler_3d(ref_inp, ref_grid, 0, 0, False)
    result = flag_gems.grid_sampler_3d(inp, grid)
    _assert_output_abi(result, inp, grid)
    utils.gems_assert_close(result, ref, inp.dtype, atol=1e-5)
    utils.gems_assert_equal(inp, ref_inp.to(inp.dtype))
    utils.gems_assert_equal(grid, ref_grid.to(grid.dtype))


@pytest.mark.grid_sampler_3d
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("align", [True, False])
def test_grid_sampler_3d_ascend_packed_strides(dtype, align):
    """Offset views at both ends of a DMA tile and an incomplete channel tile."""
    torch.manual_seed(1077)
    inp = torch.randn((2, 17, 37, 39, 94), dtype=dtype, device=flag_gems.device)[
        ..., 1::2
    ]
    grid = torch.randn((2, 11, 13, 17, 6), dtype=dtype, device=flag_gems.device)[
        ..., ::2
    ]
    grid[:, 0, 0, 0] = -1.0
    grid[:, -1, -1, -1] = 1.0
    ref_inp, ref_grid = _reference_inputs(inp, grid, True)
    ref = torch.ops.aten.grid_sampler_3d(ref_inp, ref_grid, 0, 0, align)
    result = flag_gems.grid_sampler_3d(inp, grid, align_corners=align)
    _assert_output_abi(result, inp, grid)
    atol = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 0.016}
    utils.gems_assert_close(result, ref, dtype, atol=atol[dtype])
    utils.gems_assert_equal(inp, ref_inp.to(dtype))
    utils.gems_assert_equal(grid, ref_grid.to(dtype))
